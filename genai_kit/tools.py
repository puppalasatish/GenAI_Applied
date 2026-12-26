"""Tool definitions: JSON schemas generated from Python type hints, plus a registry.

    @registry.register
    def get_weather(city: str, unit: Literal["c", "f"] = "c") -> dict:
        '''Current weather for a city.

        Args:
            city: City name, e.g. "Pune".
            unit: Temperature unit.
        '''

produces an OpenAI/MCP-style schema with `city` required and `unit` as an enum.
"""

from __future__ import annotations

import enum
import inspect
import json
import re
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Union, get_args, get_origin

_SCALARS: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


def type_to_schema(tp: Any) -> dict[str, Any]:
    """Translate a Python annotation into a JSON-schema fragment."""
    if tp is inspect.Parameter.empty or tp is Any:
        return {}
    if tp in _SCALARS:
        return {"type": _SCALARS[tp]}
    if tp is type(None):
        return {"type": "null"}
    if isinstance(tp, type) and issubclass(tp, enum.Enum):
        return {"type": "string", "enum": [member.value for member in tp]}
    origin, args = get_origin(tp), get_args(tp)
    if origin is Literal:
        kinds = {_SCALARS.get(type(a), "string") for a in args}
        schema: dict[str, Any] = {"enum": list(args)}
        if len(kinds) == 1:
            schema["type"] = kinds.pop()
        return schema
    if origin in (Union, types.UnionType):
        options = [a for a in args if a is not type(None)]
        if len(options) == 1:
            return type_to_schema(options[0])
        return {"anyOf": [type_to_schema(a) for a in options]}
    if origin in (list, set, frozenset, tuple) or tp in (list, set, tuple):
        return {"type": "array", "items": type_to_schema(args[0]) if args else {}}
    if origin is dict or tp is dict:
        return {"type": "object"}
    raise TypeError(f"unsupported annotation for tool schema: {tp!r}")


def parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Return (summary, {param: description}) from a Google-style docstring."""
    if not doc:
        return "", {}
    lines = inspect.cleandoc(doc).splitlines()
    summary_lines: list[str] = []
    for line in lines:
        if not line.strip():
            break
        summary_lines.append(line.strip())
    params: dict[str, str] = {}
    in_args = False
    current: str | None = None
    for line in lines:
        if re.match(r"^(Args|Arguments|Parameters):\s*$", line.strip()):
            in_args = True
            continue
        if in_args:
            if re.match(r"^[A-Z][a-z]+:\s*$", line.strip()):
                break
            match = re.match(r"^\s+(\w+)\s*(?:\([^)]*\))?:\s*(.*)$", line)
            if match:
                current = match.group(1)
                params[current] = match.group(2).strip()
            elif current and line.strip():
                params[current] += " " + line.strip()
    return " ".join(summary_lines), params


def function_schema(fn: Callable[..., Any], name: str | None = None) -> dict[str, Any]:
    hints = typing.get_type_hints(fn)
    summary, param_docs = parse_docstring(fn.__doc__)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in inspect.signature(fn).parameters.items():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        prop = type_to_schema(hints.get(pname, param.annotation))
        if pname in param_docs:
            prop["description"] = param_docs[pname]
        if param.default is inspect.Parameter.empty:
            required.append(pname)
        else:
            default = param.default.value if isinstance(param.default, enum.Enum) else param.default
            try:
                json.dumps(default)
                prop["default"] = default
            except TypeError:
                pass
        properties[pname] = prop
    return {
        "name": name or fn.__name__,
        "description": summary or (fn.__name__.replace("_", " ")),
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }


class ToolArgumentError(ValueError):
    pass


def _coerce(value: Any, schema: dict[str, Any], path: str) -> Any:
    """Validate (and gently coerce) a value against a schema fragment."""
    if "anyOf" in schema:
        for option in schema["anyOf"]:
            try:
                return _coerce(value, option, path)
            except ToolArgumentError:
                continue
        raise ToolArgumentError(f"{path}: {value!r} matches none of the allowed types")
    kind = schema.get("type")
    if kind == "integer":
        if isinstance(value, bool):
            raise ToolArgumentError(f"{path}: expected integer, got boolean")
        if isinstance(value, str) and re.fullmatch(r"-?\d+", value.strip()):
            value = int(value)
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if not isinstance(value, int):
            raise ToolArgumentError(f"{path}: expected integer, got {value!r}")
    elif kind == "number":
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                pass
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ToolArgumentError(f"{path}: expected number, got {value!r}")
    elif kind == "boolean":
        if isinstance(value, str) and value.lower() in ("true", "false"):
            value = value.lower() == "true"
        if not isinstance(value, bool):
            raise ToolArgumentError(f"{path}: expected boolean, got {value!r}")
    elif kind == "string":
        if not isinstance(value, str):
            raise ToolArgumentError(f"{path}: expected string, got {value!r}")
    elif kind == "array":
        if not isinstance(value, list):
            raise ToolArgumentError(f"{path}: expected array, got {value!r}")
        item_schema = schema.get("items", {})
        value = [_coerce(v, item_schema, f"{path}[{i}]") for i, v in enumerate(value)]
    elif kind == "object" and not isinstance(value, dict):
        raise ToolArgumentError(f"{path}: expected object, got {value!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolArgumentError(f"{path}: {value!r} is not one of {schema['enum']}")
    return value


def validate_arguments(schema: dict[str, Any], arguments: dict[str, Any]) -> dict[str, Any]:
    params = schema["parameters"]
    props: dict[str, Any] = params["properties"]
    unknown = sorted(set(arguments) - set(props))
    if unknown:
        raise ToolArgumentError(f"unknown argument(s): {', '.join(unknown)}")
    missing = [p for p in params.get("required", []) if p not in arguments]
    if missing:
        raise ToolArgumentError(f"missing required argument(s): {', '.join(missing)}")
    return {k: _coerce(v, props[k], k) for k, v in arguments.items()}


@dataclass
class Tool:
    fn: Callable[..., Any]
    schema: dict[str, Any]
    sensitive: bool = False

    @property
    def name(self) -> str:
        return self.schema["name"]


@dataclass
class ToolResult:
    name: str
    ok: bool
    content: str
    error: str | None = None
    value: Any = None


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(
        self,
        fn: Callable[..., Any] | None = None,
        *,
        name: str | None = None,
        sensitive: bool = False,
    ) -> Any:
        def decorate(func: Callable[..., Any]) -> Callable[..., Any]:
            schema = function_schema(func, name)
            self.tools[schema["name"]] = Tool(func, schema, sensitive)
            return func

        return decorate(fn) if fn is not None else decorate

    def __contains__(self, name: str) -> bool:
        return name in self.tools

    def get(self, name: str) -> Tool:
        if name not in self.tools:
            raise KeyError(f"unknown tool {name!r}; available: {', '.join(self.tools)}")
        return self.tools[name]

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema for tool in self.tools.values()]

    def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Execute a tool. Never raises: errors come back as text the model can read."""
        if name not in self.tools:
            msg = f"unknown tool {name!r}; available tools: {', '.join(self.tools)}"
            return ToolResult(name, False, f"ERROR: {msg}", msg)
        tool = self.tools[name]
        try:
            args = validate_arguments(tool.schema, arguments)
        except ToolArgumentError as exc:
            return ToolResult(name, False, f"ERROR: invalid arguments: {exc}", str(exc))
        try:
            value = tool.fn(**args)
        except Exception as exc:  # tool bugs must not crash the agent loop
            msg = f"{type(exc).__name__}: {exc}"
            return ToolResult(name, False, f"ERROR: tool failed: {msg}", msg)
        content = value if isinstance(value, str) else json.dumps(value, default=str)
        return ToolResult(name, True, content, None, value)
