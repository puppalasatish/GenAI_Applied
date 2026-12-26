"""Index Python source with the standard-library `ast` module.

Collects definitions (functions, methods, classes, module constants) with qualified names and
signatures, and references (calls, names, attribute access, imports) with the enclosing scope.
No code is imported or executed, so it is safe to run on untrusted repositories.
"""

from __future__ import annotations

import ast
import fnmatch
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_EXCLUDE = (".git", ".venv", "venv", "__pycache__", "build", "dist", "node_modules")


@dataclass(frozen=True)
class Definition:
    name: str
    qualname: str  # module.Class.method
    kind: str  # function | async function | method | class | constant
    file: str
    line: int
    end_line: int
    signature: str = ""
    doc: str = ""

    def location(self) -> str:
        return f"{self.file}:{self.line}"


@dataclass(frozen=True)
class Reference:
    name: str
    kind: str  # call | name | attribute | import
    file: str
    line: int
    scope: str  # qualname of the enclosing function/class, or the module name

    def location(self) -> str:
        return f"{self.file}:{self.line}"


def module_name(path: Path, root: Path) -> str:
    """Dotted module name. If the root itself is a package, its name is the first part."""
    base = root.parent if (root / "__init__.py").exists() else root
    parts = list(path.relative_to(base).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) or path.stem


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    sig = f"{node.name}({ast.unparse(node.args)})"
    return f"{sig} -> {ast.unparse(node.returns)}" if node.returns else sig


def _split_case(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).replace("_", " ")


def _first_line(doc: str | None) -> str:
    return doc.strip().splitlines()[0] if doc and doc.strip() else ""


class _Visitor(ast.NodeVisitor):
    def __init__(self, module: str, file: str) -> None:
        self.module = module
        self.file = file
        self.scope: list[tuple[str, str]] = []  # (name, kind)
        self.definitions: list[Definition] = []
        self.references: list[Reference] = []
        self.aliases: dict[str, str] = {}  # local alias -> original name

    def _qual(self, name: str) -> str:
        return ".".join([self.module, *(n for n, _ in self.scope), name])

    def _current(self) -> str:
        return ".".join([self.module, *(n for n, _ in self.scope)])

    def _ref(self, name: str, kind: str, node: ast.AST) -> None:
        name = self.aliases.get(name, name)
        self.references.append(Reference(name, kind, self.file, node.lineno, self._current()))

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        in_class = bool(self.scope) and self.scope[-1][1] == "class"
        is_async = isinstance(node, ast.AsyncFunctionDef)
        kind = "method" if in_class else ("async function" if is_async else "function")
        self.definitions.append(
            Definition(
                node.name,
                self._qual(node.name),
                kind,
                self.file,
                node.lineno,
                node.end_lineno or node.lineno,
                _signature(node),
                _first_line(ast.get_docstring(node)),
            )
        )
        for decorator in node.decorator_list:
            self.visit(decorator)
        for default in [*node.args.defaults, *node.args.kw_defaults]:
            if default is not None:
                self.visit(default)
        args = node.args
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg is not None and arg.annotation is not None:
                self.visit(arg.annotation)
        if node.returns is not None:
            self.visit(node.returns)
        self.scope.append((node.name, "function"))
        for child in node.body:
            self.visit(child)
        self.scope.pop()

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        self.definitions.append(
            Definition(
                node.name,
                self._qual(node.name),
                "class",
                self.file,
                node.lineno,
                node.end_lineno or node.lineno,
                f"class {node.name}({bases})" if bases else f"class {node.name}",
                _first_line(ast.get_docstring(node)),
            )
        )
        for expr in [*node.bases, *node.decorator_list]:
            self.visit(expr)
        self.scope.append((node.name, "class"))
        for child in node.body:
            self.visit(child)
        self.scope.pop()

    def visit_Assign(self, node: ast.Assign) -> None:
        if not self.scope:  # module-level UPPER_CASE names are worth finding
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper():
                    self.definitions.append(
                        Definition(
                            target.id,
                            self._qual(target.id),
                            "constant",
                            self.file,
                            node.lineno,
                            node.end_lineno or node.lineno,
                        )
                    )
        self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name):
            self._ref(func.id, "call", node)
        elif isinstance(func, ast.Attribute):
            self._ref(func.attr, "call", node)
            self.visit(func.value)
        else:
            self.visit(func)
        for arg in [*node.args, *(k.value for k in node.keywords)]:
            self.visit(arg)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self._ref(node.id, "name", node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.ctx, ast.Load):
            self._ref(node.attr, "attribute", node)
        self.visit(node.value)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._ref(alias.name.split(".")[-1], "import", node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.asname:
                self.aliases[alias.asname] = alias.name
            self._ref(alias.name, "import", node)


@dataclass
class CodeIndex:
    root: Path
    definitions: list[Definition] = field(default_factory=list)
    references: list[Reference] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=dict)  # relative path -> module name
    errors: dict[str, str] = field(default_factory=dict)  # files that failed to parse

    @classmethod
    def build(cls, root: str | Path, exclude: tuple[str, ...] = DEFAULT_EXCLUDE) -> CodeIndex:
        root = Path(root).resolve()
        index = cls(root)
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(root)
            if any(fnmatch.fnmatch(part, pat) for part in rel.parts for pat in exclude):
                continue
            index.add_file(path)
        index._by_name()
        return index

    def add_file(self, path: Path) -> None:
        rel = path.relative_to(self.root).as_posix()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        except (SyntaxError, UnicodeDecodeError) as exc:
            self.errors[rel] = f"{type(exc).__name__}: {exc}"
            return
        module = module_name(path, self.root)
        visitor = _Visitor(module, rel)
        visitor.visit(tree)
        self.files[rel] = module
        self.definitions += visitor.definitions
        self.references += visitor.references

    def _by_name(self) -> None:
        self._defs: dict[str, list[Definition]] = defaultdict(list)
        self._refs: dict[str, list[Reference]] = defaultdict(list)
        for d in self.definitions:
            self._defs[d.name].append(d)
        for r in self.references:
            self._refs[r.name].append(r)

    # ---- queries -------------------------------------------------------------------------

    def where_defined(self, name: str) -> list[Definition]:
        """Match a bare name (`chat`) or a dotted suffix (`LLMClient.chat`)."""
        last = name.split(".")[-1]
        return [
            d
            for d in self._defs.get(last, [])
            if d.qualname == name or d.qualname.endswith(f".{name}")
        ]

    def where_used(self, name: str, kinds: tuple[str, ...] = ()) -> list[Reference]:
        refs = self._refs.get(name.split(".")[-1], [])
        return [r for r in refs if not kinds or r.kind in kinds]

    def callers(self, name: str) -> list[str]:
        return sorted({r.scope for r in self.where_used(name, ("call",))})

    def outline(self, file: str) -> list[Definition]:
        matches = [f for f in self.files if f == file or f.endswith("/" + file)]
        return sorted((d for d in self.definitions if d.file in matches), key=lambda d: d.line)

    def search(self, query: str, limit: int = 10) -> list[Definition]:
        """Fuzzy lookup by words in names and docstrings ("tokenizer" finds `tokenize`)."""
        stems = {w.lower()[:5] for w in re.findall(r"[A-Za-z]{4,}", query)}
        scored = []
        for d in self.definitions:
            words = re.findall(r"[a-z]+", f"{_split_case(d.name)} {d.doc}".lower())
            name_words = re.findall(r"[a-z]+", _split_case(d.name).lower())
            score = 2 * sum(any(w.startswith(s) for w in name_words) for s in stems) + sum(
                any(w.startswith(s) for w in words) for s in stems
            )
            if score:
                scored.append((score, d))
        scored.sort(key=lambda x: (-x[0], x[1].file, x[1].line))
        return [d for _, d in scored[:limit]]

    def names(self) -> set[str]:
        return set(self._defs)

    def stats(self) -> dict[str, int]:
        kinds: dict[str, int] = defaultdict(int)
        for d in self.definitions:
            kinds[d.kind] += 1
        return {"files": len(self.files), "references": len(self.references), **kinds}
