"""Example tools. Each is a plain typed Python function; the schema is derived from it."""

from __future__ import annotations

import ast
import operator
from typing import Literal

from genai_kit.tools import ToolRegistry

registry = ToolRegistry()

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval(expression: str) -> float:
    """Evaluate arithmetic without eval(): only numbers and + - * / // % ** are allowed."""

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](visit(node.operand))
        raise ValueError(f"unsupported expression element: {type(node).__name__}")

    tree = ast.parse(expression.replace("^", "**"), mode="eval")
    return visit(tree)


@registry.register
def calculate(expression: str) -> dict:
    """Evaluate an arithmetic expression exactly.

    Args:
        expression: Arithmetic such as "(12.5 * 4) / 3". Only numbers and + - * / % ^.
    """
    value = safe_eval(expression)
    return {"expression": expression, "value": round(value, 6)}


_WEATHER = {
    "pune": (29, "sunny"),
    "hyderabad": (31, "partly cloudy"),
    "london": (12, "light rain"),
    "oslo": (-3, "snow"),
    "new york": (18, "windy"),
}


@registry.register
def get_weather(city: str, unit: Literal["celsius", "fahrenheit"] = "celsius") -> dict:
    """Current weather for a city (sample data, no network).

    Args:
        city: City name, e.g. "London".
        unit: Temperature unit.
    """
    key = city.strip().lower()
    if key not in _WEATHER:
        raise ValueError(f"no weather data for {city!r}; known cities: {', '.join(_WEATHER)}")
    temp_c, sky = _WEATHER[key]
    temp = temp_c if unit == "celsius" else round(temp_c * 9 / 5 + 32, 1)
    return {"city": city.title(), "temperature": temp, "unit": unit, "conditions": sky}


_RATES_TO_USD = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "INR": 0.012, "JPY": 0.0067}


@registry.register
def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict:
    """Convert money between currencies using fixed sample rates.

    Args:
        amount: Amount in the source currency.
        from_currency: ISO code such as USD.
        to_currency: ISO code such as EUR.
    """
    src, dst = from_currency.upper(), to_currency.upper()
    for code in (src, dst):
        if code not in _RATES_TO_USD:
            raise ValueError(f"unsupported currency {code}; supported: {', '.join(_RATES_TO_USD)}")
    converted = amount * _RATES_TO_USD[src] / _RATES_TO_USD[dst]
    return {"amount": amount, "from": src, "to": dst, "converted": round(converted, 2)}
