"""A tiny safe evaluator for the expressions used in ``configs/rules/*.yaml``.

Rules are data, so expressions such as ``V_app - V_safe > warrants.curve_speed_diff_kmh`` or
``-siting_distance.max`` must be evaluated without ``eval``. Only arithmetic, comparisons, boolean
operators, names from the supplied namespace, attribute access on ``SimpleNamespace`` objects and
calls to whitelisted functions are allowed.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any


class RuleError(ValueError):
    """An expression is malformed, uses a disallowed construct or refers to an unknown name."""


_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_COMPARE: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def safe_eval(
    expr: str,
    names: Mapping[str, Any],
    funcs: Mapping[str, Callable[..., Any]] | None = None,
) -> Any:
    """Evaluate ``expr`` against ``names`` (and optional whitelisted ``funcs``)."""
    funcs = funcs or {}
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise RuleError(f"cannot parse expression {expr!r}: {exc.msg}") from exc

    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, str, bool)):
                return node.value
            raise RuleError(f"constant {node.value!r} is not allowed in {expr!r}")
        if isinstance(node, ast.Name):
            if node.id in names:
                return names[node.id]
            raise RuleError(f"unknown name {node.id!r} in {expr!r}")
        if isinstance(node, ast.Attribute):
            base = ev(node.value)
            if node.attr.startswith("_") or not isinstance(base, SimpleNamespace):
                raise RuleError(f"attribute access {node.attr!r} is not allowed in {expr!r}")
            if not hasattr(base, node.attr):
                raise RuleError(f"unknown attribute {node.attr!r} in {expr!r}")
            return getattr(base, node.attr)
        if isinstance(node, ast.UnaryOp):
            v = ev(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.Not):
                return not v
            raise RuleError(f"operator {type(node.op).__name__} is not allowed in {expr!r}")
        if isinstance(node, ast.BinOp):
            fn = _BINARY.get(type(node.op))
            if fn is None:
                raise RuleError(f"operator {type(node.op).__name__} is not allowed in {expr!r}")
            return fn(ev(node.left), ev(node.right))
        if isinstance(node, ast.BoolOp):
            values = [ev(v) for v in node.values]
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.Compare):
            left = ev(node.left)
            for op, comparator in zip(node.ops, node.comparators, strict=True):
                fn = _COMPARE.get(type(op))
                if fn is None:
                    raise RuleError(f"comparison {type(op).__name__} is not allowed in {expr!r}")
                right = ev(comparator)
                if not fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in funcs or node.keywords:
                raise RuleError(f"call not allowed in {expr!r}")
            return funcs[node.func.id](*[ev(a) for a in node.args])
        raise RuleError(f"{type(node).__name__} is not allowed in {expr!r}")

    return ev(tree)
