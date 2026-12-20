"""Restricted AST interpreter for generated sandbox experiments.

This is deliberately NOT a general Python interpreter: imports, attribute access,
file/network/process APIs, reflection, classes, functions and dynamic evaluation
are rejected. It is suitable for bounded calculations and data transformations.
"""
from __future__ import annotations

import ast
import operator
from typing import Any


class SandboxError(RuntimeError):
    """Raised when sandbox source exceeds the restricted language."""


class RestrictedSandbox:
    COMPONENT_ID = "tools.restricted_sandbox"
    MAX_SOURCE_CHARS = 20_000
    MAX_STEPS = 20_000
    MAX_LOOP_ITEMS = 1_000
    MAX_OUTPUT_CHARS = 20_000
    MAX_COLLECTION_ITEMS = 5_000

    _BINOPS = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow,
    }
    _UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_}
    _COMPARE = {
        ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
        ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
        ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
    }
    _BUILTINS = {
        "len": len, "range": range, "min": min, "max": max, "sum": sum,
        "sorted": sorted, "abs": abs, "round": round, "str": str,
        "int": int, "float": float, "bool": bool, "enumerate": enumerate,
    }

    def __init__(self) -> None:
        self._steps = 0
        self._output: list[str] = []
        self._env: dict[str, Any] = {}

    def _tick(self) -> None:
        self._steps += 1
        if self._steps > self.MAX_STEPS:
            raise SandboxError("Sandbox instruction budget exceeded")

    def _bounded(self, value: Any) -> Any:
        if isinstance(value, (str, bytes, list, tuple, dict, set)) and len(value) > self.MAX_COLLECTION_ITEMS:
            raise SandboxError("Sandbox collection size limit exceeded")
        if isinstance(value, (int, float)) and abs(value) > 10**100:
            raise SandboxError("Sandbox numeric magnitude limit exceeded")
        return value

    def _expr(self, node: ast.AST) -> Any:
        self._tick()
        if isinstance(node, ast.Constant):
            return self._bounded(node.value)
        if isinstance(node, ast.Name):
            if node.id in self._env:
                return self._env[node.id]
            if node.id in self._BUILTINS:
                return self._BUILTINS[node.id]
            raise SandboxError(f"Unknown name: {node.id}")
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            values = [self._expr(item) for item in node.elts]
            return self._bounded(values if isinstance(node, ast.List) else tuple(values) if isinstance(node, ast.Tuple) else set(values))
        if isinstance(node, ast.Dict):
            return self._bounded({self._expr(k): self._expr(v) for k, v in zip(node.keys, node.values)})
        if isinstance(node, ast.BinOp) and type(node.op) in self._BINOPS:
            left, right = self._expr(node.left), self._expr(node.right)
            if isinstance(node.op, ast.Pow) and (not isinstance(right, (int, float)) or abs(right) > 1000):
                raise SandboxError("Exponent limit exceeded")
            if isinstance(node.op, ast.Mult):
                if isinstance(left, (str, bytes, list, tuple)) and isinstance(right, int):
                    if len(left) * max(0, right) > self.MAX_COLLECTION_ITEMS:
                        raise SandboxError("Multiplication would exceed the collection size limit")
                if isinstance(right, (str, bytes, list, tuple)) and isinstance(left, int):
                    if len(right) * max(0, left) > self.MAX_COLLECTION_ITEMS:
                        raise SandboxError("Multiplication would exceed the collection size limit")
            return self._bounded(self._BINOPS[type(node.op)](left, right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in self._UNARY:
            return self._bounded(self._UNARY[type(node.op)](self._expr(node.operand)))
        if isinstance(node, ast.BoolOp):
            values = [self._expr(v) for v in node.values]
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.Compare):
            left = self._expr(node.left)
            for op, comparator in zip(node.ops, node.comparators):
                right = self._expr(comparator)
                fn = self._COMPARE.get(type(op))
                if fn is None or not fn(left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return self._expr(node.body if self._expr(node.test) else node.orelse)
        if isinstance(node, ast.Subscript):
            return self._expr(node.value)[self._expr(node.slice)]
        if isinstance(node, ast.Slice):
            return slice(
                self._expr(node.lower) if node.lower else None,
                self._expr(node.upper) if node.upper else None,
                self._expr(node.step) if node.step else None,
            )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = self._BUILTINS.get(node.func.id)
            if fn is None:
                raise SandboxError("Only explicitly allowlisted built-in functions may be called")
            args = [self._expr(arg) for arg in node.args]
            kwargs = {kw.arg: self._expr(kw.value) for kw in node.keywords if kw.arg is not None}
            if len(kwargs) != len(node.keywords):
                raise SandboxError("Expanded keyword arguments are not supported")
            if node.func.id == "range":
                result = range(*args)
                if len(result) > self.MAX_LOOP_ITEMS:
                    raise SandboxError("Range exceeds the loop limit")
                return result
            return self._bounded(fn(*args, **kwargs))
        raise SandboxError(f"Unsupported expression: {type(node).__name__}")

    def _target(self, node: ast.AST, value: Any) -> None:
        if isinstance(node, ast.Name):
            self._env[node.id] = self._bounded(value)
            return
        if isinstance(node, (ast.Tuple, ast.List)):
            values = list(value)
            if len(values) != len(node.elts):
                raise SandboxError("Unpacking length mismatch")
            for target, item in zip(node.elts, values):
                self._target(target, item)
            return
        raise SandboxError("Only local variable assignment is supported")

    def _stmt(self, node: ast.stmt) -> None:
        self._tick()
        if isinstance(node, ast.Assign):
            value = self._expr(node.value)
            for target in node.targets:
                self._target(target, value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            self._target(node.target, self._expr(node.value))
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and type(node.op) in self._BINOPS:
            self._env[node.target.id] = self._bounded(self._BINOPS[type(node.op)](
                self._env.get(node.target.id), self._expr(node.value)))
        elif isinstance(node, ast.Expr):
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "print":
                values = [self._expr(arg) for arg in node.value.args]
                text = " ".join(str(value) for value in values)
                self._output.append(text)
                if sum(map(len, self._output)) > self.MAX_OUTPUT_CHARS:
                    raise SandboxError("Sandbox output limit exceeded")
            else:
                self._expr(node.value)
        elif isinstance(node, ast.If):
            branch = node.body if self._expr(node.test) else node.orelse
            for child in branch:
                self._stmt(child)
        elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            iterable = self._expr(node.iter)
            if not isinstance(iterable, (range, list, tuple, str)):
                raise SandboxError("For loops require a bounded range or literal collection")
            if len(iterable) > self.MAX_LOOP_ITEMS:
                raise SandboxError("Loop iteration limit exceeded")
            for value in iterable:
                self._target(node.target, value)
                for child in node.body:
                    self._stmt(child)
            if node.orelse:
                for child in node.orelse:
                    self._stmt(child)
        elif isinstance(node, ast.Pass):
            return
        else:
            raise SandboxError(f"Unsupported statement: {type(node).__name__}")

    def execute(self, source: str) -> dict[str, Any]:
        if not isinstance(source, str) or not source.strip() or len(source) > self.MAX_SOURCE_CHARS:
            raise SandboxError("Source must contain 1..20000 characters")
        try:
            tree = ast.parse(source, mode="exec")
        except SyntaxError as exc:
            raise SandboxError(f"Syntax error: {exc.msg}") from exc
        self._steps = 0
        self._output = []
        self._env = {}
        for statement in tree.body:
            self._stmt(statement)
        return {
            "status": "completed",
            "output": "\n".join(self._output),
            "variables": {key: value for key, value in self._env.items()},
            "steps": self._steps,
            "execution_mode": "restricted_ast_interpreter",
            "is_os_isolated": False,
        }
