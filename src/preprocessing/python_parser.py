"""
CodeExplain AI - Python AST Static Code Analyzer
================================================
This module uses Python's built-in `ast` (Abstract Syntax Tree) library to
parse Python source code without executing it, validate syntax, and extract
structured information about functions, classes, variables, loops,
conditionals, arguments, return statements, and imports.
"""

from __future__ import annotations

import ast
from typing import Any, Optional


def _safe_unparse(node: Optional[ast.AST]) -> str:
    """Safely convert an AST node back into a readable source-code snippet."""
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return f"<{type(node).__name__}>"


def _extract_target_names(target: ast.AST) -> list[str]:
    """Extract assigned variable or attribute names from an assignment target."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Attribute):
        return [_safe_unparse(target)]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for element in target.elts:
            names.extend(_extract_target_names(element))
        return names
    if isinstance(target, ast.Starred):
        return _extract_target_names(target.value)
    return [_safe_unparse(target)]


def _extract_arguments(args_node: ast.arguments) -> dict[str, Any]:
    """Extract all parameter kinds, defaults, and type annotations from a function."""
    formatted_params: list[str] = []
    param_details: list[dict[str, Optional[str]]] = []

    def _record_param(arg: ast.arg, kind: str, default_node: Optional[ast.AST] = None) -> None:
        annotation = _safe_unparse(arg.annotation) if arg.annotation else None
        default = _safe_unparse(default_node) if default_node is not None else None

        piece = arg.arg
        if kind == "vararg":
            piece = f"*{piece}"
        elif kind == "kwarg":
            piece = f"**{piece}"
        if annotation:
            piece = f"{piece}: {annotation}"
        if default is not None:
            piece = f"{piece} = {default}"

        formatted_params.append(piece)
        param_details.append(
            {
                "name": arg.arg,
                "kind": kind,
                "annotation": annotation,
                "default": default,
            }
        )

    positional = list(args_node.posonlyargs) + list(args_node.args)
    pos_defaults: list[Optional[ast.AST]] = [None] * (
        len(positional) - len(args_node.defaults)
    ) + list(args_node.defaults)

    for idx, (arg, default_node) in enumerate(zip(positional, pos_defaults)):
        kind = "positional_only" if idx < len(args_node.posonlyargs) else "positional_or_keyword"
        _record_param(arg, kind, default_node)

    if args_node.vararg is not None:
        _record_param(args_node.vararg, "vararg")

    for arg, default_node in zip(args_node.kwonlyargs, args_node.kw_defaults):
        _record_param(arg, "keyword_only", default_node)

    if args_node.kwarg is not None:
        _record_param(args_node.kwarg, "kwarg")

    return {
        "names": [p["name"] for p in param_details],
        "signature": f"({', '.join(formatted_params)})",
        "details": param_details,
    }


class PythonASTAnalyzer(ast.NodeVisitor):
    """
    Walks a parsed Python AST and collects structural code components while
    tracking the current class and function scope.
    """

    def __init__(self) -> None:
        self.imports: list[dict[str, Any]] = []
        self.classes: list[dict[str, Any]] = []
        self.functions: list[dict[str, Any]] = []
        self.variables: list[str] = []
        self.variable_details: list[dict[str, Any]] = []
        self.loops: list[dict[str, Any]] = []
        self.conditionals: list[dict[str, Any]] = []
        self.return_statements: list[dict[str, Any]] = []

        self._class_stack: list[dict[str, Any]] = []
        self._function_stack: list[dict[str, Any]] = []
        self._seen_variables: set[str] = set()
        self._handled_elif_ids: set[int] = set()

    def _current_scope(self) -> str:
        """Return a human-readable label for the current scope."""
        parts = [cls["name"] for cls in self._class_stack] + [
            fn["name"] for fn in self._function_stack
        ]
        return ".".join(parts) if parts else "module"

    def _record_variable(self, name: str, line: int, kind: str) -> None:
        """Store a variable assignment along with its scope and line number."""
        if not name:
            return
        if name not in self._seen_variables:
            self._seen_variables.add(name)
            self.variables.append(name)
        self.variable_details.append(
            {
                "name": name,
                "line": line,
                "kind": kind,
                "scope": self._current_scope(),
            }
        )

    def visit_Import(self, node: ast.Import) -> None:
        """Record standard `import module` statements."""
        for alias in node.names:
            self.imports.append(
                {
                    "type": "import",
                    "module": alias.name,
                    "alias": alias.asname,
                    "line": node.lineno,
                }
            )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """Record `from module import name` statements."""
        module_name = node.module or ""
        prefix = "." * node.level
        full_module = f"{prefix}{module_name}"
        imported_names = [
            f"{alias.name} as {alias.asname}" if alias.asname else alias.name
            for alias in node.names
        ]
        self.imports.append(
            {
                "type": "from_import",
                "module": full_module,
                "names": imported_names,
                "line": node.lineno,
            }
        )
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        """Record class definitions, base classes, decorators, and methods."""
        class_info: dict[str, Any] = {
            "name": node.name,
            "line": node.lineno,
            "end_line": getattr(node, "end_lineno", node.lineno),
            "bases": [_safe_unparse(base) for base in node.bases],
            "decorators": [_safe_unparse(dec) for dec in node.decorator_list],
            "docstring": ast.get_docstring(node),
            "methods": [],
        }
        self.classes.append(class_info)

        self._class_stack.append(class_info)
        self.generic_visit(node)
        self._class_stack.pop()

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef, is_async: bool) -> None:
        """Shared handler for synchronous and asynchronous function definitions."""
        arg_info = _extract_arguments(node.args)
        parent_class = (
            self._class_stack[-1]["name"]
            if self._class_stack and not self._function_stack
            else None
        )

        func_info: dict[str, Any] = {
            "name": node.name,
            "is_async": is_async,
            "line": node.lineno,
            "end_line": getattr(node, "end_lineno", node.lineno),
            "parent_class": parent_class,
            "arguments": arg_info["names"],
            "signature": f"{node.name}{arg_info['signature']}",
            "argument_details": arg_info["details"],
            "return_annotation": _safe_unparse(node.returns) if node.returns else None,
            "decorators": [_safe_unparse(dec) for dec in node.decorator_list],
            "docstring": ast.get_docstring(node),
            "returns": [],
        }
        self.functions.append(func_info)

        if parent_class is not None:
            self._class_stack[-1]["methods"].append(node.name)

        self._function_stack.append(func_info)
        self.generic_visit(node)
        self._function_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        """Record regular `def` functions and methods."""
        self._visit_function(node, is_async=False)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        """Record `async def` coroutines and methods."""
        self._visit_function(node, is_async=True)

    def visit_Return(self, node: ast.Return) -> None:
        """Record `return` statements and attach them to their enclosing function."""
        return_value = _safe_unparse(node.value) if node.value is not None else "None"
        enclosing_fn = self._function_stack[-1]["name"] if self._function_stack else None

        return_info = {
            "line": node.lineno,
            "value": return_value,
            "function": enclosing_fn,
        }
        self.return_statements.append(return_info)
        if self._function_stack:
            self._function_stack[-1]["returns"].append(return_info)

        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        """Record standard assignments like `x = 1` or `a, b = 1, 2`."""
        for target in node.targets:
            for name in _extract_target_names(target):
                self._record_variable(name, node.lineno, "assign")
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        """Record type-annotated assignments like `count: int = 0`."""
        for name in _extract_target_names(node.target):
            self._record_variable(name, node.lineno, "annotated_assign")
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        """Record augmented assignments like `total += i` or `result *= i`."""
        for name in _extract_target_names(node.target):
            self._record_variable(name, node.lineno, "augmented_assign")
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        """Record `for` loops and their iteration variables."""
        self.loops.append(
            {
                "type": "for",
                "line": node.lineno,
                "target": _safe_unparse(node.target),
                "iterable": _safe_unparse(node.iter),
                "has_else": bool(node.orelse),
                "scope": self._current_scope(),
            }
        )
        for name in _extract_target_names(node.target):
            self._record_variable(name, node.lineno, "loop_variable")
        self.generic_visit(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        """Record `async for` loops and their iteration variables."""
        self.loops.append(
            {
                "type": "async for",
                "line": node.lineno,
                "target": _safe_unparse(node.target),
                "iterable": _safe_unparse(node.iter),
                "has_else": bool(node.orelse),
                "scope": self._current_scope(),
            }
        )
        for name in _extract_target_names(node.target):
            self._record_variable(name, node.lineno, "loop_variable")
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        """Record `while` loops and their loop conditions."""
        self.loops.append(
            {
                "type": "while",
                "line": node.lineno,
                "condition": _safe_unparse(node.test),
                "has_else": bool(node.orelse),
                "scope": self._current_scope(),
            }
        )
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        """
        Record `if / elif / else` conditional chains.

        Python represents `elif` as a nested `ast.If` inside the parent's
        `orelse` list, so we walk the chain here to group `elif` branches cleanly
        without double-counting them.
        """
        if id(node) not in self._handled_elif_ids:
            elif_conditions: list[dict[str, Any]] = []
            orelse = node.orelse

            while (
                len(orelse) == 1
                and isinstance(orelse[0], ast.If)
                and orelse[0].col_offset == node.col_offset
            ):
                elif_node = orelse[0]
                self._handled_elif_ids.add(id(elif_node))
                elif_conditions.append(
                    {
                        "line": elif_node.lineno,
                        "condition": _safe_unparse(elif_node.test),
                    }
                )
                orelse = elif_node.orelse

            self.conditionals.append(
                {
                    "type": "if",
                    "line": node.lineno,
                    "condition": _safe_unparse(node.test),
                    "elif_branches": elif_conditions,
                    "branch_count": 1 + len(elif_conditions),
                    "has_else": bool(orelse),
                    "scope": self._current_scope(),
                }
            )

        self.generic_visit(node)


def count_conditional_branches(conditionals: list[dict[str, Any]]) -> int:
    """Count all conditional test branches (`if` + `elif`, excluding `else`)."""
    return sum(1 + len(cond.get("elif_branches", [])) for cond in conditionals)


def build_structure_summary(analysis: dict[str, Any]) -> str:
    """Create a concise, human-readable summary from the structured AST result."""
    if not analysis["valid_syntax"]:
        err = analysis["syntax_error"]
        return (
            f"Syntax Error on line {err['line']}, column {err['column']}: "
            f"{err['message']}"
        )

    conditional_branches = analysis.get(
        "conditional_branch_count",
        count_conditional_branches(analysis["conditionals"]),
    )
    parts: list[str] = [
        f"Lines of code: {analysis['line_count']}",
        f"Classes: {len(analysis['classes'])}",
        f"Functions/Methods: {len(analysis['functions'])}",
        f"Variables: {len(analysis['variables'])}",
        f"Loops: {len(analysis['loops'])}",
        f"Conditionals: {conditional_branches}",
        f"Return statements: {len(analysis['return_statements'])}",
    ]
    if analysis["imports"]:
        parts.append(f"Imports: {len(analysis['imports'])}")

    return " | ".join(parts)


def analyze_python_code(source_code: str) -> dict[str, Any]:
    """
    Parse Python source code into an AST and return a structured analysis dict.

    Handles empty input and SyntaxError gracefully without raising exceptions.
    """
    if not isinstance(source_code, str) or not source_code.strip():
        return {
            "valid_syntax": False,
            "line_count": 0,
            "module_docstring": None,
            "imports": [],
            "classes": [],
            "functions": [],
            "variables": [],
            "variable_details": [],
            "loops": [],
            "conditionals": [],
            "conditional_branch_count": 0,
            "return_statements": [],
            "syntax_error": {
                "message": "Source code is empty.",
                "line": 1,
                "column": 1,
                "text": "",
            },
            "summary": "Syntax Error on line 1, column 1: Source code is empty.",
        }

    line_count = len(source_code.splitlines())

    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        err_info = {
            "message": exc.msg or "Invalid Python syntax.",
            "line": exc.lineno or 1,
            "column": exc.offset or 1,
            "text": (exc.text or "").rstrip("\n"),
        }
        result = {
            "valid_syntax": False,
            "line_count": line_count,
            "module_docstring": None,
            "imports": [],
            "classes": [],
            "functions": [],
            "variables": [],
            "variable_details": [],
            "loops": [],
            "conditionals": [],
            "conditional_branch_count": 0,
            "return_statements": [],
            "syntax_error": err_info,
        }
        result["summary"] = build_structure_summary(result)
        return result

    analyzer = PythonASTAnalyzer()
    analyzer.visit(tree)

    result = {
        "valid_syntax": True,
        "line_count": line_count,
        "module_docstring": ast.get_docstring(tree),
        "imports": analyzer.imports,
        "classes": analyzer.classes,
        "functions": analyzer.functions,
        "variables": analyzer.variables,
        "variable_details": analyzer.variable_details,
        "loops": analyzer.loops,
        "conditionals": analyzer.conditionals,
        "conditional_branch_count": count_conditional_branches(analyzer.conditionals),
        "return_statements": analyzer.return_statements,
        "syntax_error": None,
    }
    result["summary"] = build_structure_summary(result)
    return result
