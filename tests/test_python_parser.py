"""Unit tests for src.preprocessing.python_parser."""

from __future__ import annotations

import unittest

from src.preprocessing.python_parser import (
    analyze_python_code,
    count_conditional_branches,
)


class TestPythonASTParser(unittest.TestCase):
    """Verify AST extraction, conditional branch counting, and backward compatibility."""

    def test_student_marks_elif_chain_counts_branches_and_excludes_else(self) -> None:
        code = (
            "def check_student_marks(marks):\n"
            "    if marks >= 90:\n"
            '        return "Excellent"\n'
            "    elif marks >= 75:\n"
            '        return "Very Good"\n'
            "    elif marks >= 40:\n"
            '        return "Pass"\n'
            "    else:\n"
            '        return "Fail"\n'
        )
        res = analyze_python_code(code)
        self.assertTrue(res["valid_syntax"])
        self.assertEqual(res["line_count"], 9)
        self.assertEqual(len(res["functions"]), 1)
        self.assertEqual(len(res["return_statements"]), 4)

        # Backward-compatible chain list stays 1 chain with 2 elif_branches + has_else=True
        self.assertEqual(len(res["conditionals"]), 1)
        chain = res["conditionals"][0]
        self.assertEqual(chain["condition"], "marks >= 90")
        self.assertEqual(len(chain["elif_branches"]), 2)
        self.assertEqual(chain["elif_branches"][0]["condition"], "marks >= 75")
        self.assertEqual(chain["elif_branches"][1]["condition"], "marks >= 40")
        self.assertEqual(chain["branch_count"], 3)
        self.assertTrue(chain["has_else"])

        # Branch count counts 1 if + 2 elif = 3 (excludes else)
        self.assertEqual(res["conditional_branch_count"], 3)
        self.assertEqual(count_conditional_branches(res["conditionals"]), 3)
        self.assertIn("Conditionals: 3", res["summary"])

    def test_nested_if_inside_else_is_not_misclassified_as_elif(self) -> None:
        code = (
            "def nested_else_if(a, b):\n"
            "    if a > 0:\n"
            "        if b > 0:\n"
            "            return 1\n"
            "    elif a < 0:\n"
            "        if b < 0:\n"
            "            return -1\n"
            "        elif b == 0:\n"
            "            return 0\n"
            "    else:\n"
            "        if b == 0:\n"
            "            return 99\n"
        )
        res = analyze_python_code(code)
        self.assertTrue(res["valid_syntax"])
        # 4 distinct chains: outer if/elif/else, inner if(b>0), inner if/elif(b<0, b==0), inner if-in-else(b==0)
        self.assertEqual(len(res["conditionals"]), 4)
        outer = res["conditionals"][0]
        self.assertEqual(outer["condition"], "a > 0")
        self.assertEqual(len(outer["elif_branches"]), 1)
        self.assertEqual(outer["elif_branches"][0]["condition"], "a < 0")
        self.assertTrue(outer["has_else"])

        # Total branches: outer (1+1=2) + inner b>0 (1) + inner b<0/elif (2) + inner else-if b==0 (1) = 6
        self.assertEqual(res["conditional_branch_count"], 6)
        self.assertIn("Conditionals: 6", res["summary"])

    def test_core_six_parser_cases_remain_intact(self) -> None:
        # Addition
        r_add = analyze_python_code("def add(a, b):\n    return a + b")
        self.assertTrue(r_add["valid_syntax"])
        self.assertEqual(r_add["functions"][0]["arguments"], ["a", "b"])
        self.assertEqual(r_add["conditional_branch_count"], 0)

        # Factorial
        r_fact = analyze_python_code(
            "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)"
        )
        self.assertEqual(r_fact["conditional_branch_count"], 1)
        self.assertEqual(len(r_fact["return_statements"]), 2)

        # Fibonacci
        r_fib = analyze_python_code(
            "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a"
        )
        self.assertEqual(len(r_fib["loops"]), 1)

        # Class
        r_cls = analyze_python_code(
            "class Box:\n    def __init__(self, v):\n        self.v = v"
        )
        self.assertEqual(len(r_cls["classes"]), 1)
        self.assertEqual(r_cls["classes"][0]["methods"], ["__init__"])

        # Invalid syntax & empty input
        r_bad = analyze_python_code("def broken(:\n    pass")
        self.assertFalse(r_bad["valid_syntax"])
        self.assertEqual(r_bad["conditional_branch_count"], 0)

        r_empty = analyze_python_code("   ")
        self.assertFalse(r_empty["valid_syntax"])
        self.assertEqual(r_empty["conditional_branch_count"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
