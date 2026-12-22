"""Unit and Streamlit AppTest integration tests for app/main.py (Step E)."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import app.main as app_main
from app.main import (
    FINETUNED_CHECKPOINT_PATH,
    SAMPLE_SNIPPETS,
    _clear_editor,
    _init_session_state,
    _on_sample_change,
    format_ast_copy_text,
    load_explainer,
    run_code_analysis,
)
from src.config import BEST_MODEL_DIR


TEN_PYTHON_EXAMPLES: list[tuple[str, str]] = [
    ("1_add", "def add(a, b):\n    return a + b"),
    ("2_factorial", "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)"),
    ("3_fibonacci", "def fibonacci(n):\n    a, b = 0, 1\n    out = []\n    for _ in range(n):\n        out.append(a)\n        a, b = b, a + b\n    return out"),
    ("4_filter_even", "def filter_even(nums):\n    return [x for x in nums if x % 2 == 0]"),
    ("5_binary_search", "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1"),
    ("6_bank_account", "class BankAccount:\n    def __init__(self, owner, balance=0.0):\n        self.owner = owner\n        self.balance = balance\n    def deposit(self, amount):\n        if amount <= 0:\n            raise ValueError('positive')\n        self.balance += amount\n        return self.balance"),
    ("7_set_volume", "def set_volume_level(self, volume):\n    if self._volume_level is not None:\n        if volume > self._volume_level:\n            num = int(self._max_volume * (volume - self._volume_level))\n            self._volume_level = volume\n            self._device.vol_up(num=num)\n        elif volume < self._volume_level:\n            self._volume_level = volume\n            self._device.vol_down(num=1)"),
    ("8_load_json", "import json\nimport os\ndef load_json(path):\n    if not os.path.exists(path):\n        return {}\n    with open(path, 'r', encoding='utf-8') as f:\n        return json.load(f)"),
    ("9_transpose", "def transpose(matrix):\n    if not matrix:\n        return []\n    return [[matrix[r][c] for r in range(len(matrix))] for c in range(len(matrix[0]))]"),
    ("10_merge_sorted", "def merge_sorted(a, b):\n    res = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            res.append(a[i])\n            i += 1\n        else:\n            res.append(b[j])\n            j += 1\n    res.extend(a[i:])\n    res.extend(b[j:])\n    return res"),
]


class TestStreamlitAppIntegration(unittest.TestCase):
    """End-to-end verification of AST + CodeT5 + Streamlit UI state."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.explainer = load_explainer(str(FINETUNED_CHECKPOINT_PATH))

    def test_checkpoint_not_moved_or_promoted(self) -> None:
        self.assertEqual(
            Path(self.explainer.model_source).resolve(),
            FINETUNED_CHECKPOINT_PATH.resolve(),
        )
        self.assertTrue(self.explainer.is_fine_tuned)
        self.assertFalse(any(BEST_MODEL_DIR.iterdir()))

    def test_empty_input_and_syntax_error_and_inference_error(self) -> None:
        empty_res = run_code_analysis("   \n ", self.explainer)
        self.assertEqual(empty_res["status"], "empty")
        self.assertIsNone(empty_res["ai"])

        bad_res = run_code_analysis("def broken(:\n    return 1", self.explainer)
        self.assertEqual(bad_res["status"], "syntax_error")
        self.assertFalse(bad_res["ast"]["valid_syntax"])
        self.assertIsNone(bad_res["ai"])

        failing_explainer = MagicMock()
        failing_explainer.explain_code.return_value = {
            "success": False,
            "error": "Simulated CUDA failure",
        }
        err_res = run_code_analysis("def ok(): return 1", failing_explainer)
        self.assertEqual(err_res["status"], "inference_error")
        self.assertTrue(err_res["ast"]["valid_syntax"])
        self.assertIn("Simulated CUDA failure", err_res["error"])

    def test_ten_python_examples_end_to_end(self) -> None:
        print("\n--- 10 Python Examples via Streamlit Pipeline ---")
        for name, code in TEN_PYTHON_EXAMPLES:
            with self.subTest(example=name):
                res = run_code_analysis(code, self.explainer)
                self.assertEqual(res["status"], "ok", f"{name} failed: {res.get('error')}")
                self.assertTrue(res["ast"]["valid_syntax"])
                self.assertTrue(len(res["ai"]["explanation"].strip()) > 0)
                self.assertEqual(res["ai"]["prompt_prefix"], "summarize: ")
                copy_text = format_ast_copy_text(res["ast"])
                self.assertTrue(len(copy_text) > 0)
                print(
                    f"[{name}] AI: {res['ai']['explanation']!r} | "
                    f"AST: fn={len(res['ast']['functions'])}, cls={len(res['ast']['classes'])}, "
                    f"loops={len(res['ast']['loops'])}, cond={len(res['ast']['conditionals'])}"
                )

    def test_ui_state_callbacks_and_no_level_controls(self) -> None:
        # Ensure st.cache_resource returns the same cached instance across calls
        cached_again = load_explainer(str(FINETUNED_CHECKPOINT_PATH))
        self.assertIs(cached_again, self.explainer)

        # Verify session state init, sample switching, and Clear button reset
        fake_state: dict = {}
        with patch.object(app_main.st, "session_state", fake_state):
            _init_session_state()
            self.assertEqual(fake_state["sample_choice"], "Simple Addition Function")
            self.assertIn("def add(a, b):", fake_state["code_input"])
            self.assertIsNone(fake_state["analysis_result"])

            fake_state["sample_choice"] = "BankAccount Class"
            _on_sample_change()
            self.assertEqual(fake_state["code_input"], SAMPLE_SNIPPETS["BankAccount Class"])

            fake_state["analysis_result"] = {"status": "ok"}
            _clear_editor()
            self.assertEqual(fake_state["code_input"], "")
            self.assertEqual(fake_state["sample_choice"], "Custom (type or paste Python code)")
            self.assertIsNone(fake_state["analysis_result"])

        # Ensure app/main.py has no unsupported comprehension-level UI controls
        app_src = Path(app_main.__file__).read_text(encoding="utf-8")
        self.assertNotIn("EXPLANATION_LEVELS", app_src)

    def test_student_marks_conditional_branches_in_app_pipeline(self) -> None:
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
        res = run_code_analysis(code, self.explainer)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(len(res["ast"]["functions"]), 1)
        self.assertEqual(len(res["ast"]["return_statements"]), 4)
        self.assertEqual(len(res["ast"]["conditionals"]), 1)
        self.assertEqual(res["ast"]["conditional_branch_count"], 3)
        self.assertIn("Conditionals: 3", res["ast"]["summary"])
        copy_report = format_ast_copy_text(res["ast"])
        self.assertIn("L4: marks >= 75", copy_report)
        self.assertIn("L6: marks >= 40", copy_report)


if __name__ == "__main__":
    unittest.main(verbosity=2)
