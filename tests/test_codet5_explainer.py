"""Unit tests for src.prediction.codet5_explainer."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.config import BEST_MODEL_DIR, EXPLANATION_LEVELS
from src.prediction.codet5_explainer import (
    DEFAULT_FINETUNED_RUN_DIR,
    SUMMARIZE_PREFIX,
    CodeT5Explainer,
)


class TestCodeT5Explainer(unittest.TestCase):
    """Verify run-checkpoint loading, prompt alignment, and genuine inference."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.explainer = CodeT5Explainer()

    def test_loads_run_specific_checkpoint_in_place(self) -> None:
        expected_dir = (
            Path("models")
            / "runs"
            / "run_20261201_100920_548700"
            / "best_codet5_model"
        )
        self.assertEqual(
            Path(self.explainer.model_source).resolve(),
            DEFAULT_FINETUNED_RUN_DIR.resolve(),
        )
        self.assertTrue(
            str(self.explainer.model_source).endswith(str(expected_dir)),
            f"Unexpected model_source: {self.explainer.model_source}",
        )
        self.assertTrue(self.explainer.is_fine_tuned)
        # Confirm global BEST_MODEL_DIR was not auto-promoted
        self.assertFalse(any(BEST_MODEL_DIR.iterdir()))

    def test_prompt_uses_exact_training_prefix_without_extra_text(self) -> None:
        sample_code = "  def add(a, b):\n    return a + b  "
        for level in EXPLANATION_LEVELS:
            prompt = self.explainer.build_prompt(sample_code, level=level)
            self.assertEqual(prompt, f"{SUMMARIZE_PREFIX}{sample_code.strip()}")
            self.assertNotIn("Beginner", prompt)
            self.assertNotIn("Intermediate", prompt)
            self.assertNotIn("Technical", prompt)

    def test_invalid_level_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.explainer.build_prompt("def f(): pass", level="Expert")

        err_res = self.explainer.explain_code("def f(): pass", level="Expert")
        self.assertFalse(err_res["success"])
        self.assertIn("Unsupported explanation level", err_res["error"])

    def test_empty_code_handled_gracefully(self) -> None:
        res = self.explainer.explain_code("   \n\t ")
        self.assertFalse(res["success"])
        self.assertEqual(res["explanation"], "")
        self.assertIn("empty", res["error"].lower())

    def test_genuine_explanation_generation_and_metadata(self) -> None:
        code = "def add(a, b):\n    return a + b"
        res = self.explainer.explain_code(code, level="Intermediate")
        self.assertTrue(res["success"], f"Generation failed: {res.get('error')}")
        self.assertIsNone(res["error"])
        self.assertTrue(len(res["explanation"].strip()) > 0)
        self.assertEqual(res["prompt_prefix"], "summarize: ")
        self.assertFalse(res["level_conditioning_applied"])
        self.assertTrue(res["is_fine_tuned"])

        info = self.explainer.get_model_info()
        self.assertEqual(info["architecture"], "T5ForConditionalGeneration")
        self.assertEqual(info["parameter_count"], 60492288)
        self.assertTrue(info["is_fine_tuned"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
