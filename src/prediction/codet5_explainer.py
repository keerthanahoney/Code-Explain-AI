"""
CodeExplain AI - CodeT5 Seq2Seq Inference Module
================================================
Loads the pretrained `Salesforce/codet5-small` Transformer model (or a
fine-tuned checkpoint if present in `BEST_MODEL_DIR`), manages GPU/FP16 memory
within a 4 GB VRAM budget with automatic CPU fallback, and generates genuine
natural-language outputs from Python source code.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.config import (
    BASE_DIR,
    BEST_MODEL_DIR,
    EXPLANATION_LEVELS,
    GENERATION_CONFIG,
    MAX_SOURCE_LENGTH,
    PRETRAINED_MODEL_NAME,
)

SUMMARIZE_PREFIX = "summarize: "
DEFAULT_FINETUNED_RUN_DIR = (
    BASE_DIR
    / "models"
    / "runs"
    / "run_20261201_100920_548700"
    / "best_codet5_model"
)


def _has_local_weights(directory: Path) -> bool:
    """Return True if a local directory contains saved Hugging Face model weights."""
    if not directory.exists() or not directory.is_dir():
        return False
    has_config = (directory / "config.json").is_file()
    has_weights = (directory / "model.safetensors").is_file() or (
        directory / "pytorch_model.bin"
    ).is_file()
    return has_config and has_weights


class CodeT5Explainer:
    """
    Wrapper around CodeT5 (`T5ForConditionalGeneration`) for code explanation.

    Supports CUDA acceleration with FP16 precision to fit comfortably inside
    a 4 GB VRAM budget, and falls back to CPU (FP32) automatically when CUDA is
    unavailable or encounters an out-of-memory error.
    """

    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        device: Optional[str] = None,
        use_fp16: Optional[bool] = None,
        max_source_length: int = MAX_SOURCE_LENGTH,
    ) -> None:
        if model_name_or_path is not None:
            self.model_source = model_name_or_path
            candidate = Path(model_name_or_path)
            self.is_fine_tuned = _has_local_weights(candidate)
        elif _has_local_weights(DEFAULT_FINETUNED_RUN_DIR):
            self.model_source = str(DEFAULT_FINETUNED_RUN_DIR)
            self.is_fine_tuned = True
        elif _has_local_weights(BEST_MODEL_DIR):
            self.model_source = str(BEST_MODEL_DIR)
            self.is_fine_tuned = True
        else:
            self.model_source = PRETRAINED_MODEL_NAME
            self.is_fine_tuned = False

        if device is not None:
            if device.startswith("cuda") and not torch.cuda.is_available():
                self.device = "cpu"
            else:
                self.device = device
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.use_fp16 = (
            (self.device.startswith("cuda")) if use_fp16 is None else (use_fp16 and self.device.startswith("cuda"))
        )
        self.dtype = torch.float16 if self.use_fp16 else torch.float32
        self.max_source_length = max_source_length

        self.tokenizer: Any = None
        self.model: Any = None
        self._load_model()

    def _load_pretrained_with_cache_first(self, loader_cls: Any, **kwargs: Any) -> Any:
        """
        Try loading from the local Hugging Face cache first to avoid slow offline
        network retries, falling back to Hub download only if not cached.
        """
        try:
            return loader_cls.from_pretrained(
                self.model_source, local_files_only=True, **kwargs
            )
        except OSError:
            return loader_cls.from_pretrained(self.model_source, **kwargs)

    def _load_model(self) -> None:
        """Load tokenizer and Seq2Seq model weights onto the target device."""
        try:
            self.tokenizer = self._load_pretrained_with_cache_first(AutoTokenizer)
            self.model = self._load_pretrained_with_cache_first(
                AutoModelForSeq2SeqLM,
                dtype=self.dtype,
            )
            self.model.to(self.device)
            self.model.eval()
        except torch.cuda.OutOfMemoryError as oom_err:
            self._fallback_to_cpu(
                f"CUDA out of memory while loading '{self.model_source}': {oom_err}"
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load CodeT5 model '{self.model_source}': {exc}"
            ) from exc

    def _fallback_to_cpu(self, reason: str) -> None:
        """Release CUDA memory and reload the model in FP32 on CPU."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.device = "cpu"
        self.use_fp16 = False
        self.dtype = torch.float32
        try:
            if self.tokenizer is None:
                self.tokenizer = self._load_pretrained_with_cache_first(AutoTokenizer)
            self.model = self._load_pretrained_with_cache_first(
                AutoModelForSeq2SeqLM,
                dtype=torch.float32,
            )
            self.model.to("cpu")
            self.model.eval()
        except Exception as exc:
            raise RuntimeError(
                f"{reason}. CPU fallback also failed: {exc}"
            ) from exc

    def get_model_info(self) -> dict[str, Any]:
        """Return runtime diagnostics about the loaded model and hardware."""
        param_count = (
            sum(p.numel() for p in self.model.parameters())
            if self.model is not None
            else 0
        )
        vram_allocated_mb = (
            round(torch.cuda.memory_allocated() / (1024**2), 2)
            if self.device.startswith("cuda") and torch.cuda.is_available()
            else 0.0
        )
        return {
            "model_source": self.model_source,
            "is_fine_tuned": self.is_fine_tuned,
            "architecture": type(self.model).__name__ if self.model is not None else None,
            "device": self.device,
            "gpu_name": (
                torch.cuda.get_device_name(0)
                if self.device.startswith("cuda") and torch.cuda.is_available()
                else "CPU"
            ),
            "dtype": str(self.dtype),
            "fp16_enabled": self.use_fp16,
            "parameter_count": param_count,
            "max_source_length": self.max_source_length,
            "vram_allocated_mb": vram_allocated_mb,
        }

    def build_prompt(self, source_code: str, level: str = "Intermediate") -> str:
        """
        Format Python source code into the exact encoder prompt used during
        fine-tuning and evaluation: `"summarize: <code>"`.

        Note: `level` is validated against `EXPLANATION_LEVELS` for API
        compatibility, but the fine-tuned CodeT5 checkpoint was trained solely
        with the `"summarize: "` prefix and is not conditioned on level text.
        """
        if level not in EXPLANATION_LEVELS:
            valid = ", ".join(EXPLANATION_LEVELS.keys())
            raise ValueError(f"Unsupported explanation level '{level}'. Choose from: {valid}")

        return f"{SUMMARIZE_PREFIX}{source_code.strip()}"

    def explain_code(
        self,
        source_code: str,
        level: str = "Intermediate",
        **generation_overrides: Any,
    ) -> dict[str, Any]:
        """
        Tokenize Python source code and run CodeT5 beam-search decoding to
        produce a genuine model output without hardcoded fallbacks.
        """
        if self.model is None or self.tokenizer is None:
            return {
                "success": False,
                "explanation": "",
                "raw_output": "",
                "error": "CodeT5 model is not loaded.",
                "level": level,
            }

        if not isinstance(source_code, str) or not source_code.strip():
            return {
                "success": False,
                "explanation": "",
                "raw_output": "",
                "error": "Source code is empty.",
                "level": level,
            }

        try:
            prompt = self.build_prompt(source_code, level=level)
        except ValueError as exc:
            return {
                "success": False,
                "explanation": "",
                "raw_output": "",
                "error": str(exc),
                "level": level,
            }

        # Measure full un-truncated token length to detect input clipping
        untruncated_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        was_truncated = len(untruncated_ids) > self.max_source_length

        encoded = self.tokenizer(
            prompt,
            max_length=self.max_source_length,
            truncation=True,
            return_tensors="pt",
        )
        input_token_count = int(encoded["input_ids"].shape[1])

        gen_kwargs = {**GENERATION_CONFIG, **generation_overrides}
        start_time = time.perf_counter()

        try:
            outputs = self._run_generation(encoded, gen_kwargs)
        except torch.cuda.OutOfMemoryError as oom_err:
            # Automatically fall back to CPU on CUDA OOM and retry once
            self._fallback_to_cpu(f"CUDA OOM during generation: {oom_err}")
            try:
                outputs = self._run_generation(encoded, gen_kwargs)
            except Exception as retry_exc:
                return {
                    "success": False,
                    "explanation": "",
                    "raw_output": "",
                    "error": f"Generation failed after CPU fallback: {retry_exc}",
                    "level": level,
                }
        except Exception as exc:
            return {
                "success": False,
                "explanation": "",
                "raw_output": "",
                "error": f"CodeT5 generation failed: {exc}",
                "level": level,
            }

        elapsed_sec = round(time.perf_counter() - start_time, 3)
        output_ids = outputs[0]
        output_token_count = int(output_ids.shape[0])

        clean_text = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        raw_text = self.tokenizer.decode(output_ids, skip_special_tokens=False).strip()

        if not clean_text:
            return {
                "success": False,
                "explanation": "",
                "raw_output": raw_text,
                "error": (
                    "The model generated only special/empty tokens. Note that "
                    "base pretrained 'Salesforce/codet5-small' has not been "
                    "fine-tuned for natural-language explanations yet."
                ),
                "level": level,
                "device_used": self.device,
                "dtype": str(self.dtype),
                "input_token_count": input_token_count,
                "output_token_count": output_token_count,
                "truncated": was_truncated,
                "generation_time_sec": elapsed_sec,
                "is_fine_tuned": self.is_fine_tuned,
                "prompt_prefix": SUMMARIZE_PREFIX,
                "level_conditioning_applied": False,
            }

        return {
            "success": True,
            "explanation": clean_text,
            "raw_output": raw_text,
            "error": None,
            "level": level,
            "prompt_prefix": SUMMARIZE_PREFIX,
            "level_conditioning_applied": False,
            "model_source": self.model_source,
            "is_fine_tuned": self.is_fine_tuned,
            "device_used": self.device,
            "dtype": str(self.dtype),
            "input_token_count": input_token_count,
            "output_token_count": output_token_count,
            "truncated": was_truncated,
            "generation_time_sec": elapsed_sec,
        }

    def _run_generation(self, encoded_inputs: dict[str, torch.Tensor], gen_kwargs: dict[str, Any]) -> torch.Tensor:
        """Move tokenized tensors to the active device and run beam search."""
        device_inputs = {
            key: tensor.to(self.device) for key, tensor in encoded_inputs.items()
        }
        with torch.inference_mode():
            return self.model.generate(**device_inputs, **gen_kwargs)
