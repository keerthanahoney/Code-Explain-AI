"""
CodeExplain AI — Step C: Test-Set Evaluation Module
==================================================
Evaluates a fine-tuned CodeT5 checkpoint (and optionally compares against the
base pretrained `Salesforce/codet5-small` model) on the untouched test split
(`data/processed/test.jsonl`, 500 samples).

Metrics computed:
  - Corpus BLEU-4 with NLTK smoothing (`SmoothingFunction().method1` & `method4`)
  - ROUGE-1, ROUGE-2, and ROUGE-L (precision, recall, F1) via `rouge_score`
  - Generation quality & latency diagnostics (empty rate, length stats, VRAM)

Safety guarantees:
  - Uses the exact `"summarize: "` source prefix and token limits from training.
  - Never modifies model checkpoints, datasets, training code, or inference code.
  - Writes predictions and summaries exclusively to a new unique directory
    under `outputs/eval_results/` (`exist_ok=False`).

Usage:
    .\\venv\\Scripts\\python.exe -m src.evaluation.metrics `
        --model-path models/runs/run_20261201_100920_548700/best_codet5_model `
        --compare-baseline
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Optional

import nltk
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu, sentence_bleu
from rouge_score import rouge_scorer
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Import config first so Transformers 5.x AddedToken compatibility patch applies.
import src.config as cfg


DEFAULT_TEST_JSONL: Path = cfg.DATA_PROCESSED_DIR / "test.jsonl"
DEFAULT_FINETUNED_MODEL: Path = (
    cfg.MODELS_DIR / "runs" / "run_20261201_100920_548700" / "best_codet5_model"
)
SUMMARIZE_PREFIX: str = "summarize: "


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def tokenize_for_bleu(text: str) -> list[str]:
    """
    Deterministic offline word+punctuation tokenizer for BLEU evaluation.
    Avoids runtime NLTK `punkt` downloads while keeping punctuation separated.
    """
    return re.findall(r"[A-Za-z0-9_]+|[^\w\s]", text.lower().strip())


def load_test_samples(test_path: Path = DEFAULT_TEST_JSONL) -> list[dict[str, Any]]:
    """Load and validate processed test JSONL records without modifying the file."""
    if not test_path.is_file():
        raise FileNotFoundError(f"Test dataset not found: {test_path}")

    samples: list[dict[str, Any]] = []
    with open(test_path, encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            stripped = raw.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            source = rec.get("source", "")
            code = rec.get("code", "")
            target = rec.get("target", "").strip()

            # Enforce training prefix consistency
            if not source.startswith(SUMMARIZE_PREFIX):
                if code:
                    source = f"{SUMMARIZE_PREFIX}{code}"
                else:
                    raise ValueError(f"Missing 'summarize: ' source/code at line {line_no}")

            if not target:
                raise ValueError(f"Empty reference target at line {line_no}")

            samples.append(
                {
                    "index": len(samples),
                    "id": rec.get("id", line_no),
                    "repo": rec.get("repo", ""),
                    "func_name": rec.get("func_name", ""),
                    "code": code,
                    "source": source,
                    "target": target,
                }
            )

    if not samples:
        raise ValueError(f"No valid test samples loaded from {test_path}")
    return samples


def create_eval_output_dir(
    eval_root: Path = cfg.EVAL_RESULTS_DIR,
    tag: str = "eval",
    dir_name: Optional[str] = None,
) -> Path:
    """Create a unique non-existing evaluation output directory (`exist_ok=False`)."""
    if dir_name is None:
        name = f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000:06d}"
    else:
        cleaned = dir_name.strip()
        if not cleaned or Path(cleaned).name != cleaned or cleaned in {".", ".."}:
            raise ValueError(f"Invalid evaluation directory name: '{dir_name}'")
        name = cleaned

    out_dir = eval_root / name
    if out_dir.exists():
        raise FileExistsError(
            f"Evaluation output directory already exists: {out_dir}. Aborting safely."
        )
    eval_root.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=False, exist_ok=False)
    return out_dir


def _load_model_and_tokenizer(model_source: str, device: str, use_fp16: bool) -> tuple[Any, Any, str, bool]:
    """Load tokenizer and Seq2Seq model locally without modifying weights."""
    dtype = torch.float16 if (use_fp16 and device == "cuda") else torch.float32
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_source, local_files_only=True, dtype=dtype
        )
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_source)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_source, dtype=dtype)

    try:
        model.to(device)
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        device = "cpu"
        use_fp16 = False
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_source, local_files_only=True, dtype=torch.float32
        ).to("cpu")

    model.eval()
    return tokenizer, model, device, use_fp16


def generate_predictions(
    model_source: str,
    samples: list[dict[str, Any]],
    batch_size: int = 4,
    use_fp16: bool = True,
) -> tuple[list[str], dict[str, Any]]:
    """
    Generate predictions on `samples` using training-aligned source prompts
    and `cfg.GENERATION_CONFIG`. Falls back safely on CUDA OOM.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model, device, active_fp16 = _load_model_and_tokenizer(
        model_source, device=device, use_fp16=use_fp16
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    predictions: list[str] = []
    gen_kwargs = dict(cfg.GENERATION_CONFIG)
    t_start = time.perf_counter()

    idx = 0
    current_bs = max(1, batch_size)
    while idx < len(samples):
        chunk = samples[idx : idx + current_bs]
        sources = [s["source"] for s in chunk]
        encoded = tokenizer(
            sources,
            max_length=cfg.MAX_SOURCE_LENGTH,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        try:
            with torch.inference_mode():
                out_ids = model.generate(**encoded, **gen_kwargs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if current_bs > 1:
                current_bs = 1
                _log(f"[Eval] CUDA OOM at idx={idx}; reducing inference batch size to 1.")
                continue
            # Fallback to CPU FP32 if even batch_size=1 OOMs
            _log(f"[Eval] CUDA OOM at batch_size=1; falling back to CPU FP32.")
            device = "cpu"
            active_fp16 = False
            model = model.to("cpu", dtype=torch.float32)
            encoded = {k: v.to("cpu") for k, v in encoded.items()}
            with torch.inference_mode():
                out_ids = model.generate(**encoded, **gen_kwargs)

        decoded = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        predictions.extend(d.strip() for d in decoded)
        idx += len(chunk)

        if idx % 100 == 0 or idx == len(samples):
            _log(f"  Generated {idx}/{len(samples)} predictions ({model_source})")

    elapsed = round(time.perf_counter() - t_start, 2)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        if device == "cuda" and torch.cuda.is_available()
        else 0.0
    )

    runtime_info = {
        "model_source": model_source,
        "device": device,
        "fp16": active_fp16,
        "batch_size_final": current_bs,
        "elapsed_sec": elapsed,
        "samples_per_sec": round(len(samples) / elapsed, 2) if elapsed > 0 else 0.0,
        "peak_vram_mb": peak_vram_mb,
        "nltk_version": nltk.__version__,
    }

    # Release GPU memory before loading any comparison model
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return predictions, runtime_info


def compute_metrics(
    references: list[str],
    predictions: list[str],
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    """
    Compute Corpus BLEU-4 (NLTK + smoothing) and ROUGE-1 / ROUGE-2 / ROUGE-L,
    plus per-sample scores for error analysis.
    """
    if len(references) != len(predictions):
        raise ValueError("Reference and prediction counts do not match.")
    if not references:
        raise ValueError("Cannot compute metrics on empty corpus.")

    smoother = SmoothingFunction()
    ref_tokens_corpus = [[tokenize_for_bleu(ref)] for ref in references]
    hyp_tokens_corpus = [tokenize_for_bleu(pred) for pred in predictions]

    bleu4_method1 = float(
        corpus_bleu(
            ref_tokens_corpus,
            hyp_tokens_corpus,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoother.method1,
        )
    )
    bleu4_method4 = float(
        corpus_bleu(
            ref_tokens_corpus,
            hyp_tokens_corpus,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoother.method4,
        )
    )

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )

    sums = {
        m: {"precision": 0.0, "recall": 0.0, "fmeasure": 0.0}
        for m in ("rouge1", "rouge2", "rougeL")
    }
    per_sample: list[dict[str, float]] = []
    empty_count = 0
    pred_word_counts: list[int] = []
    ref_word_counts: list[int] = []

    for ref, pred in zip(references, predictions):
        if not pred.strip():
            empty_count += 1

        ref_tok = tokenize_for_bleu(ref)
        hyp_tok = tokenize_for_bleu(pred)
        pred_word_counts.append(len(hyp_tok))
        ref_word_counts.append(len(ref_tok))

        s_bleu = (
            float(
                sentence_bleu(
                    [ref_tok],
                    hyp_tok,
                    weights=(0.25, 0.25, 0.25, 0.25),
                    smoothing_function=smoother.method1,
                )
            )
            if hyp_tok and ref_tok
            else 0.0
        )

        r_scores = scorer.score(ref, pred)
        for metric_name in ("rouge1", "rouge2", "rougeL"):
            sums[metric_name]["precision"] += r_scores[metric_name].precision
            sums[metric_name]["recall"] += r_scores[metric_name].recall
            sums[metric_name]["fmeasure"] += r_scores[metric_name].fmeasure

        per_sample.append(
            {
                "sentence_bleu4": round(s_bleu, 6),
                "rouge1_f1": round(r_scores["rouge1"].fmeasure, 6),
                "rouge2_f1": round(r_scores["rouge2"].fmeasure, 6),
                "rougeL_f1": round(r_scores["rougeL"].fmeasure, 6),
            }
        )

    n = len(references)
    rouge_summary = {}
    for metric_name in ("rouge1", "rouge2", "rougeL"):
        p = sums[metric_name]["precision"] / n
        r = sums[metric_name]["recall"] / n
        f = sums[metric_name]["fmeasure"] / n
        rouge_summary[metric_name] = {
            "precision": round(p, 6),
            "recall": round(r, 6),
            "f1": round(f, 6),
            "f1_pct": round(f * 100.0, 2),
        }

    summary = {
        "num_samples": n,
        "corpus_bleu4": {
            "method1": round(bleu4_method1, 6),
            "method1_pct": round(bleu4_method1 * 100.0, 2),
            "method4": round(bleu4_method4, 6),
            "method4_pct": round(bleu4_method4 * 100.0, 2),
        },
        "rouge": rouge_summary,
        "diagnostics": {
            "empty_predictions": empty_count,
            "avg_pred_tokens": round(sum(pred_word_counts) / n, 2),
            "avg_ref_tokens": round(sum(ref_word_counts) / n, 2),
        },
    }
    return summary, per_sample


def _save_predictions_jsonl(
    path: Path,
    samples: list[dict[str, Any]],
    predictions: list[str],
    per_sample_scores: list[dict[str, float]],
) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for sample, pred, scores in zip(samples, predictions, per_sample_scores):
            record = {
                "index": sample["index"],
                "id": sample["id"],
                "repo": sample["repo"],
                "func_name": sample["func_name"],
                "code": sample["code"],
                "source": sample["source"],
                "reference": sample["target"],
                "prediction": pred,
                **scores,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def select_qualitative_examples(
    samples: list[dict[str, Any]],
    ft_preds: list[str],
    ft_scores: list[dict[str, float]],
    base_preds: Optional[list[str]] = None,
) -> dict[str, list[dict[str, Any]]]:
    """
    Pick representative strong, moderate, and weak test cases for error analysis.
    """
    ranked = sorted(
        range(len(samples)),
        key=lambda i: (ft_scores[i]["rougeL_f1"], ft_scores[i]["sentence_bleu4"]),
        reverse=True,
    )

    top_ids = ranked[:5]
    mid_start = max(0, len(ranked) // 2 - 2)
    mid_ids = ranked[mid_start : mid_start + 4]
    low_ids = ranked[-5:]

    def _pack(indices: list[int]) -> list[dict[str, Any]]:
        rows = []
        for idx in indices:
            item = {
                "index": idx,
                "id": samples[idx]["id"],
                "repo": samples[idx]["repo"],
                "func_name": samples[idx]["func_name"],
                "code": samples[idx]["code"],
                "reference": samples[idx]["target"],
                "finetuned_prediction": ft_preds[idx],
                "scores": ft_scores[idx],
            }
            if base_preds is not None:
                item["baseline_prediction"] = base_preds[idx]
            rows.append(item)
        return rows

    return {
        "strong_examples": _pack(top_ids),
        "moderate_examples": _pack(mid_ids),
        "weak_examples": _pack(low_ids),
    }


def evaluate_models(
    model_path: Path = DEFAULT_FINETUNED_MODEL,
    test_path: Path = DEFAULT_TEST_JSONL,
    compare_baseline: bool = True,
    batch_size: int = 4,
    eval_root: Path = cfg.EVAL_RESULTS_DIR,
    eval_dir_name: Optional[str] = None,
) -> tuple[Path, dict[str, Any]]:
    """Run full test-set evaluation and write artifacts to a unique directory."""
    if not model_path.exists():
        raise FileNotFoundError(f"Fine-tuned checkpoint directory not found: {model_path}")

    samples = load_test_samples(test_path)
    references = [s["target"] for s in samples]
    out_dir = create_eval_output_dir(
        eval_root=eval_root, tag="eval_codet5", dir_name=eval_dir_name
    )

    _log("=" * 70)
    _log(f"Step C Evaluation | Test samples: {len(samples)} ({test_path})")
    _log(f"Fine-tuned model : {model_path}")
    _log(f"Output directory : {out_dir}")
    _log("=" * 70)

    ft_preds, ft_runtime = generate_predictions(
        str(model_path), samples, batch_size=batch_size, use_fp16=True
    )
    ft_metrics, ft_per_sample = compute_metrics(references, ft_preds)
    _save_predictions_jsonl(
        out_dir / "predictions_finetuned.jsonl", samples, ft_preds, ft_per_sample
    )

    report: dict[str, Any] = {
        "test_dataset": str(test_path),
        "num_test_samples": len(samples),
        "prompt_prefix": SUMMARIZE_PREFIX,
        "max_source_length": cfg.MAX_SOURCE_LENGTH,
        "generation_config": dict(cfg.GENERATION_CONFIG),
        "finetuned": {
            "runtime": ft_runtime,
            "metrics": ft_metrics,
        },
    }

    base_preds: Optional[list[str]] = None
    if compare_baseline:
        _log(f"Running baseline comparison with pretrained '{cfg.PRETRAINED_MODEL_NAME}'...")
        base_preds, base_runtime = generate_predictions(
            cfg.PRETRAINED_MODEL_NAME, samples, batch_size=batch_size, use_fp16=True
        )
        base_metrics, base_per_sample = compute_metrics(references, base_preds)
        _save_predictions_jsonl(
            out_dir / "predictions_baseline.jsonl", samples, base_preds, base_per_sample
        )
        report["baseline"] = {
            "runtime": base_runtime,
            "metrics": base_metrics,
        }
        report["improvement_over_baseline"] = {
            "bleu4_method1_pct_delta": round(
                ft_metrics["corpus_bleu4"]["method1_pct"]
                - base_metrics["corpus_bleu4"]["method1_pct"],
                2,
            ),
            "rouge1_f1_pct_delta": round(
                ft_metrics["rouge"]["rouge1"]["f1_pct"]
                - base_metrics["rouge"]["rouge1"]["f1_pct"],
                2,
            ),
            "rouge2_f1_pct_delta": round(
                ft_metrics["rouge"]["rouge2"]["f1_pct"]
                - base_metrics["rouge"]["rouge2"]["f1_pct"],
                2,
            ),
            "rougeL_f1_pct_delta": round(
                ft_metrics["rouge"]["rougeL"]["f1_pct"]
                - base_metrics["rouge"]["rougeL"]["f1_pct"],
                2,
            ),
        }

    qualitative = select_qualitative_examples(
        samples, ft_preds, ft_per_sample, base_preds=base_preds
    )
    (out_dir / "qualitative_samples.json").write_text(
        json.dumps(qualitative, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "metrics_summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _log(f"Evaluation artifacts saved → {out_dir}")
    return out_dir, report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate fine-tuned CodeT5 on data/processed/test.jsonl."
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_FINETUNED_MODEL)
    parser.add_argument("--test-path", type=Path, default=DEFAULT_TEST_JSONL)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--compare-baseline", action="store_true")
    parser.add_argument("--eval-dir-name", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    evaluate_models(
        model_path=args.model_path,
        test_path=args.test_path,
        compare_baseline=args.compare_baseline,
        batch_size=args.batch_size,
        eval_dir_name=args.eval_dir_name,
    )
