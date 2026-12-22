"""
CodeExplain AI - Dataset Pipeline (CodeXGLUE Python Code-to-Text)
=================================================================
Loads the official `google/code_x_glue_ct_code_to_text` (`python`) dataset,
preserves the official train/validation/test split boundaries, safely removes
embedded docstrings without deleting executable code on the same physical line,
cleans invalid or excessively long examples, deduplicates both source code and
target docstrings within and across splits, checks repository overlap across
splits, prepends the CodeT5 `summarize: ` prefix, and saves processed subsets.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import DownloadConfig, load_dataset
from transformers import AutoTokenizer

from src.config import (
    DATA_PROCESSED_DIR,
    MAX_SOURCE_LENGTH,
    MAX_TARGET_LENGTH,
    PRETRAINED_MODEL_NAME,
)

DATASET_NAME = "google/code_x_glue_ct_code_to_text"
DATASET_CONFIG = "python"
CODET5_PREFIX = "summarize: "

DEFAULT_TARGET_COUNTS = {
    "train": 5000,
    "validation": 500,
    "test": 500,
}

_CONTAINER_NODES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _count_non_docstring_statements(tree: ast.AST) -> int:
    """Count AST statements across container bodies excluding leading docstrings."""
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, _CONTAINER_NODES):
            for idx, stmt in enumerate(node.body):
                is_docstring = (
                    idx == 0
                    and isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)
                )
                if not is_docstring:
                    count += 1
    return count


def _collect_docstring_spans(
    tree: ast.AST,
) -> tuple[list[tuple[int, int, int, int]], bool]:
    """
    Find exact `(lineno, col_offset, end_lineno, end_col_offset)` spans for
    module, class, function, and async function docstrings.

    Returns `(spans, ok)` where `ok` is False if removing a docstring would
    leave a class or function with an empty body or lacks valid span offsets.
    """
    spans: list[tuple[int, int, int, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, _CONTAINER_NODES) or not node.body:
            continue

        first_stmt = node.body[0]
        if (
            isinstance(first_stmt, ast.Expr)
            and isinstance(first_stmt.value, ast.Constant)
            and isinstance(first_stmt.value.value, str)
        ):
            # Reject functions/classes whose entire body is only a docstring
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and len(node.body) == 1
            ):
                return [], False

            end_lineno = getattr(first_stmt, "end_lineno", None)
            end_col_offset = getattr(first_stmt, "end_col_offset", None)
            if end_lineno is None or end_col_offset is None:
                return [], False

            spans.append(
                (first_stmt.lineno, first_stmt.col_offset, end_lineno, end_col_offset)
            )
    return spans, True


def strip_embedded_docstrings(code: str) -> tuple[str, bool]:
    """
    Safely remove module, class, function, and async function docstrings from
    Python `code` using exact AST UTF-8 byte offsets so executable code sharing
    a physical line (e.g., `def add(a, b): "Adds."; return a + b`) is preserved.

    Returns `(cleaned_code, is_valid)`.
    """
    if not isinstance(code, str) or not code.strip():
        return "", False

    normalized = code.replace("\r\n", "\n").replace("\r", "\n")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            original_tree = ast.parse(normalized)
    except SyntaxError:
        return "", False

    spans, can_strip = _collect_docstring_spans(original_tree)
    if not can_strip:
        return "", False

    if not spans:
        return normalized.strip(), True

    expected_stmt_count = _count_non_docstring_statements(original_tree)

    lines = normalized.splitlines(keepends=True)
    line_bytes = [line.encode("utf-8") for line in lines]
    line_starts: list[int] = []
    running_offset = 0
    for lb in line_bytes:
        line_starts.append(running_offset)
        running_offset += len(lb)

    buffer = bytearray(normalized.encode("utf-8"))

    # Remove spans from bottom to top so earlier byte offsets never shift
    for start_line, start_col, end_line, end_col in sorted(
        spans, key=lambda s: (s[0], s[1]), reverse=True
    ):
        if start_line < 1 or end_line > len(lines):
            return "", False

        start_byte = line_starts[start_line - 1] + start_col
        end_byte = line_starts[end_line - 1] + end_col
        line_start_byte = line_starts[start_line - 1]
        nl_idx = buffer.find(b"\n", end_byte)
        line_end_byte = nl_idx + 1 if nl_idx != -1 else len(buffer)

        prefix_on_line = bytes(buffer[line_start_byte:start_byte])
        suffix_on_line = bytes(buffer[end_byte:line_end_byte])

        if not prefix_on_line.strip() and not suffix_on_line.strip():
            # Docstring occupies standalone line(s); remove the entire line block
            del buffer[line_start_byte:line_end_byte]
        else:
            # Docstring shares a line with code or comments; preserve surrounding code
            semi_match = re.match(rb"^[ \t]*;[ \t]*", suffix_on_line)
            extra_consume = semi_match.end() if semi_match else 0
            del buffer[start_byte : end_byte + extra_consume]

    try:
        cleaned = buffer.decode("utf-8").strip()
    except UnicodeDecodeError:
        return "", False

    if not cleaned:
        return "", False

    # Re-parse cleaned code to confirm valid syntax and untouched executable statements
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            cleaned_tree = ast.parse(cleaned)
    except SyntaxError:
        return "", False

    if _count_non_docstring_statements(cleaned_tree) != expected_stmt_count:
        return "", False

    return cleaned, True


def clean_docstring(raw_docstring: str) -> str:
    """Normalize whitespace in a docstring while preserving natural phrasing."""
    if not isinstance(raw_docstring, str):
        return ""
    return re.sub(r"\s+", " ", raw_docstring).strip()


def is_valid_english_docstring(text: str) -> bool:
    """Check that the cleaned docstring is non-empty, ASCII-dominant, and >= 3 words."""
    if len(text) < 10:
        return False
    if len(text.split()) < 3:
        return False
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return (non_ascii / len(text)) <= 0.2


def _hash_text(text: str) -> str:
    """Return a deterministic SHA-256 digest for normalized duplicate detection."""
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _load_codet5_tokenizer() -> Any:
    """Load the CodeT5 tokenizer from local cache first, falling back to Hub."""
    try:
        return AutoTokenizer.from_pretrained(PRETRAINED_MODEL_NAME, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(PRETRAINED_MODEL_NAME)


def _load_cached_or_remote_dataset() -> Any:
    """
    Load `google/code_x_glue_ct_code_to_text` (`python`) from the local Arrow
    cache without triggering a re-download when already cached.
    """
    cache_dir = Path.home() / ".cache" / "huggingface" / "datasets"
    cached_slug = cache_dir / "google___code_x_glue_ct_code_to_text" / "python"
    if cached_slug.exists():
        prev_offline = os.environ.get("HF_DATASETS_OFFLINE")
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        try:
            return load_dataset(
                DATASET_NAME,
                DATASET_CONFIG,
                download_config=DownloadConfig(local_files_only=True),
            )
        except Exception:
            pass
        finally:
            if prev_offline is None:
                os.environ.pop("HF_DATASETS_OFFLINE", None)
            else:
                os.environ["HF_DATASETS_OFFLINE"] = prev_offline

    return load_dataset(DATASET_NAME, DATASET_CONFIG)


def _summarize_lengths(lengths: list[int]) -> dict[str, float | int]:
    """Compute min, mean, p95, and max token length statistics."""
    if not lengths:
        return {"min": 0, "mean": 0.0, "p95": 0, "max": 0}
    sorted_lens = sorted(lengths)
    p95_idx = min(len(sorted_lens) - 1, int(0.95 * len(sorted_lens)))
    return {
        "min": sorted_lens[0],
        "mean": round(sum(sorted_lens) / len(sorted_lens), 2),
        "p95": sorted_lens[p95_idx],
        "max": sorted_lens[-1],
    }


def process_split(
    raw_split: Any,
    split_name: str,
    target_count: int,
    tokenizer: Any,
    cross_split_source_hashes: set[str],
    cross_split_target_hashes: set[str],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any], set[str], set[str]]:
    """
    Shuffle strictly within `raw_split`, clean and filter samples, deduplicate
    both source code and target docstrings within and across splits, and
    collect up to `target_count` items.
    """
    shuffled_split = raw_split.shuffle(seed=seed)

    kept_records: list[dict[str, Any]] = []
    removal_reasons: Counter[str] = Counter()
    intra_source_hashes: set[str] = set()
    intra_target_hashes: set[str] = set()
    source_token_lengths: list[int] = []
    target_token_lengths: list[int] = []

    scanned = 0
    for row in shuffled_split:
        if len(kept_records) >= target_count:
            break
        scanned += 1

        raw_code = row.get("code")
        raw_docstring = row.get("docstring")

        if (
            not isinstance(raw_code, str)
            or not raw_code.strip()
            or not isinstance(raw_docstring, str)
            or not raw_docstring.strip()
        ):
            removal_reasons["empty_code_or_docstring"] += 1
            continue

        cleaned_doc = clean_docstring(raw_docstring)
        if not is_valid_english_docstring(cleaned_doc):
            removal_reasons["invalid_or_too_short_docstring"] += 1
            continue

        cleaned_code, code_valid = strip_embedded_docstrings(raw_code)
        if not code_valid:
            removal_reasons["invalid_syntax_or_unsafe_strip"] += 1
            continue

        source_hash = _hash_text(cleaned_code)
        if source_hash in intra_source_hashes:
            removal_reasons["duplicate_source_within_split"] += 1
            continue
        if source_hash in cross_split_source_hashes:
            removal_reasons["duplicate_source_across_splits"] += 1
            continue
    

        target_hash = _hash_text(cleaned_doc)
        if target_hash in intra_target_hashes:
            removal_reasons["duplicate_target_within_split"] += 1
            continue
        if target_hash in cross_split_target_hashes:
            removal_reasons["duplicate_target_across_splits"] += 1
            continue

        prefixed_source = f"{CODET5_PREFIX}{cleaned_code}"
        source_len = len(tokenizer.encode(prefixed_source, add_special_tokens=True))
        if source_len > MAX_SOURCE_LENGTH:
            removal_reasons["excessively_long_source"] += 1
            continue

        target_len = len(tokenizer.encode(cleaned_doc, add_special_tokens=True))
        if target_len > MAX_TARGET_LENGTH:
            removal_reasons["excessively_long_target"] += 1
            continue

        intra_source_hashes.add(source_hash)
        intra_target_hashes.add(target_hash)
        source_token_lengths.append(source_len)
        target_token_lengths.append(target_len)

        raw_id = row.get("id")
        sample_id: int | str = (
            int(raw_id) if raw_id is not None else f"{split_name}_fallback_{scanned}"
        )

        kept_records.append(
            {
                "id": sample_id,
                "repo": row.get("repo", ""),
                "func_name": row.get("func_name", ""),
                "source": prefixed_source,
                "code": cleaned_code,
                "target": cleaned_doc,
                "source_tokens": source_len,
                "target_tokens": target_len,
            }
        )

    split_stats = {
        "official_split_total_rows": len(raw_split),
        "rows_scanned": scanned,
        "rows_kept": len(kept_records),
        "rows_removed": sum(removal_reasons.values()),
        "removal_reasons": dict(removal_reasons),
        "duplicates_removed": {
            "source_within_split": removal_reasons["duplicate_source_within_split"],
            "source_across_splits": removal_reasons["duplicate_source_across_splits"],
            "target_within_split": removal_reasons["duplicate_target_within_split"],
            "target_across_splits": removal_reasons["duplicate_target_across_splits"],
        },
        "source_token_stats": _summarize_lengths(source_token_lengths),
        "target_token_stats": _summarize_lengths(target_token_lengths),
        "unique_repos": len({r["repo"] for r in kept_records if r["repo"]}),
    }
    return kept_records, split_stats, intra_source_hashes, intra_target_hashes


def compute_repository_overlap(
    records_by_split: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """
    Compute unique repository counts and pairwise repository intersections
    across train, validation, and test without modifying split membership.
    """
    repos_by_split = {
        split: {r["repo"] for r in records if r.get("repo")}
        for split, records in records_by_split.items()
    }
    train_repos = repos_by_split.get("train", set())
    val_repos = repos_by_split.get("validation", set())
    test_repos = repos_by_split.get("test", set())

    return {
        "unique_repositories": {
            "train": len(train_repos),
            "validation": len(val_repos),
            "test": len(test_repos),
        },
        "intersections": {
            "train_and_validation": len(train_repos & val_repos),
            "train_and_test": len(train_repos & test_repos),
            "validation_and_test": len(val_repos & test_repos),
            "all_three_splits": len(train_repos & val_repos & test_repos),
        },
    }


def save_jsonl(records: list[dict[str, Any]], output_path: Path) -> int:
    """Write records to a UTF-8 JSONL file and return the byte size written."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return output_path.stat().st_size


def build_processed_dataset(
    target_counts: dict[str, int] | None = None,
    output_dir: Path = DATA_PROCESSED_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Load `google/code_x_glue_ct_code_to_text` (`python`), process each
    official split independently, compute duplicate and repository-overlap
    statistics, and persist JSONL splits + identical metadata in `dataset_stats.json`.
    """
    counts = target_counts or DEFAULT_TARGET_COUNTS
    tokenizer = _load_codet5_tokenizer()
    dataset_dict = _load_cached_or_remote_dataset()

    seen_source_hashes: set[str] = set()
    seen_target_hashes: set[str] = set()
    records_by_split: dict[str, list[dict[str, Any]]] = {}
    source_hashes_by_split: dict[str, set[str]] = {}
    target_hashes_by_split: dict[str, set[str]] = {}

    stats_path = output_dir / "dataset_stats.json"
    all_stats: dict[str, Any] = {
        "dataset": DATASET_NAME,
        "config": DATASET_CONFIG,
        "prefix": CODET5_PREFIX,
        "max_source_length": MAX_SOURCE_LENGTH,
        "max_target_length": MAX_TARGET_LENGTH,
        "seed": seed,
        "splits": {},
        "duplicate_verification": {},
        "repository_overlap": {},
        "files": {
            "stats": {"path": str(stats_path)},
        },
    }

    for split_name in ("train", "validation", "test"):
        records, split_stats, split_src_hashes, split_tgt_hashes = process_split(
            raw_split=dataset_dict[split_name],
            split_name=split_name,
            target_count=counts[split_name],
            tokenizer=tokenizer,
            cross_split_source_hashes=seen_source_hashes,
            cross_split_target_hashes=seen_target_hashes,
            seed=seed,
        )
        seen_source_hashes.update(split_src_hashes)
        seen_target_hashes.update(split_tgt_hashes)

        records_by_split[split_name] = records
        source_hashes_by_split[split_name] = split_src_hashes
        target_hashes_by_split[split_name] = split_tgt_hashes

        out_file = output_dir / f"{split_name}.jsonl"
        file_bytes = save_jsonl(records, out_file)

        all_stats["splits"][split_name] = split_stats
        all_stats["files"][split_name] = {
            "path": str(out_file),
            "size_bytes": file_bytes,
            "size_mb": round(file_bytes / (1024**2), 3),
        }

    all_stats["duplicate_verification"] = {
        "kept_unique_sources": {
            s: len(source_hashes_by_split[s]) for s in ("train", "validation", "test")
        },
        "kept_unique_targets": {
            s: len(target_hashes_by_split[s]) for s in ("train", "validation", "test")
        },
        "cross_split_source_overlaps": {
            "train_and_validation": len(
                source_hashes_by_split["train"] & source_hashes_by_split["validation"]
            ),
            "train_and_test": len(
                source_hashes_by_split["train"] & source_hashes_by_split["test"]
            ),
            "validation_and_test": len(
                source_hashes_by_split["validation"] & source_hashes_by_split["test"]
            ),
        },
        "cross_split_target_overlaps": {
            "train_and_validation": len(
                target_hashes_by_split["train"] & target_hashes_by_split["validation"]
            ),
            "train_and_test": len(
                target_hashes_by_split["train"] & target_hashes_by_split["test"]
            ),
            "validation_and_test": len(
                target_hashes_by_split["validation"] & target_hashes_by_split["test"]
            ),
        },
    }
    all_stats["repository_overlap"] = compute_repository_overlap(records_by_split)

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
    return all_stats


if __name__ == "__main__":
    stats = build_processed_dataset()
    print(json.dumps(stats, indent=2))
