"""
CodeExplain AI — Fine-Tuning Training Script
============================================
Fine-tunes Salesforce/codet5-small on the CodeSearchNet Python
(code-to-docstring) subset using:

  Optimizer  : AdamW (PyTorch native torch.optim.AdamW)
  Schedule   : Linear warmup (94 steps) + linear decay (939 total updates)
  Precision  : FP16 AMP via torch.amp API (PyTorch 2.11+); FP32 on CPU
  Batch      : micro-batch=1, gradient accumulation=16 → effective batch=16
  Clipping   : gradient norm clipped to 1.0 (after scaler.unscale_)
  Epochs     : 3
  Checkpoints: per-epoch + latest + best-on-validation-loss

Usage (run from project root, do NOT start without approval):
    .\\venv\\Scripts\\python.exe -m src.training.train_codet5

IMPORTANT RESTRICTIONS
----------------------
- Do NOT run without project-owner approval.
- Do NOT modify src/config.py, codet5_explainer.py, python_parser.py,
  dataset_loader.py, or any processed data files.
- Set USE_GRADIENT_CHECKPOINTING = True only if CUDA OOM occurs during training.
- The test dataset (data/processed/test.jsonl) is NEVER loaded here.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.utils as nn_utils
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# ── MUST be imported first ─────────────────────────────────────────────────────
# src.config fires the Transformers 5.x compatibility patch that converts
# serialized dict AddedTokens for the CodeT5 RobertaTokenizer before any
# tokenizer load attempt.
import src.config as cfg


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — TRAINING CONSTANTS
# These intentionally override batch_size / gradient_accumulation_steps that
# are defined in config.py (which were originally set to 4/4).
# All other hyperparameters (lr, weight_decay, epochs, warmup_ratio, seed, fp16)
# come from TRAINING_CONFIG to maintain a single source of truth.
# ═══════════════════════════════════════════════════════════════════════════════

MICRO_BATCH_SIZE   : int   = 1
GRAD_ACCUM_STEPS   : int   = 16
# Effective batch size = MICRO_BATCH_SIZE × GRAD_ACCUM_STEPS = 16

NUM_EPOCHS         : int   = int(cfg.TRAINING_CONFIG["num_epochs"])         # 3
LEARNING_RATE      : float = float(cfg.TRAINING_CONFIG["learning_rate"])    # 5e-5
WEIGHT_DECAY       : float = float(cfg.TRAINING_CONFIG["weight_decay"])     # 0.01
WARMUP_RATIO       : float = float(cfg.TRAINING_CONFIG["warmup_ratio"])     # 0.1
SEED               : int   = int(cfg.TRAINING_CONFIG["seed"])               # 42
MAX_SRC_LEN        : int   = cfg.MAX_SOURCE_LENGTH                          # 256
MAX_TGT_LEN        : int   = cfg.MAX_TARGET_LENGTH                          # 128
GRAD_CLIP_MAX_NORM : float = 1.0

# Set True only if CUDA OOM occurs — recomputes activations to save ~20-30% VRAM
# at the cost of ~20% slower training.
USE_GRADIENT_CHECKPOINTING: bool = False

# Hardware and precision — resolved at import time
DEVICE  : str  = "cuda" if torch.cuda.is_available() else "cpu"
USE_FP16: bool = bool(cfg.TRAINING_CONFIG.get("fp16", False)) and (DEVICE == "cuda")

# Paths (datasets read-only from config; all run outputs isolated under models/runs/)
TRAIN_JSONL : Path = cfg.DATA_PROCESSED_DIR / "train.jsonl"
VAL_JSONL   : Path = cfg.DATA_PROCESSED_DIR / "validation.jsonl"
# TEST is intentionally not referenced here — it is used only in Step C (evaluation).

RUNS_DIR    : Path = cfg.MODELS_DIR / "runs"

# Existing global directories are NEVER overwritten or auto-promoted by this script:
LEGACY_CHECKPOINTS_DIR : Path = cfg.CHECKPOINTS_DIR   # models/checkpoints/ (untouched)
LEGACY_BEST_MODEL_DIR  : Path = cfg.BEST_MODEL_DIR    # models/best_codet5_model/ (untouched)
LEGACY_HISTORY_FILE    : Path = cfg.LOGS_DIR / "training_history.json"  # (untouched)


@dataclass(frozen=True)
class RunPaths:
    """Isolated per-run output paths under `models/runs/<run_id>/`."""
    run_id:              str
    run_dir:             Path
    checkpoints_dir:     Path
    latest_ckpt:         Path
    oom_diagnostic_ckpt: Path
    best_model_dir:      Path
    logs_dir:            Path
    history_file:        Path


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — UTILITY HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _set_seed(seed: int) -> None:
    """
    Pin all random sources so training is reproducible.
    Sets Python random, NumPy, PyTorch CPU, and all CUDA devices.
    """
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _vram_str() -> str:
    """Return allocated / reserved VRAM as 'alloc/reserved MB', or 'CPU' on CPU."""
    if DEVICE == "cuda" and torch.cuda.is_available():
        alloc    = torch.cuda.memory_allocated()  / 1024 ** 2
        reserved = torch.cuda.memory_reserved()   / 1024 ** 2
        return f"{alloc:.0f}/{reserved:.0f} MB"
    return "CPU"


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}m {s:02d}s"


def _log(msg: str) -> None:
    """Print timestamped message immediately (flush=True ensures visibility in notebooks)."""
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — DATASET
# ═══════════════════════════════════════════════════════════════════════════════

class CodeSummarizationDataset(Dataset):
    """
    Maps a processed JSONL file (from dataset_loader.py) to tokenized
    PyTorch tensors for T5ForConditionalGeneration.

    JSONL RECORD FORMAT
    -------------------
    {"source": "summarize: def add(a, b):...", "target": "Returns the sum of a and b."}
    The 'summarize: ' prefix is already embedded in the source field.

    WHAT EACH __getitem__ RETURNS
    ------------------------------
    input_ids      : [MAX_SRC_LEN]  — encoder input token IDs
    attention_mask : [MAX_SRC_LEN]  — 1 for real tokens, 0 for padding
    labels         : [MAX_TGT_LEN]  — decoder target token IDs

    THE -100 LABEL MASKING TRICK
    ----------------------------
    When T5ForConditionalGeneration computes cross-entropy loss, it iterates
    over every position in the target sequence. If the target is 10 real tokens
    followed by 118 PAD tokens, training the model to predict PAD wastes
    capacity and distorts the loss signal.

    Replacing PAD positions with -100 tells PyTorch's CrossEntropyLoss to
    skip those positions entirely (ignore_index=-100 is the default).
    Only the 10 real target tokens contribute to the gradient.

    T5 LABEL SHIFTING (automatic)
    ------------------------------
    T5ForConditionalGeneration automatically creates decoder_input_ids by
    shifting the labels one position to the right and prepending
    decoder_start_token_id (= pad_token_id = 0 for CodeT5).
    We do NOT need to do this manually.
    """

    def __init__(self, path: Path, tokenizer, name: str = "") -> None:
        self.tokenizer = tokenizer
        self.name      = name
        self.samples: list[dict[str, str]] = []

        if not path.exists():
            raise FileNotFoundError(f"[Dataset] File not found: {path}")

        with open(path, encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, 1):
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    rec = json.loads(stripped)
                except json.JSONDecodeError:
                    _log(f"[Dataset] WARN {name}:L{line_no}: JSON error — skipped")
                    continue
                src = rec.get("source", "").strip()
                tgt = rec.get("target", "").strip()
                if src and tgt:
                    self.samples.append({"source": src, "target": tgt})
                else:
                    _log(f"[Dataset] WARN {name}:L{line_no}: empty source/target — skipped")

        _log(f"[Dataset] '{name}': {len(self.samples):,} samples  ←  {path.name}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.samples[idx]

        # ── Tokenize encoder input (source code with prefix) ──────────────────
        enc = self.tokenizer(
            rec["source"],
            max_length=MAX_SRC_LEN,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        # ── Tokenize decoder target (docstring) ────────────────────────────────
        # CodeT5 uses a shared RobertaTokenizer for both encoder and decoder.
        dec = self.tokenizer(
            rec["target"],
            max_length=MAX_TGT_LEN,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        # ── Mask PAD positions with -100 ───────────────────────────────────────
        pad_id = (self.tokenizer.pad_token_id
                  if self.tokenizer.pad_token_id is not None else 0)
        labels = dec["input_ids"].squeeze(0).clone()
        labels[labels == pad_id] = -100   # CrossEntropyLoss ignores -100

        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels":         labels,
        }


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — DATALOADER BUILDER
# ═══════════════════════════════════════════════════════════════════════════════

def build_dataloaders(tokenizer) -> tuple[DataLoader, DataLoader]:
    """
    Build train and validation DataLoaders.

    WHY num_workers=0
    -----------------
    On Windows, multiprocessing-based DataLoader workers spawn new Python
    processes that re-import all modules including torch and CUDA. This can
    cause deadlocks and CUDA initialization errors. Setting num_workers=0
    loads batches in the main process — slower but safe on Windows.

    WHY pin_memory=True (on CUDA)
    ------------------------------
    'Pinned' (page-locked) CPU memory allows the CUDA driver to perform
    Direct Memory Access (DMA) transfers to the GPU without an intermediate
    copy step. This speeds up .to('cuda') calls for each batch.

    WHY generator seed
    ------------------
    The DataLoader's shuffle uses a torch.Generator. Seeding it ensures that
    the order of training samples is identical across runs with the same SEED,
    making experiments reproducible.
    """
    train_ds = CodeSummarizationDataset(TRAIN_JSONL, tokenizer, "train")
    val_ds   = CodeSummarizationDataset(VAL_JSONL,   tokenizer, "validation")

    gen = torch.Generator()
    gen.manual_seed(SEED)

    train_dl = DataLoader(
        train_ds,
        batch_size=MICRO_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(DEVICE == "cuda"),
        generator=gen,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=MICRO_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(DEVICE == "cuda"),
    )

    _log(
        f"[DataLoader] train: {len(train_dl):,} micro-steps/epoch | "
        f"val: {len(val_dl):,} steps/epoch"
    )
    return train_dl, val_dl


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — MODEL LOADING
# ═══════════════════════════════════════════════════════════════════════════════

def load_model_and_tokenizer(
    checkpoint_path: Optional[Path] = None,
) -> tuple:
    """
    Load tokenizer and model weights.

    Load priority:
      1. checkpoint_path  — when resuming from a saved training checkpoint
      2. cfg.PRETRAINED_MODEL_NAME  — Salesforce/codet5-small from local HF cache

    WHY LOAD IN FP32 FOR TRAINING
    ------------------------------
    AMP (Automatic Mixed Precision) keeps an FP32 master copy of weights for
    optimizer updates. Only the forward pass runs in FP16 (inside autocast).
    Loading with torch_dtype=torch.float32 provides this master copy directly.
    If we loaded in FP16 and created an FP32 copy manually, we'd waste memory
    and add complexity.

    WHY local_files_only=True
    --------------------------
    The HuggingFace Hub client tries to check for model updates on the Hub
    before loading from cache, which requires a network connection. Setting
    local_files_only=True skips that check and loads immediately from the
    local cache at ~/.cache/huggingface/hub. We fall back to the Hub only
    if the local load raises OSError (file not found in cache).
    """
    model_path = str(checkpoint_path) if checkpoint_path else cfg.PRETRAINED_MODEL_NAME
    _log(f"[Setup] Loading tokenizer from: {model_path}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    except OSError:
        _log("[Setup] Local tokenizer load failed; trying Hub (needs network)...")
        tokenizer = AutoTokenizer.from_pretrained(model_path)

    _log(f"[Setup] Loading model (FP32) from: {model_path}")
    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.float32,       # Transformers 5.x API (torch_dtype deprecated)
        )
    except OSError:
        _log("[Setup] Local model load failed; trying Hub (needs network)...")
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_path,
            dtype=torch.float32,       # Transformers 5.x API
        )

    # Defensive: ensure decoder_start_token_id is set (CodeT5 config already has it = 0)
    if model.config.decoder_start_token_id is None:
        model.config.decoder_start_token_id = tokenizer.pad_token_id or 0
        _log(f"[Setup] Set decoder_start_token_id = {model.config.decoder_start_token_id}")

    if USE_GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()
        _log("[Setup] ⚠ Gradient checkpointing ENABLED — saves ~20-30% VRAM, ~20% slower")

    model.to(DEVICE)
    model.train()

    n_params     = sum(p.numel() for p in model.parameters())
    n_trainable  = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _log(
        f"[Setup] Model ready | {n_params:,} params ({n_trainable:,} trainable) | "
        f"{DEVICE.upper()} | VRAM: {_vram_str()}"
    )
    return tokenizer, model


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — OPTIMIZER AND SCHEDULER
# ═══════════════════════════════════════════════════════════════════════════════

def setup_optimizer_and_scheduler(
    model,
    total_optimizer_steps: int,
    warmup_steps: int,
) -> tuple:
    """
    Create AdamW optimizer and linear LR schedule with warmup.

    WHY ADAMW INSTEAD OF ADAM
    --------------------------
    Standard Adam absorbs weight_decay into the gradient, mixing it with the
    adaptive moment estimates (m, v). AdamW decouples weight decay — it applies
    L2 regularization directly to the weights after the adaptive update. This
    produces cleaner regularization and is now the standard for Transformer
    fine-tuning (Loshchilov & Hutter, 2019).

    WHY LINEAR WARMUP + LINEAR DECAY
    ----------------------------------
    At the start of fine-tuning, the model weights are pretrained but the new
    task head gradients are large and unstable. Ramping LR from 0 → peak over
    the first warmup_steps steps prevents those early gradients from causing
    large destructive weight updates that undo pretraining.

    After warmup, LR decays linearly from peak → 0, allowing the model to make
    large updates early (finding the right region of loss landscape) and smaller,
    more precise updates as it converges.

    SCHEDULE STEPS vs MICRO-STEPS
    ------------------------------
    get_linear_schedule_with_warmup counts calls to scheduler.step().
    We call scheduler.step() ONLY after optimizer.step() — once per accumulation
    group, NOT once per micro-batch. This correctly maps:
        warmup_steps=94 → first 94 optimizer updates
        total=939 → all 939 optimizer updates across 3 epochs
    """
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        eps=1e-8,
        betas=(0.9, 0.999),
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optimizer_steps,
    )
    _log(
        f"[Optimizer] AdamW | lr={LEARNING_RATE} | wd={WEIGHT_DECAY} | "
        f"warmup={warmup_steps} steps | total={total_optimizer_steps} opt-steps"
    )
    return optimizer, scheduler


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — TRAINING EPOCH
# ═══════════════════════════════════════════════════════════════════════════════

def _step_optimizer(
    model,
    optimizer,
    scaler,
    use_fp16: bool,
) -> tuple[bool, float]:
    """
    Unscale gradients (FP16), clip global gradient norm, and run optimizer step.

    Returns
    -------
    (step_performed, grad_norm)
        `step_performed` is False when FP16 GradScaler detects inf/NaN
        gradients and skips `optimizer.step()`, lowering the loss scale.
    """
    if use_fp16:
        if scaler is None:
            raise ValueError("use_fp16=True requires a non-None GradScaler instance.")
        # Unscale once per accumulation group before clipping so the clip
        # threshold applies to true FP32 gradient magnitudes.
        scaler.unscale_(optimizer)

    grad_norm = nn_utils.clip_grad_norm_(
        model.parameters(), GRAD_CLIP_MAX_NORM
    ).item()

    if use_fp16:
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        scale_after = scaler.get_scale()
        # PyTorch GradScaler lowers the scale strictly (< scale_before) iff
        # optimizer.step() was skipped due to inf/NaN gradients.
        step_performed = (scale_after >= scale_before) and (scale_after > 0.0)
    else:
        optimizer.step()
        step_performed = True

    return step_performed, grad_norm


def train_one_epoch(
    epoch_idx:    int,
    model,
    train_loader: DataLoader,
    optimizer,
    scheduler,
    scaler,                   # torch.amp.GradScaler | None
    global_step:  int,
) -> tuple[float, int]:
    """
    Run one full training epoch with gradient accumulation and AMP.

    Returns
    -------
    (avg_train_loss, updated_global_step)

    HOW GRADIENT ACCUMULATION WORKS HERE
    -------------------------------------
    We loop over all 5,000 micro-batches in the epoch. For each micro-batch:

      Step A: Run forward pass, compute loss, divide by actual_group_size.
      Step B: Call backward() — this ADDS gradients to .grad tensors
              (it does not replace them). PyTorch accumulates gradients
              naturally when zero_grad() is not called between steps.
      Step C: If this is the last micro-batch in the group:
                1. scaler.unscale_() converts scaled FP16 grads → real FP32
                2. clip_grad_norm_() clips to prevent gradient explosion
                3. scaler.step(optimizer) / optimizer.step() + scaler.update()
                4. ONLY if optimizer step succeeded: scheduler.step() & global_step += 1
                5. optimizer.zero_grad() clears accumulated gradients

    LOSS DIVISION DETAIL
    --------------------
    Each backward() accumulates: grad_total += ∇(loss_i / G)
    After G steps: grad_total = Σ ∇(loss_i/G) = ∇(mean loss over group)
    This is mathematically equivalent to a true batch of G samples.

    'actual_group_size' is normally 16, but equals 8 for the final incomplete
    group (steps 4992–4999 out of 5000).
    """
    model.train()
    optimizer.zero_grad()   # Clear any residual gradients from model loading

    n_batches      = len(train_loader)
    epoch_loss_sum = 0.0
    t_epoch_start  = time.perf_counter()

    # Log roughly 6 times per epoch based on optimizer updates
    expected_opt_updates = max(1, math.ceil(n_batches / GRAD_ACCUM_STEPS))
    log_every = max(1, expected_opt_updates // 6)

    for step_idx, batch in enumerate(train_loader):

        # ── Determine actual accumulation group size ───────────────────────────
        group_start       = (step_idx // GRAD_ACCUM_STEPS) * GRAD_ACCUM_STEPS
        actual_group_size = min(GRAD_ACCUM_STEPS, n_batches - group_start)

        # Trigger optimizer update when: at an accumulation boundary OR last batch
        is_last_in_group = (
            (step_idx + 1) % GRAD_ACCUM_STEPS == 0
            or step_idx == n_batches - 1
        )

        # ── Move batch to GPU ──────────────────────────────────────────────────
        input_ids      = batch["input_ids"].to(DEVICE,      non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        labels         = batch["labels"].to(DEVICE,         non_blocking=True)

        # ── Forward pass ───────────────────────────────────────────────────────
        if USE_FP16:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                outputs    = model(input_ids=input_ids,
                                   attention_mask=attention_mask,
                                   labels=labels)
                raw_loss   = outputs.loss                      # FP32 scalar
                acc_loss   = raw_loss / actual_group_size      # normalized for accumulation

            scaler.scale(acc_loss).backward()
        else:
            outputs    = model(input_ids=input_ids,
                               attention_mask=attention_mask,
                               labels=labels)
            raw_loss   = outputs.loss
            acc_loss   = raw_loss / actual_group_size
            acc_loss.backward()

        # Track the un-normalized loss for reporting the epoch average
        epoch_loss_sum += raw_loss.item()

        # ── Optimizer update (at accumulation boundary) ────────────────────────
        if is_last_in_group:
            step_performed, grad_norm = _step_optimizer(
                model, optimizer, scaler, USE_FP16
            )

            if step_performed:
                # Advance LR schedule and global_step ONLY when weights updated
                scheduler.step()
                global_step += 1
            else:
                scale_now = scaler.get_scale() if scaler is not None else 0.0
                _log(
                    f"  [AMP] ⚠ GradScaler skipped optimizer & scheduler step at "
                    f"E{epoch_idx+1} micro {step_idx+1}/{n_batches} "
                    f"(inf/NaN gradients; new scale={scale_now:.0f})"
                )

            # Always zero accumulated gradients (including skipped inf/NaN grads)
            optimizer.zero_grad()

            # ── Progress log ───────────────────────────────────────────────────
            if (step_performed and global_step % log_every == 0) or step_idx == n_batches - 1:
                running_avg = epoch_loss_sum / (step_idx + 1)
                lr_now      = scheduler.get_last_lr()[0]
                _log(
                    f"  E{epoch_idx+1}/{NUM_EPOCHS} | "
                    f"micro {step_idx+1:>5}/{n_batches} | "
                    f"opt_step {global_step:>4} | "
                    f"loss {running_avg:.4f} | "
                    f"lr {lr_now:.2e} | "
                    f"‖g‖ {grad_norm:.3f} | "
                    f"VRAM {_vram_str()}"
                )

    avg_loss = epoch_loss_sum / n_batches
    elapsed  = time.perf_counter() - t_epoch_start
    _log(
        f"[Epoch {epoch_idx+1}] TRAIN complete | "
        f"avg_loss={avg_loss:.4f} | elapsed={_fmt_time(elapsed)}"
    )
    return avg_loss, global_step


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — VALIDATION EPOCH
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(
    epoch_idx:  int,
    model,
    val_loader: DataLoader,
) -> float:
    """
    Compute validation loss without updating weights or tracking gradients.

    Returns
    -------
    avg_val_loss : float

    WHY model.eval()
    ----------------
    CodeT5 uses dropout (randomly zeroing neurons during training for
    regularization). In eval mode, dropout is disabled so the validation loss
    is deterministic — the same batch gives the same loss every time.
    If we forgot model.eval(), validation loss would have random variance,
    making it hard to detect genuine improvements.

    WHY torch.no_grad()
    --------------------
    During a forward pass, PyTorch records every operation in a computation
    graph so it can compute gradients via backward(). This graph occupies
    significant memory (~50% of forward pass activations).
    torch.no_grad() disables graph recording — we don't need gradients here,
    so we save that memory and skip the graph-building overhead.

    WHAT WE DO NOT TOUCH DURING VALIDATION
    ----------------------------------------
    - optimizer.step()      ← not called
    - scheduler.step()      ← not called
    - scaler.step/update()  ← not called
    - optimizer.zero_grad() ← not called
    - global_step           ← not modified
    Validation is purely observational.
    """
    model.eval()
    total_loss = 0.0
    n_batches  = len(val_loader)
    t_start    = time.perf_counter()

    with torch.no_grad():
        for batch in val_loader:
            input_ids      = batch["input_ids"].to(DEVICE,      non_blocking=True)
            attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
            labels         = batch["labels"].to(DEVICE,         non_blocking=True)

            if USE_FP16:
                with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(input_ids=input_ids,
                                    attention_mask=attention_mask,
                                    labels=labels)
            else:
                outputs = model(input_ids=input_ids,
                                attention_mask=attention_mask,
                                labels=labels)

            if outputs.loss is not None:
                total_loss += outputs.loss.item()

    # Restore training mode immediately after validation
    model.train()

    avg_loss = total_loss / n_batches if n_batches > 0 else float("inf")
    elapsed  = time.perf_counter() - t_start
    _log(
        f"[Epoch {epoch_idx+1}] VAL  complete | "
        f"avg_loss={avg_loss:.4f} | elapsed={_fmt_time(elapsed)}"
    )
    return avg_loss


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9 — CHECKPOINT MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

def _dir_has_files(path: Path) -> bool:
    """Return True if `path` exists as a directory and is non-empty."""
    return path.is_dir() and any(path.iterdir())


def _fmt_metric(value: object) -> str:
    """Format numeric metrics cleanly while tolerating missing/None values."""
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return f"{float(value):.4f}"
    return str(value)


def _build_state(
    epoch: int,
    global_step: int,
    train_loss: Optional[float],
    val_loss: Optional[float],
    best_val_loss: float,
    train_history: list[float],
    val_history: list[float],
    has_scaler_state: bool = False,
    checkpoint_type: str = "completed_epoch",
    resumable: bool = True,
    completed_epoch: bool = True,
) -> dict:
    """Assemble the training_state.json metadata dictionary."""
    return {
        "checkpoint_type":    checkpoint_type,
        "resumable":          resumable,
        "completed_epoch":    completed_epoch,
        "epoch":              epoch,
        "global_step":        global_step,
        "train_loss":         round(train_loss, 6) if train_loss is not None else None,
        "val_loss":           round(val_loss, 6) if val_loss is not None else None,
        "best_val_loss":      (
            round(best_val_loss, 6) if math.isfinite(best_val_loss) else None
        ),
        "train_loss_history": [round(x, 6) for x in train_history],
        "val_loss_history":   [round(x, 6) for x in val_history],
        "has_scaler_state":   bool(has_scaler_state),
        "config": {
            "micro_batch_size": MICRO_BATCH_SIZE,
            "grad_accum_steps": GRAD_ACCUM_STEPS,
            "effective_batch":  MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS,
            "learning_rate":    LEARNING_RATE,
            "num_epochs":       NUM_EPOCHS,
            "max_src_len":      MAX_SRC_LEN,
            "max_tgt_len":      MAX_TGT_LEN,
            "fp16":             USE_FP16,
            "gradient_checkpointing": USE_GRADIENT_CHECKPOINTING,
            "device":           DEVICE,
        },
    }


def _verify_staged_checkpoint(staging_dir: Path, expect_scaler: bool) -> None:
    """Verify all required checkpoint files exist and are non-empty before swap."""
    required = ["config.json", "optimizer.pt", "scheduler.pt", "training_state.json"]
    if expect_scaler:
        required.append("scaler.pt")

    for fname in required:
        fpath = staging_dir / fname
        if not fpath.is_file() or fpath.stat().st_size == 0:
            raise RuntimeError(f"Incomplete staged checkpoint: missing/empty '{fname}'")

    has_weights = any(
        (staging_dir / w).is_file() and (staging_dir / w).stat().st_size > 0
        for w in ("model.safetensors", "pytorch_model.bin")
    )
    if not has_weights:
        raise RuntimeError("Incomplete staged checkpoint: missing model weight file.")


def create_run_paths(
    runs_root: Path = RUNS_DIR,
    run_name: Optional[str] = None,
) -> RunPaths:
    """
    Create an isolated per-run directory layout under `models/runs/<run_id>/`.

    Safety guarantees
    -----------------
    - Never touches existing `models/checkpoints/`, `models/best_codet5_model/`,
      or `outputs/logs/training_history.json`.
    - If the target run directory already exists, raises `FileExistsError`
      immediately (`exist_ok=False`) and aborts safely without modifying files.
    """
    if run_name is None:
        run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000:06d}"
    else:
        cleaned = run_name.strip()
        if not cleaned or Path(cleaned).name != cleaned or cleaned in {".", ".."}:
            raise ValueError(f"[Safety] Invalid run_name '{run_name}'. Must be a simple folder name.")
        run_id = cleaned

    run_dir = runs_root / run_id
    if run_dir.exists():
        raise FileExistsError(
            f"[Safety] Run directory already exists: {run_dir}. "
            f"Aborting safely without overwriting any existing checkpoints or history."
        )

    runs_root.mkdir(parents=True, exist_ok=True)
    # exist_ok=False enforces atomic directory creation at the OS level
    run_dir.mkdir(parents=False, exist_ok=False)

    checkpoints_dir = run_dir / "checkpoints"
    best_model_dir  = run_dir / "best_codet5_model"
    logs_dir        = run_dir / "logs"

    checkpoints_dir.mkdir(parents=False, exist_ok=False)
    best_model_dir.mkdir(parents=False, exist_ok=False)
    logs_dir.mkdir(parents=False, exist_ok=False)

    return RunPaths(
        run_id=run_id,
        run_dir=run_dir,
        checkpoints_dir=checkpoints_dir,
        latest_ckpt=checkpoints_dir / "latest",
        oom_diagnostic_ckpt=checkpoints_dir / "oom_emergency_diagnostic",
        best_model_dir=best_model_dir,
        logs_dir=logs_dir,
        history_file=logs_dir / "training_history.json",
    )


def _assert_not_legacy_target(path: Path) -> None:
    """Block any write attempt targeting shared legacy checkpoint/best-model paths."""
    resolved = path.resolve()
    protected = (
        LEGACY_CHECKPOINTS_DIR.resolve(),
        LEGACY_BEST_MODEL_DIR.resolve(),
        LEGACY_HISTORY_FILE.resolve(),
    )
    for prot in protected:
        if resolved == prot or prot in resolved.parents:
            raise PermissionError(
                f"[Safety] Refusing to write into protected legacy path '{path}'. "
                f"All training outputs must stay inside a unique directory under {RUNS_DIR}."
            )


def save_checkpoint(
    path: Path,
    model,
    tokenizer,
    optimizer,
    scheduler,
    state: dict,
    label: str = "checkpoint",
    scaler=None,
    overwrite: bool = False,
) -> None:
    """
    Atomically save a checkpoint to `path` via a sibling staging directory.

    Protection guarantees
    ---------------------
    1. Explicitly refuses to write into protected legacy directories
       (`models/checkpoints/`, `models/best_codet5_model/`, `outputs/logs/`).
    2. If `overwrite=False` and `path` already contains files, raises
       `FileExistsError` without modifying `path`.
    3. All artifacts are written and verified in a staging directory before
       swapping into `path`. If serialization fails mid-save, any previous
       artifact within the same run stays completely intact.
    4. If `scaler` is provided (FP16 AMP), `scaler.state_dict()` is saved to
       `scaler.pt` and recorded in `training_state.json`.
    """
    _assert_not_legacy_target(path)

    if not overwrite and _dir_has_files(path):
        raise FileExistsError(
            f"[Ckpt] Refusing to overwrite existing '{label}' at {path}."
        )

    if overwrite and _dir_has_files(path):
        old_state = load_checkpoint_state(path)
        if old_state is not None:
            _log(
                f"[Ckpt] Updating in-run '{label}' at {path.name}: "
                f"epoch {old_state.get('epoch', '?')} "
                f"val={_fmt_metric(old_state.get('val_loss'))}"
                f" → epoch {state.get('epoch', '?')} "
                f"val={_fmt_metric(state.get('val_loss'))}"
            )
        else:
            _log(f"[Ckpt] Updating in-run '{label}' at {path.name}")

    path.parent.mkdir(parents=True, exist_ok=True)
    uid = f"{os.getpid()}_{time.time_ns()}"
    staging_dir = path.parent / f".tmp_{path.name}_{uid}"
    backup_dir  = path.parent / f".bak_{path.name}_{uid}"

    state_to_save = dict(state)
    state_to_save["has_scaler_state"] = scaler is not None

    staging_dir.mkdir(parents=True, exist_ok=False)
    try:
        model.save_pretrained(staging_dir)
        tokenizer.save_pretrained(staging_dir)
        torch.save(optimizer.state_dict(), staging_dir / "optimizer.pt")
        torch.save(scheduler.state_dict(), staging_dir / "scheduler.pt")
        if scaler is not None:
            torch.save(scaler.state_dict(), staging_dir / "scaler.pt")

        (staging_dir / "training_state.json").write_text(
            json.dumps(state_to_save, indent=2), encoding="utf-8"
        )
        _verify_staged_checkpoint(staging_dir, expect_scaler=(scaler is not None))

        # Preserve any existing destination via backup dir until swap completes
        had_existing = path.exists()
        if had_existing:
            os.rename(str(path), str(backup_dir))

        try:
            os.rename(str(staging_dir), str(path))
        except Exception:
            if had_existing and backup_dir.exists() and not path.exists():
                os.rename(str(backup_dir), str(path))
            raise

        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    _log(f"[Ckpt] ✅ Saved '{label}' atomically → {path}")


def load_checkpoint_state(path: Path) -> Optional[dict]:
    """Read training_state.json from path; return None if missing or unreadable."""
    state_file = path / "training_state.json"
    if state_file.is_file():
        try:
            data = json.loads(state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception as exc:
            _log(f"[Ckpt] Could not read {state_file}: {exc}")
    return None


def is_resumable_checkpoint(path: Path) -> tuple[bool, Optional[dict], str]:
    """
    Validate that `path` holds a consistent, completed-epoch checkpoint.
    Rejects OOM diagnostic snapshots and incomplete checkpoints so resume
    can never restart an interrupted epoch with mid-epoch weights/scheduler.
    """
    state = load_checkpoint_state(path)
    if state is None:
        return False, None, "No readable training_state.json found."

    if (
        state.get("checkpoint_type") != "completed_epoch"
        or state.get("resumable") is not True
        or state.get("completed_epoch") is not True
    ):
        ckpt_type = state.get("checkpoint_type", "unknown")
        return (
            False,
            state,
            f"Checkpoint type '{ckpt_type}' is marked non-resumable/incomplete.",
        )

    epoch = int(state.get("epoch", 0) or 0)
    if epoch < 1:
        return False, state, f"Invalid completed epoch count: {epoch}."

    has_weights = any(
        (path / w).is_file() for w in ("model.safetensors", "pytorch_model.bin")
    )
    required = [path / "config.json", path / "optimizer.pt", path / "scheduler.pt"]
    if not has_weights or any(not p.is_file() for p in required):
        return False, state, "Missing required weight, optimizer, or scheduler files."

    return True, state, "OK"


def restore_optimizer_scheduler(
    path: Path, optimizer, scheduler, scaler=None
) -> dict[str, bool]:
    """
    Load optimizer.pt, scheduler.pt, and (when FP16 is active) scaler.pt
    from a checkpoint directory. Handles CPU/FP32 runs cleanly.
    """
    status = {"optimizer": False, "scheduler": False, "scaler": False}
    opt_pt    = path / "optimizer.pt"
    sched_pt  = path / "scheduler.pt"
    scaler_pt = path / "scaler.pt"

    if opt_pt.is_file():
        optimizer.load_state_dict(
            torch.load(opt_pt, map_location=DEVICE, weights_only=True)
        )
        status["optimizer"] = True
        _log(f"[Resume] Optimizer state restored from {opt_pt.name}")
    else:
        _log(f"[Resume] ⚠ optimizer.pt not found — starting with fresh optimizer")

    if sched_pt.is_file():
        scheduler.load_state_dict(
            torch.load(sched_pt, map_location=DEVICE, weights_only=True)
        )
        status["scheduler"] = True
        _log(f"[Resume] Scheduler state restored from {sched_pt.name}")
    else:
        _log(f"[Resume] ⚠ scheduler.pt not found — starting with fresh scheduler")

    if scaler is not None:
        if scaler_pt.is_file():
            scaler.load_state_dict(
                torch.load(scaler_pt, map_location=DEVICE, weights_only=True)
            )
            status["scaler"] = True
            _log(
                f"[Resume] GradScaler state restored from {scaler_pt.name} "
                f"(scale={scaler.get_scale():.0f})"
            )
        else:
            _log("[Resume] ⚠ scaler.pt not found — using default GradScaler state")
    elif scaler_pt.is_file():
        _log("[Resume] ℹ Ignoring scaler.pt because FP16/GradScaler is disabled (CPU/FP32).")

    return status


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 10 — HISTORY FILE
# ═══════════════════════════════════════════════════════════════════════════════

def save_history(
    train_history: list[float],
    val_history:   list[float],
    history_file:  Path,
    run_id:        Optional[str] = None,
    resumed_from:  Optional[Path] = None,
) -> None:
    """
    Atomically write loss curves inside the active run directory's logs folder.
    """
    _assert_not_legacy_target(history_file)
    history_file.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id":             run_id,
        "resumed_from":       str(resumed_from) if resumed_from else None,
        "epochs":             list(range(1, len(train_history) + 1)),
        "train_loss_history": [round(x, 6) for x in train_history],
        "val_loss_history":   [round(x, 6) for x in val_history],
        "best_val_loss":      round(min(val_history), 6)        if val_history else None,
        "best_epoch":         int(val_history.index(min(val_history)) + 1) if val_history else None,
    }
    tmp_history = history_file.parent / f".tmp_history_{os.getpid()}_{time.time_ns()}.json"
    tmp_history.write_text(json.dumps(record, indent=2), encoding="utf-8")
    os.replace(str(tmp_history), str(history_file))
    _log(f"[History] Saved → {history_file}")


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 11 — OOM EMERGENCY RECOVERY
# ═══════════════════════════════════════════════════════════════════════════════

def _emergency_save(
    model,
    tokenizer,
    optimizer,
    scheduler,
    partial_epoch_idx: int,
    global_step: int,
    best_val_loss: float,
    train_history: list[float],
    val_history: list[float],
    latest_ckpt: Path,
    diagnostic_ckpt: Path,
    scaler=None,
    oom_err: Optional[BaseException] = None,
) -> Optional[Path]:
    """
    Handle CUDA OOM safely without corrupting completed-epoch checkpoints.

    Behavior
    --------
    1. Releases unused CUDA cache.
    2. NEVER modifies or overwrites `latest_ckpt`, `best_model_dir`, or any
       existing legacy checkpoints under `models/checkpoints/` / `models/best_codet5_model/`.
    3. Explicitly reports whether any completed-epoch checkpoint exists
       (Epoch 1 OOM -> none exists; Epoch 2+ OOM -> latest completed epoch kept).
    4. Writes a separate non-resumable diagnostic snapshot to `diagnostic_ckpt`
       within the active run directory (`overwrite=False`).
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    is_valid_latest, latest_state, _ = is_resumable_checkpoint(latest_ckpt)
    if partial_epoch_idx == 0 and not train_history:
        _log(
            "[OOM] OOM occurred during Epoch 1 — NO completed-epoch checkpoint exists "
            "to resume from."
        )
    elif is_valid_latest and latest_state is not None:
        _log(
            f"[OOM] Preserving valid completed-epoch checkpoint at {latest_ckpt} "
            f"(epoch={latest_state['epoch']}, step={latest_state['global_step']}, "
            f"val_loss={_fmt_metric(latest_state.get('val_loss'))})."
        )
    else:
        _log(
            f"[OOM] Completed epochs recorded ({len(train_history)}), though no "
            f"resumable checkpoint was found at {latest_ckpt}; nothing overwritten."
        )

    diag_state = _build_state(
        epoch=partial_epoch_idx,
        global_step=global_step,
        train_loss=train_history[-1] if train_history else None,
        val_loss=val_history[-1] if val_history else None,
        best_val_loss=best_val_loss,
        train_history=train_history,
        val_history=val_history,
        has_scaler_state=(scaler is not None),
        checkpoint_type="oom_diagnostic",
        resumable=False,
        completed_epoch=False,
    )
    diag_state["interrupted_epoch"] = partial_epoch_idx + 1
    diag_state["oom_error"] = str(oom_err) if oom_err else "CUDA OutOfMemoryError"
    diag_state["note"] = (
        "Diagnostic snapshot only — NOT resumable because mid-epoch weights, "
        "optimizer, and scheduler states do not match an epoch boundary."
    )

    try:
        save_checkpoint(
            diagnostic_ckpt,
            model,
            tokenizer,
            optimizer,
            scheduler,
            diag_state,
            label="oom-diagnostic",
            scaler=scaler,
            overwrite=False,
        )
        _log(f"[OOM] Separate diagnostic snapshot saved (resumable=False) → {diagnostic_ckpt}")
        return diagnostic_ckpt
    except Exception as exc:
        _log(f"[OOM] Diagnostic save failed (completed checkpoints remain untouched): {exc}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 12 — MAIN ORCHESTRATION
# ═══════════════════════════════════════════════════════════════════════════════

def main(
    run_name: Optional[str] = None,
    resume_from: Optional[Path] = None,
    runs_root: Path = RUNS_DIR,
) -> Optional[RunPaths]:
    """
    Full training pipeline with strict run isolation:
      1.  Create a unique run directory under `models/runs/`; abort safely if it exists.
          Existing `models/checkpoints/`, `models/best_codet5_model/`, and
          `outputs/logs/training_history.json` are never overwritten or auto-promoted.
      2.  Set random seeds for reproducibility.
      3.  Optionally load weights/states from `--resume-from` (read-only),
          still writing all new outputs strictly into the new run directory.
      4.  Load tokenizer and model, build DataLoaders, compute exact schedule.
      5.  Run NUM_EPOCHS of: train_one_epoch → evaluate → atomic run-local saves.
    """
    _log("=" * 70)
    _log("CodeExplain AI — Fine-Tuning  |  Salesforce/codet5-small")
    gpu_name = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
    _log(f"Device    : {DEVICE.upper()} ({gpu_name})")
    _log(f"FP16 AMP  : {USE_FP16}  |  Gradient checkpointing: {USE_GRADIENT_CHECKPOINTING}")
    _log(f"Micro-batch: {MICRO_BATCH_SIZE}  |  Accum: {GRAD_ACCUM_STEPS}  "
         f"|  Effective batch: {MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS}")
    _log("=" * 70)

    # ── 1. Validate optional resume source (read-only) before creating run dir ─
    resume_epoch: int           = 0
    resume_step:  int           = 0
    best_val_loss: float        = float("inf")
    train_history: list[float]  = []
    val_history:   list[float]  = []
    resume_ckpt: Optional[Path] = None

    if resume_from is not None:
        resume_path = Path(resume_from)
        ok_resume, latest_state, reason = is_resumable_checkpoint(resume_path)
        if not ok_resume or latest_state is None:
            _log(f"[Safety] Cannot resume from '{resume_path}': {reason}")
            raise ValueError(f"Checkpoint '{resume_path}' is not resumable: {reason}")
        resume_epoch  = int(latest_state["epoch"])
        resume_step   = int(latest_state["global_step"])
        saved_best    = latest_state.get("best_val_loss")
        best_val_loss = float(saved_best) if saved_best is not None else float("inf")
        train_history = list(latest_state.get("train_loss_history", []))
        val_history   = list(latest_state.get("val_loss_history", []))
        resume_ckpt   = resume_path
        if resume_epoch >= NUM_EPOCHS:
            _log(
                f"[Resume] Checkpoint already completed {resume_epoch}/{NUM_EPOCHS} epochs. "
                f"Nothing left to train."
            )
            return None

    # ── 2. Create unique run directory (aborts safely if it already exists) ───
    run_paths = create_run_paths(runs_root=runs_root, run_name=run_name)
    _log(f"[Run] Created isolated run directory → {run_paths.run_dir}")
    _log(f"[Run] Legacy checkpoints & best model remain untouched (no auto-promotion).")
    if resume_ckpt is not None:
        _log(
            f"[Resume] Read-only source: {resume_ckpt} "
            f"(resuming epoch {resume_epoch + 1}, step {resume_step}; "
            f"new outputs go to {run_paths.run_dir})"
        )

    _set_seed(SEED)

    # ── 3. Load model + tokenizer ──────────────────────────────────────────────
    tokenizer, model = load_model_and_tokenizer(resume_ckpt)

    # ── 4. Build DataLoaders ───────────────────────────────────────────────────
    train_loader, val_loader = build_dataloaders(tokenizer)

    # ── 5. Exact optimizer-step calculation ───────────────────────────────────
    n_micro          = len(train_loader)                                   # 5,000
    steps_per_epoch  = math.ceil(n_micro / GRAD_ACCUM_STEPS)              # 313
    total_opt_steps  = steps_per_epoch * NUM_EPOCHS                        # 939
    warmup_steps     = max(1, round(WARMUP_RATIO * total_opt_steps))       # 94

    _log(
        f"[Schedule] {n_micro:,} micro-steps/epoch | "
        f"{steps_per_epoch} opt-updates/epoch | "
        f"{total_opt_steps} total | {warmup_steps} warmup"
    )

    # ── 6. Optimizer + scheduler + GradScaler ──────────────────────────────────
    optimizer, scheduler = setup_optimizer_and_scheduler(
        model, total_opt_steps, warmup_steps
    )
    scaler = torch.amp.GradScaler("cuda") if USE_FP16 else None

    if resume_ckpt is not None:
        restore_optimizer_scheduler(resume_ckpt, optimizer, scheduler, scaler=scaler)

    # ── 7. Main epoch loop ─────────────────────────────────────────────────────
    global_step = resume_step

    for epoch_idx in range(resume_epoch, NUM_EPOCHS):
        _log(f"\n{'─' * 60}")
        _log(f"Epoch {epoch_idx + 1} / {NUM_EPOCHS}")
        _log(f"{'─' * 60}")

        # ── Training ──────────────────────────────────────────────────────────
        try:
            train_loss, global_step = train_one_epoch(
                epoch_idx, model, train_loader,
                optimizer, scheduler, scaler, global_step,
            )
        except torch.cuda.OutOfMemoryError as oom_err:
            _log("\n" + "!" * 60)
            _log(f"CUDA OUT OF MEMORY — epoch {epoch_idx + 1}, step {global_step}")
            _log(f"Error: {oom_err}")
            _log("Recommended: Set USE_GRADIENT_CHECKPOINTING = True at top of file.")
            _emergency_save(
                model, tokenizer, optimizer, scheduler,
                epoch_idx, global_step, best_val_loss,
                train_history, val_history,
                latest_ckpt=run_paths.latest_ckpt,
                diagnostic_ckpt=run_paths.oom_diagnostic_ckpt,
                scaler=scaler,
                oom_err=oom_err,
            )
            _log("!" * 60)
            raise  # Re-raise — do NOT continue

        # ── Validation ────────────────────────────────────────────────────────
        val_loss = evaluate(epoch_idx, model, val_loader)

        # Update run-local history
        train_history.append(train_loss)
        val_history.append(val_loss)
        save_history(
            train_history,
            val_history,
            history_file=run_paths.history_file,
            run_id=run_paths.run_id,
            resumed_from=resume_ckpt,
        )

        # ── Build completed-epoch checkpoint state ────────────────────────────
        current_best = min(best_val_loss, val_loss)
        state = _build_state(
            epoch=epoch_idx + 1,
            global_step=global_step,
            train_loss=train_loss,
            val_loss=val_loss,
            best_val_loss=current_best,
            train_history=train_history,
            val_history=val_history,
            has_scaler_state=(scaler is not None),
            checkpoint_type="completed_epoch",
            resumable=True,
            completed_epoch=True,
        )
        state["run_id"] = run_paths.run_id

        # ── Per-epoch checkpoint (never overwrites existing epoch dir) ────────
        epoch_path = run_paths.checkpoints_dir / f"epoch_{epoch_idx + 1}"
        save_checkpoint(
            epoch_path, model, tokenizer, optimizer, scheduler,
            state, label=f"epoch-{epoch_idx + 1}",
            scaler=scaler,
            overwrite=False,
        )

        # ── Run-local latest checkpoint ───────────────────────────────────────
        save_checkpoint(
            run_paths.latest_ckpt, model, tokenizer, optimizer, scheduler,
            state, label="latest",
            scaler=scaler,
            overwrite=True,
        )

        # ── Run-local best model (atomic; never auto-promoted to models/best) ─
        if val_loss < best_val_loss:
            _log(
                f"[Best] ✨ New best val_loss for run: {val_loss:.4f} "
                f"(previous best: {_fmt_metric(best_val_loss)})"
            )
            save_checkpoint(
                run_paths.best_model_dir, model, tokenizer, optimizer, scheduler,
                state, label="run-best-model",
                scaler=scaler,
                overwrite=True,
            )
            best_val_loss = val_loss
        else:
            _log(
                f"[Best] val_loss {val_loss:.4f} ≥ best {_fmt_metric(best_val_loss)} "
                f"— run best model unchanged"
            )

        # ── Epoch summary ─────────────────────────────────────────────────────
        _log(
            f"\n[Epoch {epoch_idx+1}] ═ SUMMARY ══════════════════\n"
            f"  run_id     : {run_paths.run_id}\n"
            f"  train_loss : {train_loss:.4f}\n"
            f"  val_loss   : {val_loss:.4f}\n"
            f"  best_val   : {best_val_loss:.4f}\n"
            f"  opt_step   : {global_step}\n"
            f"  VRAM       : {_vram_str()}\n"
            f"  {'NEW BEST ✨' if val_loss <= best_val_loss else 'no improvement'}"
        )

    # ── Training complete ──────────────────────────────────────────────────────
    _log("\n" + "=" * 70)
    _log("Training complete!")
    _log(f"  Run directory    : {run_paths.run_dir}")
    _log(f"  Best val_loss    : {best_val_loss:.4f}")
    _log(f"  Run best model   : {run_paths.best_model_dir}")
    _log(f"  Run history file : {run_paths.history_file}")
    _log(f"  Note             : {LEGACY_BEST_MODEL_DIR} was NOT modified (no auto-promotion).")
    _log("=" * 70)
    return run_paths


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Salesforce/codet5-small in an isolated models/runs/ directory."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional unique directory name under models/runs/ (aborts if it already exists).",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional read-only path to a completed-epoch checkpoint to resume into a new run directory.",
    )
    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    args = _parse_args()
    try:
        main(run_name=args.run_name, resume_from=args.resume_from)
    except FileExistsError as exc:
        _log(str(exc))
        sys.exit(1)
