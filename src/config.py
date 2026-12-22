"""
CodeExplain AI - Centralized Project Configuration
=================================================
This module defines all paths, hyperparameters, model constants, hardware
settings, and library compatibility patches for CodeExplain AI.
"""

from pathlib import Path
import os
import torch

# Suppress Hugging Face symlink warnings on Windows without Developer Mode
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# =========================================================================
# COMPATIBILITY PATCH: Hugging Face Transformers 5.x + Legacy CodeT5 Tokenizer
# =========================================================================
# Transformers 5.x expects AddedToken or str in TokenizersBackend._add_tokens.
# Salesforce/codet5-small stores extra_id special tokens as serialized dicts
# in tokenizer_config.json. This patch transparently converts dicts to AddedToken.
try:
    import transformers.tokenization_utils_tokenizers as tut
    from tokenizers import AddedToken

    if hasattr(tut, "TokenizersBackend") and hasattr(tut.TokenizersBackend, "_add_tokens"):
        _orig_add_tokens = tut.TokenizersBackend._add_tokens

        def _patched_add_tokens(self, new_tokens, special_tokens=False):
            normalized_tokens = []
            for tok in new_tokens:
                if isinstance(tok, dict):
                    d = dict(tok)
                    content = d.pop("content")
                    d.pop("__type", None)
                    normalized_tokens.append(AddedToken(content, **d, special=True))
                else:
                    normalized_tokens.append(tok)
            return _orig_add_tokens(self, normalized_tokens, special_tokens=special_tokens)

        tut.TokenizersBackend._add_tokens = _patched_add_tokens
except Exception:
    pass

# ==========================================
# 1. DIRECTORY & PATH CONFIGURATION
# ==========================================
SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent

DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
BEST_MODEL_DIR = MODELS_DIR / "best_codet5_model"

OUTPUTS_DIR = BASE_DIR / "outputs"
LOGS_DIR = OUTPUTS_DIR / "logs"
EVAL_RESULTS_DIR = OUTPUTS_DIR / "eval_results"

# Ensure all critical runtime directories exist
for path in [DATA_RAW_DIR, DATA_PROCESSED_DIR, CHECKPOINTS_DIR, BEST_MODEL_DIR, LOGS_DIR, EVAL_RESULTS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. HARDWARE & COMPUTE CONFIGURATION
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
USE_FP16 = torch.cuda.is_available()

# ==========================================
# 3. MODEL CONFIGURATION
# ==========================================
PRETRAINED_MODEL_NAME = "Salesforce/codet5-small"

# Token sequence limits optimized for 4 GB GPU VRAM
MAX_SOURCE_LENGTH = 256    # Input code tokens
MAX_TARGET_LENGTH = 128    # Output explanation tokens

# ==========================================
# 4. GENERATION / INFERENCE PARAMETERS
# ==========================================
GENERATION_CONFIG = {
    "num_beams": 4,               # Beam search width (balances exploration vs latency)
    "early_stopping": True,       # Stop when all beams produce EOS token
    "no_repeat_ngram_size": 2,    # Prevents repetitive generation loops
    "repetition_penalty": 2.0,    # Penalizes tokens repeated verbatim
    "length_penalty": 1.0,        # Moderate length penalty (neither favors ultra-short nor long)
    "max_new_tokens": 128,        # Maximum tokens generated in one pass
}

# ==========================================
# 5. TRAINING HYPERPARAMETERS (4 GB VRAM TUNED)
# ==========================================
TRAINING_CONFIG = {
    "batch_size": 4,                     # Micro-batch size per GPU step to prevent VRAM OOM
    "gradient_accumulation_steps": 4,   # Effective batch size = 4 * 4 = 16
    "learning_rate": 5e-5,               # Peak learning rate with AdamW
    "weight_decay": 0.01,                # L2 regularization to prevent overfitting
    "num_epochs": 3,                     # Total training passes over the dataset
    "warmup_ratio": 0.1,                 # 10% warmup steps for stable gradient flow
    "fp16": USE_FP16,                    # Automatic mixed precision
    "seed": 42,                          # Reproducibility seed
}

# ==========================================
# 6. EXPLANATION LEVELS
# ==========================================
EXPLANATION_LEVELS = {
    "Beginner": "Explain in simple, beginner-friendly terms with intuition and no complex jargon.",
    "Intermediate": "Explain the operational flow, logic, data structures, and return behavior.",
    "Technical": "Explain with architectural depth, algorithmic complexity, AST constructs, and edge cases.",
}
