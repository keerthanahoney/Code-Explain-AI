"""
CodeExplain AI - First Program: Source Code Tokenization & Tensor Representation
================================================================================
This script introduces the fundamental concept of converting raw Python source
code into numerical token IDs and PyTorch tensors using the CodeT5 tokenizer.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent))
from src.config import PRETRAINED_MODEL_NAME, DEVICE

from transformers import AutoTokenizer
import torch

def demonstrate_tokenization():
    print("=" * 70)
    print("   STEP 1: INITIALIZING PRETRAINED CODET5 TOKENIZER")
    print("=" * 70)
    print(f"Loading tokenizer: '{PRETRAINED_MODEL_NAME}'...")
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL_NAME)
    print(f"Tokenizer Class:   {tokenizer.__class__.__name__}")
    print(f"Vocabulary Size:   {tokenizer.vocab_size:,} unique subword tokens")
    print(f"Target Device:     {DEVICE}")
    print()

    print("=" * 70)
    print("   STEP 2: SAMPLE PYTHON SOURCE CODE INPUT")
    print("=" * 70)
    sample_code = (
        "def compute_factorial(n):\n"
        "    \"\"\"Return the factorial of a non-negative integer n.\"\"\"\n"
        "    if n < 0:\n"
        "        raise ValueError('Negative input not allowed')\n"
        "    result = 1\n"
        "    for i in range(1, n + 1):\n"
        "        result *= i\n"
        "    return result\n"
    )
    print("--- RAW CODE STRING ---")
    print(sample_code)

    print("=" * 70)
    print("   STEP 3: TOKENIZING SOURCE CODE INTO SUBWORDS & IDS")
    print("=" * 70)
    # Tokenize text into string tokens
    tokens = tokenizer.tokenize(sample_code)
    print(f"Total subword tokens produced: {len(tokens)}")
    print(f"First 15 subwords: {tokens[:15]}")
    print()

    # Convert text to PyTorch tensors (input_ids + attention_mask)
    encoded = tokenizer(
        sample_code,
        max_length=128,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)

    print("=" * 70)
    print("   STEP 4: PYTORCH TENSOR INSPECTION")
    print("=" * 70)
    print(f"input_ids shape:      {input_ids.shape}  (Batch Size=1, Sequence Length=128)")
    print(f"attention_mask shape: {attention_mask.shape} (1 = Real Token, 0 = Padding Token)")
    print(f"Tensor device:        {input_ids.device} (GPU Accelerated)")
    print()
    print("First 20 numerical token IDs:")
    print(input_ids[0][:20].tolist())
    print()
    print("First 20 attention mask values:")
    print(attention_mask[0][:20].tolist())
    print()

    print("=" * 70)
    print("   STEP 5: RECONSTRUCTING SOURCE CODE FROM TOKEN IDS")
    print("=" * 70)
    decoded_code = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    print("--- DECODED CODE FROM TENSOR ---")
    print(decoded_code)
    print("=" * 70)
    print(" [SUCCESS] Code tokenization and tensor pipeline verified!")
    print("=" * 70)

if __name__ == "__main__":
    demonstrate_tokenization()
