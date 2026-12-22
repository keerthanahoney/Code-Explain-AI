# CodeExplain AI
> **Deep Learning-Based Intelligent Source Code Understanding and Explanation System**

---

## 📌 Project Overview
**CodeExplain AI** is an academic Deep Learning system developed for B.Tech Computer Science (AI & ML). The objective is to develop an intelligent model pipeline that accepts source code (starting with Python), analyzes its syntax tree and algorithmic structure, and generates coherent natural-language explanations tailored across multiple comprehension levels (**Beginner**, **Intermediate**, and **Technical**).

Rather than performing simple line-by-line translation, CodeExplain AI utilizes a bidirectional encoder and autoregressive decoder architecture (**CodeT5**) pretrained specifically on code syntax, tokens, and identifier-aware representations.

---

## 🏗️ System Architecture

```
                       [ User Source Code Input ]
                                    │
                                    ▼
                 [ Static Code Analysis (Python AST Engine) ]
                   - Syntax Validation & Error Detection
                   - Function, Class, Loop, Variable Extraction
                                    │
                                    ▼
                   [ NLP Preprocessing & Tokenization ]
                   - Level Directives (Beginner/Intermediate/Technical)
                   - CodeT5 Byte-Pair Encoding (Subword IDs + Attention Mask)
                                    │
                                    ▼
                [ Deep Learning Seq2Seq Engine (CodeT5) ]
                   - Bidirectional Transformer Encoder (Context Vectors)
                   - Autoregressive Transformer Decoder (Cross-Attention)
                   - Beam Search Generation with Repetition Penalties
                                    │
                                    ▼
                    [ Explanation Presentation Layer ]
                   - Streamlit Modern Dashboard
                   - Syntax-Highlighted Original Code & AST Summary
                   - Multi-Level Generated Explanation
```

---

## 💻 Hardware & Environment

- **OS:** Windows 11 (64-bit)
- **Python:** 3.13.5
- **RAM:** 16 GB DDR4/DDR5
- **GPU:** NVIDIA GeForce RTX 2050 (4.0 GB VRAM)
- **Compute Architecture:** Ampere (Capability 8.6)
- **PyTorch:** 2.11.0 with CUDA 12.8 Acceleration (`cu128`)
- **Key Libraries:** `transformers`, `tokenizers`, `sentencepiece`, `datasets`, `evaluate`, `rouge_score`, `nltk`, `streamlit`, `scikit-learn`

---

## 📂 Project Structure

```
CodeExplain-AI/
│
├── app/                  # Streamlit Web Application
│   └── __init__.py
│
├── data/                 # Datasets
│   ├── raw/              # Raw downloaded datasets (e.g., CodeSearchNet)
│   └── processed/        # Tokenized & cleaned train/val/test splits
│
├── models/               # Model weights & training artifacts
│   ├── checkpoints/      # Intermediate training epoch checkpoints
│   └── best_codet5_model/# Evaluated optimal model weights
│
├── notebooks/            # Jupyter notebooks for exploratory data analysis
│
├── outputs/              # Evaluation outputs, metrics & logs
│   ├── eval_results/     # BLEU & ROUGE score logs
│   └── logs/             # Training curves and tensorboard logs
│
├── src/                  # Production Python Modules
│   ├── __init__.py
│   ├── config.py         # Global configuration & hyperparameters
│   ├── preprocessing/    # AST parser & code tokenizer
│   │   └── __init__.py
│   ├── training/         # PyTorch DataLoader & FP16 training loops
│   │   └── __init__.py
│   ├── prediction/       # CodeT5 inference & beam search pipeline
│   │   └── __init__.py
│   └── evaluation/       # BLEU-4, ROUGE-1/2/L calculation
│       └── __init__.py
│
├── venv/                 # Python 3.13.5 Virtual Environment
├── check_libraries.py    # Environment & GPU verification script
├── test_gpu.py           # Quick CUDA tensor computation test
├── first_program.py      # Code tokenization & tensor demonstration
├── requirements.txt      # Pinned dependency manifest
└── README.md             # Project documentation
```

---

## 🚀 Quick Start Guide

### 1. Activate the Virtual Environment
```powershell
.\venv\Scripts\Activate.ps1
```

### 2. Verify GPU & Library Health
```powershell
python check_libraries.py
```

### 3. Run the First Code Tokenization Demonstration
```powershell
python first_program.py
```

---

## 🗺️ Roadmap & Phase Tracker

- [x] **Phase 1: Environment Setup & Diagnostics** (PyTorch 2.11+cu128, CUDA 12.8, RTX 2050 validated)
- [ ] **Phase 2: Python Foundations & AST Code Analysis** (Building AST parser & structural extractor)
- [ ] **Phase 3: Deep Learning & NLP Theory** (Seq2Seq, Attention, Tokenization, Transformer math)
- [ ] **Phase 4: Dataset Pipeline** (CodeSearchNet Python subset, cleaning, token length filtering)
- [ ] **Phase 5: Pretrained Inference Pipeline** (CodeT5-small inference & beam search generation)
- [ ] **Phase 6: Model Fine-Tuning** (Custom PyTorch Dataset, FP16 Mixed Precision, AdamW optimizer)
- [ ] **Phase 7: Model Evaluation** (BLEU-4, ROUGE-1/2/L metrics computation & error analysis)
- [ ] **Phase 8: Application Development** (Modern Streamlit frontend, interactive code editor)
- [ ] **Phase 9: Integration & Stress Testing** (End-to-end evaluation with arbitrary code samples)
- [ ] **Phase 10: Academic Viva & Defense Preparation** (Report, presentation diagrams, Q&A mastery)
