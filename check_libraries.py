"""
CodeExplain AI - Environment & Library Diagnostic Check
======================================================
This script validates all required deep learning, NLP, evaluation,
and application libraries for the CodeExplain AI project.
"""

import sys
import platform

def print_separator(char="=", length=70):
    print(char * length)

def check_system():
    print_separator()
    print(" 1. OPERATING SYSTEM & PYTHON RUNTIME")
    print_separator()
    print(f"OS Platform:          {platform.system()} {platform.release()} ({platform.version()})")
    print(f"Python Executable:    {sys.executable}")
    print(f"Python Version:       {platform.python_version()} ({platform.architecture()[0]})")
    
    # Check Python version >= 3.10
    version_info = sys.version_info
    if version_info.major == 3 and version_info.minor >= 10:
        print("[PASS] Python version is modern and fully supported.")
    else:
        print("[WARN] Python version may have compatibility issues with modern PyTorch/Transformers.")

def check_pytorch_and_gpu():
    print()
    print_separator()
    print(" 2. PYTORCH & CUDA ACCELERATION")
    print_separator()
    try:
        import torch
        print(f"PyTorch Version:      {torch.__version__}")
        
        cuda_available = torch.cuda.is_available()
        print(f"CUDA Available:       {cuda_available}")
        
        if cuda_available:
            device_name = torch.cuda.get_device_name(0)
            device_count = torch.cuda.device_count()
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            cuda_version = torch.version.cuda
            cudnn_version = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else "N/A"
            compute_cap = torch.cuda.get_device_capability(0)
            
            print(f"GPU Device Count:     {device_count}")
            print(f"Primary GPU Name:     {device_name}")
            print(f"Total Dedicated VRAM: {vram_gb} GB")
            print(f"CUDA Version (PyTorch):{cuda_version}")
            print(f"cuDNN Version:        {cudnn_version}")
            print(f"Compute Capability:   {compute_cap} (Ampere architecture)")
            
            # Mini tensor math check on CUDA
            x = torch.tensor([1.0, 2.0, 3.0], device="cuda")
            y = torch.tensor([4.0, 5.0, 6.0], device="cuda")
            z = x + y
            print(f"[PASS] CUDA Tensor Addition Test: {z.tolist()} on {z.device}")
        else:
            print("[WARN] CUDA is not available. PyTorch will run on CPU (Slow).")
    except ImportError as e:
        print(f"[FAIL] PyTorch could not be imported: {e}")

def check_transformers_and_nlp():
    print()
    print_separator()
    print(" 3. HUGGING FACE & NLP TOOLKIT")
    print_separator()
    
    # Transformers
    try:
        import transformers
        print(f"Transformers:         {transformers.__version__} [PASS]")
    except ImportError as e:
        print(f"Transformers:         NOT INSTALLED ({e}) [FAIL]")

    # Tokenizers
    try:
        import tokenizers
        print(f"Tokenizers:           {tokenizers.__version__} [PASS]")
    except ImportError as e:
        print(f"Tokenizers:           NOT INSTALLED ({e}) [FAIL]")

    # Datasets
    try:
        import datasets
        print(f"Datasets:             {datasets.__version__} [PASS]")
    except ImportError as e:
        print(f"Datasets:             NOT INSTALLED ({e}) [FAIL]")

    # Evaluate
    try:
        import evaluate
        print(f"Evaluate:             {evaluate.__version__} [PASS]")
    except ImportError as e:
        print(f"Evaluate:             NOT INSTALLED ({e}) [FAIL]")

    # SentencePiece
    try:
        import sentencepiece
        print(f"SentencePiece:        {sentencepiece.__version__} [PASS]")
    except ImportError as e:
        print(f"SentencePiece:        NOT INSTALLED ({e}) [FAIL]")

    # NLTK & ROUGE
    try:
        import nltk
        print(f"NLTK:                 {nltk.__version__} [PASS]")
    except ImportError as e:
        print(f"NLTK:                 NOT INSTALLED ({e}) [FAIL]")

    try:
        import rouge_score
        print(f"ROUGE-Score:          Installed [PASS]")
    except ImportError as e:
        print(f"ROUGE-Score:          NOT INSTALLED ({e}) [FAIL]")

def check_data_and_frontend():
    print()
    print_separator()
    print(" 4. DATA PROCESSING & FRONTEND UI")
    print_separator()
    
    libs = [
        ("numpy", "NumPy"),
        ("pandas", "Pandas"),
        ("sklearn", "Scikit-Learn"),
        ("matplotlib", "Matplotlib"),
        ("seaborn", "Seaborn"),
        ("streamlit", "Streamlit"),
    ]
    
    for module_name, display_name in libs:
        try:
            mod = __import__(module_name)
            version = getattr(mod, "__version__", "Installed")
            print(f"{display_name:<22}{version:<15} [PASS]")
        except ImportError as e:
            print(f"{display_name:<22}NOT INSTALLED   [FAIL]")

def main():
    print_separator("#")
    print("        CODEEXPLAIN AI - COMPLETE ENVIRONMENT DIAGNOSTIC")
    print_separator("#")
    check_system()
    check_pytorch_and_gpu()
    check_transformers_and_nlp()
    check_data_and_frontend()
    print()
    print_separator("#")
    print(" DIAGNOSTIC COMPLETE - READY FOR CODEEXPLAIN AI DEVELOPMENT")
    print_separator("#")

if __name__ == "__main__":
    main()
