"""Prüft die GPU-Umgebung (Google Colab oder HKA DACHS-Cluster) für Week 3+.

Ausführung:
    python src/check_gpu.py                 # prüft Python, PyTorch, CUDA, GPU-VRAM & Tensor-Op
    python src/check_gpu.py --check-model   # lädt zusätzlich Tokenizer + Forward-Pass von DeBERTa-v3-small
"""
from __future__ import annotations

import argparse
import platform
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify GPU setup for Week 3 Transformer fine-tuning.")
    parser.add_argument("--check-model", action="store_true",
                        help="Also test loading microsoft/deberta-v3-small tokenizer + 1 forward pass.")
    parser.add_argument("--model", default="microsoft/deberta-v3-small",
                        help="Hugging Face model name to test (default: microsoft/deberta-v3-small).")
    args = parser.parse_args()

    print(f"Python:   {sys.version.split()[0]} ({platform.platform()})")

    try:
        import torch
    except ImportError:
        print("PyTorch:  NOT INSTALLED  -> pip install -r requirements-gpu.txt")
        return 1

    print(f"PyTorch:  {torch.__version__} (CUDA build: {torch.version.cuda})")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA ok:  {cuda_ok}")

    if cuda_ok:
        n = torch.cuda.device_count()
        for i in range(n):
            props = torch.cuda.get_device_properties(i)
            vram_gb = props.total_memory / (1024 ** 3)
            print(f"GPU [{i}]:  {props.name} ({vram_gb:.1f} GB VRAM, CC {props.major}.{props.minor})")
        x = torch.randn((512, 512), device="cuda")
        y = (x @ x.T).mean().item()
        print(f"GPU test: matmul ok (mean={y:.4f})")
    else:
        print("Hinweis:  Keine CUDA-GPU lokal gefunden (erwartet auf Laptop/CPU-Node; "
              "auf DACHS-Cluster mit GPU-Partition oder Google Colab T4/L4 ausführen).")

    try:
        import transformers
        import accelerate
        print(f"HF stack: transformers {transformers.__version__}, accelerate {accelerate.__version__}")
    except ImportError as exc:
        print(f"HF stack: fehlendes Paket ({exc}) -> pip install -r requirements-gpu.txt")
        return 1

    if args.check_model:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = "cuda" if cuda_ok else "cpu"
        print(f"Lade {args.model} auf {device} ...")
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)
        batch = tok(["This is a short test essay for GPU verification."],
                    return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.no_grad():
            logits = model(**batch).logits
        print(f"Forward:  ok, logits shape={tuple(logits.shape)}, device={logits.device}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
