#!/usr/bin/env python3
"""
Pre-download all demo models and benchmark datasets.
Run this overnight before starting development (Day 0).

Usage:
  python scripts/download_models.py
  python scripts/download_models.py --models phi-2 tinyllama  # specific models only
"""

import argparse
import sys


MODELS = {
    "phi-2": "microsoft/phi-2",
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "flan-t5": "google/flan-t5-base",
    "bert": "bert-base-uncased",
}


def download_model(model_id: str) -> None:
    print(f"Downloading {model_id}...")
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(model_id)
        print(f"  ✅ {model_id} downloaded.")
    except Exception as e:
        print(f"  ❌ Failed to download {model_id}: {e}")


def download_datasets() -> None:
    print("Downloading benchmark datasets...")
    try:
        from datasets import load_dataset

        # Calibration data for GPTQ/AWQ
        print("  Downloading wikitext-2...")
        load_dataset("wikitext", "wikitext-2-raw-v1", split="train")

        # Accuracy benchmark
        print("  Downloading hellaswag...")
        load_dataset("Rowan/hellaswag", split="validation")

        print("  ✅ Datasets downloaded.")
    except Exception as e:
        print(f"  ❌ Dataset download failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Pre-download InferX demo models")
    parser.add_argument("--models", nargs="*", choices=list(MODELS.keys()) + ["all"],
                        default=["all"], help="Which models to download")
    args = parser.parse_args()

    to_download = MODELS.keys() if "all" in args.models else args.models

    print("InferX Model Pre-Downloader")
    print("=" * 40)

    for name in to_download:
        model_id = MODELS[name]
        download_model(model_id)

    download_datasets()

    print("\n✅ Pre-download complete. You're ready to develop!")


if __name__ == "__main__":
    main()
