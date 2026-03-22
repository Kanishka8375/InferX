#!/usr/bin/env python3
"""
Dependency verification script — run this on Day 0 before starting development.
If ANY required import fails, STOP and fix it before writing project code.
"""

import sys

RESET = "\033[0m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"


def check(label: str, fn, required: bool = True):
    try:
        result = fn()
        msg = result if isinstance(result, str) else "OK"
        print(f"  {GREEN}✅{RESET} {label}: {msg}")
        return True
    except Exception as e:
        color = RED if required else YELLOW
        icon = "❌" if required else "⚠️ "
        print(f"  {color}{icon}{RESET} {label}: {e}")
        return not required  # required failures return False


def main():
    print(f"\n{BOLD}InferX Dependency Verification{RESET}")
    print("=" * 50)

    all_ok = True

    # ── Python version ──────────────────────────────────
    print(f"\n{BOLD}Core:{RESET}")
    ok = check(
        "Python version",
        lambda: f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} "
        + ("✓" if sys.version_info >= (3, 10) else "FAIL (need >=3.10)"),
    )
    if not ok:
        all_ok = False

    # ── PyTorch ─────────────────────────────────────────
    def check_torch():
        import torch

        cuda = torch.cuda.is_available()
        info = f"PyTorch {torch.__version__}, CUDA {'available' if cuda else 'NOT available'}"
        if cuda:
            info += f" ({torch.version.cuda})"
        return info

    if not check("PyTorch + CUDA", check_torch):
        all_ok = False

    # ── GPU Info ─────────────────────────────────────────
    def check_gpu():
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device found")
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        cap = torch.cuda.get_device_capability(0)
        return f"{name}, {vram:.1f}GB VRAM, compute cap {cap[0]}.{cap[1]}"

    check("GPU info", check_gpu, required=False)

    # ── HuggingFace stack ────────────────────────────────
    def check_transformers():
        import transformers

        return f"transformers {transformers.__version__}"

    def check_accelerate():
        import accelerate

        return f"accelerate {accelerate.__version__}"

    def check_datasets():
        import datasets

        return f"datasets {datasets.__version__}"

    if not check("transformers", check_transformers):
        all_ok = False
    if not check("accelerate", check_accelerate):
        all_ok = False
    if not check("datasets", check_datasets):
        all_ok = False

    # ── Serving stack ────────────────────────────────────
    print(f"\n{BOLD}Serving:{RESET}")

    def check_fastapi():
        import fastapi

        return f"FastAPI {fastapi.__version__}"

    def check_uvicorn():
        import uvicorn

        return f"uvicorn {uvicorn.__version__}"

    def check_prometheus():
        import prometheus_client

        return f"prometheus-client {prometheus_client.__version__}"

    if not check("FastAPI", check_fastapi):
        all_ok = False
    if not check("uvicorn", check_uvicorn):
        all_ok = False
    if not check("prometheus-client", check_prometheus):
        all_ok = False

    # ── Optional quantization libs ───────────────────────
    print(f"\n{BOLD}Optimization (optional — some may be missing):{RESET}")

    def check_gptq():
        import auto_gptq

        return f"auto-gptq {auto_gptq.__version__}"

    def check_awq():
        import awq

        return "autoawq available"

    def check_bnb():
        import bitsandbytes

        return f"bitsandbytes {bitsandbytes.__version__}"

    def check_onnx():
        import onnxruntime

        return f"onnxruntime {onnxruntime.__version__}"

    def check_optimum():
        import optimum

        return f"optimum {optimum.__version__}"

    def check_lmeval():
        import lm_eval

        return f"lm-eval {lm_eval.__version__}"

    check("auto-gptq (GPTQ quantization)", check_gptq, required=False)
    check("autoawq (AWQ quantization)", check_awq, required=False)
    check("bitsandbytes (BnB NF4)", check_bnb, required=False)
    check("onnxruntime (ONNX export)", check_onnx, required=False)
    check("optimum (HF Optimum)", check_optimum, required=False)
    check("lm-eval (accuracy benchmarks)", check_lmeval, required=False)

    # ── System tools ─────────────────────────────────────
    print(f"\n{BOLD}System tools (optional):{RESET}")

    def check_docker():
        import subprocess

        r = subprocess.run(["docker", "--version"], capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            raise RuntimeError("docker not found")
        return r.stdout.strip()

    def check_kubectl():
        import subprocess

        r = subprocess.run(["kubectl", "version", "--client"], capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            raise RuntimeError("kubectl not found")
        return "kubectl available"

    def check_nvidia_docker():
        import subprocess

        r = subprocess.run(
            ["docker", "run", "--rm", "--gpus", "all", "nvidia/cuda:12.4.1-base-ubuntu22.04", "nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if r.returncode != 0:
            raise RuntimeError(f"NVIDIA Docker runtime issue: {r.stderr.strip()[:80]}")
        return "NVIDIA container toolkit working"

    check("Docker", check_docker, required=False)
    check("kubectl", check_kubectl, required=False)
    check("NVIDIA Docker runtime", check_nvidia_docker, required=False)

    # ── Disk space ───────────────────────────────────────
    print(f"\n{BOLD}Resources:{RESET}")

    def check_disk():
        import shutil

        free_gb = shutil.disk_usage("/").free / 1024**3
        if free_gb < 30:
            raise RuntimeError(f"Only {free_gb:.1f}GB free — need 30GB+")
        status = "⚠️  <50GB (recommended)" if free_gb < 50 else "sufficient"
        return f"{free_gb:.1f}GB free ({status})"

    check("Disk space", check_disk, required=False)

    def check_hf_hub():
        import urllib.request

        urllib.request.urlopen("https://huggingface.co", timeout=5)
        return "HuggingFace Hub reachable"

    check("HuggingFace Hub connectivity", check_hf_hub, required=False)

    # ── Summary ──────────────────────────────────────────
    print("\n" + "=" * 50)
    if all_ok:
        print(f"{GREEN}{BOLD}✅ All required dependencies verified. Ready to develop!{RESET}")
    else:
        print(f"{RED}{BOLD}❌ Some required dependencies are missing. Fix before proceeding.{RESET}")
        sys.exit(1)
    print()


if __name__ == "__main__":
    main()
