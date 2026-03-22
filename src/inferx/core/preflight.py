"""
Pre-flight checker — validates all system requirements before pipeline starts.
Run this FIRST, before any model loading or optimization.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from typing import Callable

from rich.table import Table

from inferx.core.exceptions import PreflightError
from inferx.core.logger import console, get_logger
from inferx.core.types import Check, CheckStatus, PreflightReport

logger = get_logger("preflight")


def _check(name: str, fn: Callable[[], str], required: bool = True) -> Check:
    """Run a single check function and return a Check result."""
    try:
        msg = fn()
        return Check(name=name, status=CheckStatus.PASS, message=msg)
    except Exception as e:
        status = CheckStatus.FAIL if required else CheckStatus.WARN
        return Check(name=name, status=status, message=str(e)[:120])


class PreflightChecker:
    """Validates all system requirements before the pipeline starts."""

    def run(self, stages: list[str] | None = None) -> PreflightReport:
        """
        Run all relevant checks for the requested pipeline stages.

        Args:
            stages: List of stage names to check deps for.
                    None means check everything.
        """
        if stages is None:
            stages = ["profile", "optimize", "containerize", "deploy", "monitor"]

        checks: list[Check] = []

        # Always required
        checks.append(_check("Python version", self._python_version))
        checks.append(_check("PyTorch", self._pytorch))
        checks.append(_check("GPU / CUDA", self._cuda, required=False))
        checks.append(_check("VRAM available", self._vram, required=False))
        checks.append(_check("Disk space", self._disk_space, required=False))
        checks.append(_check("HuggingFace Hub", self._hf_hub, required=False))

        # Optimization deps
        if "optimize" in stages:
            checks.append(_check("bitsandbytes (BnB NF4)", self._bnb, required=False))
            checks.append(_check("auto-gptq (GPTQ)", self._gptq, required=False))
            checks.append(_check("autoawq (AWQ)", self._awq, required=False))
            checks.append(_check("onnxruntime (ONNX)", self._onnx, required=False))
            checks.append(_check("lm-eval (accuracy)", self._lmeval, required=False))

        # Container deps
        if "containerize" in stages:
            checks.append(_check("Docker", self._docker, required=False))

        # Deploy deps
        if "deploy" in stages:
            checks.append(_check("Docker Compose", self._docker_compose, required=False))
            checks.append(_check("NVIDIA container runtime", self._nvidia_docker, required=False))

        # K8s (optional)
        checks.append(_check("kubectl", self._kubectl, required=False))

        report = PreflightReport(checks=checks)
        self._print_report(report)

        if report.has_blockers:
            raise PreflightError(
                "Pre-flight check failed. Fix the issues above before running InferX."
            )
        if report.has_warnings:
            console.print(
                "[yellow]⚠️  Some optional features are unavailable. "
                "Pipeline will skip incompatible strategies.[/yellow]\n"
            )

        return report

    # ── Individual check functions ────────────────────────────────────────────

    def _python_version(self) -> str:
        v = sys.version_info
        if v < (3, 10):
            raise RuntimeError(f"Python {v.major}.{v.minor} — need >=3.10")
        return f"Python {v.major}.{v.minor}.{v.micro}"

    def _pytorch(self) -> str:
        import torch  # noqa: PLC0415

        return f"torch {torch.__version__}"

    def _cuda(self) -> str:
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available — GPU optimizations will be disabled")
        return f"CUDA {torch.version.cuda}, {torch.cuda.device_count()} device(s)"

    def _vram(self) -> str:
        import torch  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise RuntimeError("No GPU")
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return f"{name} — {vram:.1f}GB VRAM"

    def _disk_space(self) -> str:
        free_gb = shutil.disk_usage("/").free / 1024**3
        if free_gb < 20:
            raise RuntimeError(f"Only {free_gb:.1f}GB free — need 20GB+ minimum")
        if free_gb < 50:
            return f"{free_gb:.1f}GB free (50GB+ recommended)"
        return f"{free_gb:.1f}GB free"

    def _hf_hub(self) -> str:
        import urllib.request  # noqa: PLC0415

        urllib.request.urlopen("https://huggingface.co", timeout=5)
        return "reachable"

    def _bnb(self) -> str:
        import bitsandbytes as bnb  # noqa: PLC0415

        return f"bitsandbytes {bnb.__version__}"

    def _gptq(self) -> str:
        import auto_gptq  # noqa: PLC0415

        return f"auto-gptq {auto_gptq.__version__}"

    def _awq(self) -> str:
        import awq  # noqa: PLC0415 F401

        return "autoawq available"

    def _onnx(self) -> str:
        import onnxruntime  # noqa: PLC0415

        return f"onnxruntime {onnxruntime.__version__}"

    def _lmeval(self) -> str:
        import lm_eval  # noqa: PLC0415

        return f"lm-eval {lm_eval.__version__}"

    def _docker(self) -> str:
        r = subprocess.run(["docker", "--version"], capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            raise RuntimeError("docker not found — containerization disabled")
        return r.stdout.strip().replace("Docker version ", "")

    def _docker_compose(self) -> str:
        r = subprocess.run(
            ["docker", "compose", "version"], capture_output=True, text=True, timeout=10
        )
        if r.returncode != 0:
            raise RuntimeError("docker compose not found")
        return r.stdout.strip()

    def _nvidia_docker(self) -> str:
        r = subprocess.run(
            ["docker", "run", "--rm", "--gpus", "all",
             "nvidia/cuda:12.4.1-base-ubuntu22.04", "nvidia-smi", "-L"],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode != 0:
            raise RuntimeError(f"NVIDIA container runtime not working: {r.stderr.strip()[:60]}")
        return "NVIDIA container toolkit working"

    def _kubectl(self) -> str:
        r = subprocess.run(
            ["kubectl", "version", "--client"], capture_output=True, text=True, timeout=10
        )
        if r.returncode != 0:
            raise RuntimeError("kubectl not found")
        return "kubectl available"

    # ── Report display ────────────────────────────────────────────────────────

    def _print_report(self, report: PreflightReport) -> None:
        table = Table(title="InferX Pre-Flight Check", title_style="bold blue")
        table.add_column("Check", style="cyan", min_width=35)
        table.add_column("Status", min_width=8)
        table.add_column("Details", style="dim")

        for check in report.checks:
            if check.status == CheckStatus.PASS:
                status_str = "[green]✅ PASS[/green]"
            elif check.status == CheckStatus.WARN:
                status_str = "[yellow]⚠️  WARN[/yellow]"
            else:
                status_str = "[red]❌ FAIL[/red]"
            table.add_row(check.name, status_str, check.message)

        console.print(table)
        console.print()
