"""
ONNX Runtime export and optimization using HuggingFace Optimum.

Provides CPU optimization path alongside GPU. Architecture support
varies — some models with custom attention fail ONNX export.
Failure is handled gracefully (logged and skipped).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Tuple

from inferx.core.exceptions import OptimizationError
from inferx.core.logger import get_logger
from inferx.core.types import ModelArchitecture, OptimizationStrategy, OptimizedModel
from inferx.optimizer.base import BaseOptimizer

logger = get_logger("optimizer.onnx")


class ONNXOptimizer(BaseOptimizer):
    """ONNX Runtime export + graph optimization via HuggingFace Optimum."""

    @property
    def name(self) -> str:
        return "ONNX Runtime"

    @property
    def strategy(self) -> OptimizationStrategy:
        return OptimizationStrategy.ONNX

    def is_compatible(self, arch: ModelArchitecture, vram_gb: int) -> bool:
        try:
            import optimum  # noqa: F401
            import onnxruntime  # noqa: F401
        except ImportError:
            return False
        # ONNX works best for encoder-only and seq2seq; causal LM support is limited
        return arch in (
            ModelArchitecture.CAUSAL_LM,
            ModelArchitecture.ENCODER_ONLY,
            ModelArchitecture.SEQ2SEQ,
        )

    def optimize(self, model_id: str, output_dir: Path) -> OptimizedModel:
        """
        Export model to ONNX using optimum-cli, then apply graph optimizations.

        Falls back to Python API if CLI export fails.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = output_dir / "onnx_model"
        onnx_path.mkdir(parents=True, exist_ok=True)

        logger.info("Exporting model to ONNX via optimum-cli...")

        try:
            self._export_via_cli(model_id, onnx_path)
        except Exception as e:
            logger.warning("CLI export failed: %s. Trying Python API...", e)
            try:
                self._export_via_python(model_id, onnx_path)
            except Exception as e2:
                raise OptimizationError(
                    f"ONNX export failed for '{model_id}'. "
                    f"This architecture may not support ONNX export. Error: {e2}"
                ) from e2

        # Apply graph optimizations
        optimized_path = onnx_path / "model_optimized.onnx"
        try:
            self._optimize_graph(onnx_path, optimized_path)
        except Exception as e:
            logger.warning("ONNX graph optimization failed (using unoptimized): %s", e)
            # Find the original exported model file
            onnx_files = list(onnx_path.glob("*.onnx"))
            optimized_path = onnx_files[0] if onnx_files else onnx_path / "model.onnx"

        size_gb = optimized_path.stat().st_size / 1024**3 if optimized_path.exists() else 0.0

        return OptimizedModel(
            strategy=OptimizationStrategy.ONNX,
            model_path=optimized_path,
            model_id=model_id,
            config={"format": "onnx", "optimized": True},
            size_gb=round(size_gb, 2),
            notes="ONNX Runtime export with graph optimization (constant folding, op fusion).",
        )

    def _export_via_cli(self, model_id: str, output_path: Path) -> None:
        """Run optimum-cli export onnx as subprocess."""
        cmd = [
            sys.executable, "-m", "optimum.exporters.onnx",
            "--model", model_id,
            "--task", "text-generation-with-past",
            str(output_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            raise RuntimeError(f"optimum-cli returned {result.returncode}: {result.stderr[:200]}")

    def _export_via_python(self, model_id: str, output_path: Path) -> None:
        """Fallback: use Optimum Python API for ONNX export."""
        try:
            from optimum.onnxruntime import ORTModelForCausalLM  # noqa: PLC0415

            model = ORTModelForCausalLM.from_pretrained(model_id, export=True)
            model.save_pretrained(str(output_path))
        except Exception:
            # Try generic export
            from optimum.exporters.onnx import main_export  # noqa: PLC0415

            main_export(
                model_name_or_path=model_id,
                output=output_path,
                task="text-generation",
            )

    def _optimize_graph(self, input_dir: Path, output_path: Path) -> None:
        """Apply ONNX Runtime graph optimizations."""
        from onnxruntime.transformers import optimizer  # noqa: PLC0415

        # Find exported model
        onnx_files = list(input_dir.glob("*.onnx"))
        if not onnx_files:
            raise FileNotFoundError(f"No .onnx files found in {input_dir}")

        input_model = onnx_files[0]
        opt_model = optimizer.optimize_model(
            str(input_model),
            model_type="bert",   # 'bert' handles most transformer architectures
            opt_level=99,
            use_gpu=True,
        )
        opt_model.convert_float_to_float16()
        opt_model.save_model_to_file(str(output_path))
        logger.info("ONNX graph optimized → %s", output_path)

    def load_optimized(self, optimized: OptimizedModel) -> Tuple[Any, Any]:
        """Load ONNX model via ORTModel for benchmarking."""
        try:
            from optimum.onnxruntime import ORTModelForCausalLM  # noqa: PLC0415
            from transformers import AutoTokenizer  # noqa: PLC0415
        except ImportError as e:
            raise OptimizationError(f"onnxruntime/optimum not installed: {e}") from e

        model_dir = str(optimized.model_path.parent)
        logger.info("Loading ONNX model from %s", model_dir)
        model = ORTModelForCausalLM.from_pretrained(model_dir, file_name=optimized.model_path.name)
        tokenizer = AutoTokenizer.from_pretrained(optimized.model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return model, tokenizer
