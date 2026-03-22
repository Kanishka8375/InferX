"""
torch.compile optimizer using the inductor backend.

Key design decision (Addendum CF4):
  - CAUSAL_LM / SEQ2SEQ: mode="default" (handles dynamic output shapes)
  - ENCODER_ONLY: mode="reduce-overhead" (fixed shapes → CUDA graphs → faster)

torch.compile is a runtime optimization — no disk artifact.
We save the compile config and benchmark with the compiled model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Tuple

from inferx.core.config import get_config
from inferx.core.exceptions import OptimizationError
from inferx.core.logger import get_logger
from inferx.core.types import ModelArchitecture, OptimizationStrategy, OptimizedModel
from inferx.optimizer.base import BaseOptimizer
from inferx.profiler.model_loader import ModelLoader

logger = get_logger("optimizer.torch_compile")


class TorchCompileOptimizer(BaseOptimizer):
    """torch.compile with inductor backend for zero-overhead kernel fusion."""

    @property
    def name(self) -> str:
        return "torch.compile (inductor)"

    @property
    def strategy(self) -> OptimizationStrategy:
        return OptimizationStrategy.TORCH_COMPILE

    def is_compatible(self, arch: ModelArchitecture, vram_gb: int) -> bool:
        """torch.compile works best for GPU; requires PyTorch >= 2.0."""
        try:
            import torch

            if not torch.cuda.is_available():
                logger.debug("torch.compile skipped — no CUDA GPU detected.")
                return False
            major, minor = torch.__version__.split(".")[:2]
            return int(major) >= 2
        except Exception:
            return False

    def optimize(self, model_id: str, output_dir: Path) -> OptimizedModel:
        """
        Load model and apply torch.compile.
        First inference triggers compilation (warmup latency is expected).
        """
        import torch

        try:
            torch.compile  # verify available
        except AttributeError as e:
            raise OptimizationError("torch.compile requires PyTorch >= 2.0") from e

        cfg = get_config()

        # Detect architecture to pick the right compile mode
        from inferx.profiler.architecture_detector import ArchitectureDetector
        from inferx.profiler.model_loader import ModelLoader

        loader = ModelLoader()
        loaded = loader.load(model_id)
        arch = ArchitectureDetector().detect(loaded.config)

        # CF4: dynamic shapes for generative, static for encoder
        if arch == ModelArchitecture.ENCODER_ONLY:
            mode = "reduce-overhead"
        else:
            mode = "default"

        logger.info("Applying torch.compile(mode=%r, backend='inductor')...", mode)

        # Suppress compilation errors for subgraphs that can't be compiled
        torch._dynamo.config.suppress_errors = True

        compiled_model = torch.compile(loaded.model, mode=mode, backend="inductor")

        # Warmup: run inference to trigger compilation
        logger.info("Running compilation warmup (first inference is slow)...")
        dummy_input = loaded.tokenizer("warmup", return_tensors="pt")
        device = cfg.device
        dummy_input = {k: v.to(device) for k, v in dummy_input.items()}
        try:
            with torch.no_grad():
                compiled_model.generate(
                    **dummy_input,
                    max_new_tokens=8,
                    do_sample=False,
                    pad_token_id=loaded.tokenizer.eos_token_id,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception as e:
            logger.warning("Warmup failed (torch.compile may have fallen back to eager): %s", e)

        # Save config artifact
        config_data = {
            "strategy": "torch_compile",
            "model_id": model_id,
            "mode": mode,
            "backend": "inductor",
            "suppress_errors": True,
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        config_path = output_dir / "torch_compile_config.json"
        config_path.write_text(json.dumps(config_data, indent=2))

        # Store compiled model in a module-level cache so load_optimized can access it
        _compiled_cache[model_id] = (compiled_model, loaded.tokenizer)

        return OptimizedModel(
            strategy=OptimizationStrategy.TORCH_COMPILE,
            model_path=config_path,
            model_id=model_id,
            config=config_data,
            notes=f"Runtime optimization only. Compile mode: {mode}. No disk savings.",
        )

    def load_optimized(self, optimized: OptimizedModel) -> Tuple[Any, Any]:
        """Return compiled model from cache (no disk artifact to load)."""
        model_id = optimized.model_id
        if model_id in _compiled_cache:
            return _compiled_cache[model_id]
        # If cache miss (e.g., resumed pipeline), re-run optimize
        logger.warning("torch.compile cache miss — reloading and recompiling model.")
        self.optimize(model_id, optimized.model_path.parent if optimized.model_path else Path("."))
        return _compiled_cache[model_id]


# Module-level cache: model_id → (compiled_model, tokenizer)
_compiled_cache: dict[str, tuple] = {}
