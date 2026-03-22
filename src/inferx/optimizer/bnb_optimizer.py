"""
BitsAndBytes NF4 quantization optimizer.

Advantages:
  - No calibration data needed (instant)
  - Loads directly in 4-bit — always fits in VRAM for models up to ~48B
  - QLoRA-compatible

Tradeoff:
  - Cannot be "saved" as a standalone artifact (loaded config only)
  - Slightly lower quality than GPTQ/AWQ at same bit-width
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Tuple

from inferx.core.exceptions import OptimizationError
from inferx.core.logger import get_logger
from inferx.core.types import ModelArchitecture, OptimizationStrategy, OptimizedModel
from inferx.optimizer.base import BaseOptimizer

logger = get_logger("optimizer.bnb")


class BitsAndBytesOptimizer(BaseOptimizer):
    """BitsAndBytes NF4 4-bit quantization (QLoRA-style)."""

    @property
    def name(self) -> str:
        return "BnB NF4 (4-bit)"

    @property
    def strategy(self) -> OptimizationStrategy:
        return OptimizationStrategy.BNB_NF4

    def is_compatible(self, arch: ModelArchitecture, vram_gb: int) -> bool:
        """BnB works for all generative architectures. Needs bitsandbytes installed."""
        try:
            import bitsandbytes  # noqa: F401
        except ImportError:
            return False
        return arch in (ModelArchitecture.CAUSAL_LM, ModelArchitecture.SEQ2SEQ)

    def optimize(self, model_id: str, output_dir: Path) -> OptimizedModel:
        """
        Load model in BnB NF4 4-bit mode.

        BnB quantization happens at load time, so there is no separate
        quantization step. We save the loading configuration as a JSON
        artifact instead of model weights.
        """
        try:
            import bitsandbytes  # noqa: F401 - verify available
        except ImportError as e:
            raise OptimizationError("bitsandbytes is not installed. Install with: pip install bitsandbytes") from e

        logger.info("BnB NF4: loading model in 4-bit mode (no calibration needed)...")

        config_data = {
            "strategy": "bnb_nf4",
            "model_id": model_id,
            "quant_type": "nf4",
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": "float16",
            "bnb_4bit_use_double_quant": True,
        }

        config_path = output_dir / "bnb_config.json"
        output_dir.mkdir(parents=True, exist_ok=True)
        import json
        config_path.write_text(json.dumps(config_data, indent=2))

        logger.info("BnB NF4 config saved → %s", config_path)

        return OptimizedModel(
            strategy=OptimizationStrategy.BNB_NF4,
            model_path=config_path,
            model_id=model_id,
            config=config_data,
            notes="No calibration required. Loaded dynamically in 4-bit at inference time.",
        )

    def load_optimized(self, optimized: OptimizedModel) -> Tuple[Any, Any]:
        """Load the model with BnB NF4 quantization for benchmarking."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        model_id = optimized.model_id

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        logger.info("Loading BnB NF4 model: %s", model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=False,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model.eval()
        return model, tokenizer
