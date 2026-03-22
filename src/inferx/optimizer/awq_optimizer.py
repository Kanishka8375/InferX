"""
AWQ 4-bit quantization optimizer using AutoAWQ.

AWQ (Activation-aware Weight Quantization) preserves salient weights
identified by activation magnitudes — often gives 0.5-1% better accuracy
than GPTQ at the same 4-bit precision.

Same tiered strategy as GPTQ (Addendum CF2):
  Tier 1: GPU direct → Tier 2: CPU fallback → Tier 3: pre-quantized download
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

logger = get_logger("optimizer.awq")


class AWQOptimizer(BaseOptimizer):
    """AWQ 4-bit quantization using AutoAWQ."""

    @property
    def name(self) -> str:
        return "AWQ 4-bit"

    @property
    def strategy(self) -> OptimizationStrategy:
        return OptimizationStrategy.AWQ

    def is_compatible(self, arch: ModelArchitecture, vram_gb: int) -> bool:
        try:
            import awq  # noqa: F401
        except ImportError:
            return False
        return arch in (ModelArchitecture.CAUSAL_LM, ModelArchitecture.SEQ2SEQ)

    def optimize(self, model_id: str, output_dir: Path) -> OptimizedModel:
        cfg = get_config()
        output_dir.mkdir(parents=True, exist_ok=True)

        # Tier selection — same logic as GPTQ
        fp16_gb = self._estimate_fp16_gb(model_id)

        if fp16_gb <= cfg.vram_limit_gb * 0.85:
            logger.info("AWQ Tier 1: quantizing on GPU (%.1fGB fp16 fits)...", fp16_gb)
        elif fp16_gb <= 20:
            logger.info("AWQ Tier 2: model too large for GPU (%.1fGB). Quantizing on CPU...", fp16_gb)
        else:
            logger.info("AWQ Tier 3: model too large (%.1fGB). Downloading pre-quantized...", fp16_gb)
            return self._download_prequantized(model_id, output_dir)

        return self._run_awq(model_id, output_dir)

    def _run_awq(self, model_id: str, output_dir: Path) -> OptimizedModel:
        """Run AWQ quantization."""
        try:
            from awq import AutoAWQForCausalLM  # noqa: PLC0415
            from datasets import load_dataset  # noqa: PLC0415
            from transformers import AutoTokenizer  # noqa: PLC0415
        except ImportError as e:
            raise OptimizationError(f"AWQ dependency missing: {e}") from e

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Calibration data (same as GPTQ for fair comparison)
        logger.info("Loading calibration data for AWQ...")
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        calib_data = []
        for item in dataset:
            text = item.get("text", "")
            if len(text) > 200:
                calib_data.append(text)
            if len(calib_data) >= 128:
                break

        quant_config = {
            "zero_point": True,
            "q_group_size": 128,
            "w_bit": 4,
            "version": "GEMM",
        }

        logger.info("Loading model for AWQ quantization...")
        model = AutoAWQForCausalLM.from_pretrained(
            model_id,
            safetensors=True,
        )

        logger.info("Running AWQ quantization (15-40 min for 7B models)...")
        model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_data)

        save_path = output_dir / "awq_model"
        logger.info("Saving AWQ model → %s", save_path)
        model.save_quantized(str(save_path))
        tokenizer.save_pretrained(str(save_path))

        size_gb = sum(f.stat().st_size for f in save_path.rglob("*") if f.is_file()) / 1024**3

        return OptimizedModel(
            strategy=OptimizationStrategy.AWQ,
            model_path=save_path,
            model_id=model_id,
            config=quant_config,
            size_gb=round(size_gb, 2),
            notes="AWQ 4-bit (GEMM). Activation-aware weight quantization, 128-sample calibration.",
        )

    def _download_prequantized(self, model_id: str, output_dir: Path) -> OptimizedModel:
        """Search HF Hub for pre-quantized AWQ version."""
        import huggingface_hub  # noqa: PLC0415

        model_name = model_id.split("/")[-1]
        candidates = [
            f"{model_id}-AWQ",
            f"TheBloke/{model_name}-AWQ",
            f"casperhansen/{model_name}-awq",
        ]

        for candidate in candidates:
            try:
                huggingface_hub.model_info(candidate)
                logger.info("Found pre-quantized AWQ model: %s", candidate)
                config_data = {"strategy": "awq_prequantized", "prequantized_model_id": candidate}
                config_path = output_dir / "awq_prequantized_config.json"
                config_path.write_text(json.dumps(config_data, indent=2))
                return OptimizedModel(
                    strategy=OptimizationStrategy.AWQ,
                    model_path=config_path,
                    model_id=candidate,
                    config=config_data,
                    notes=f"Pre-quantized AWQ from HF Hub: {candidate}.",
                )
            except Exception:
                continue

        raise OptimizationError(
            f"Cannot quantize '{model_id}' with AWQ locally and no pre-quantized "
            "version found. Skip with --skip-strategies awq."
        )

    def load_optimized(self, optimized: OptimizedModel) -> Tuple[Any, Any]:
        """Load AWQ-quantized model for benchmarking."""
        try:
            from awq import AutoAWQForCausalLM  # noqa: PLC0415
            from transformers import AutoTokenizer  # noqa: PLC0415
        except ImportError as e:
            raise OptimizationError(f"autoawq not installed: {e}") from e

        model_path = str(optimized.model_id or optimized.model_path)
        logger.info("Loading AWQ model from %s", model_path)
        model = AutoAWQForCausalLM.from_quantized(model_path, fuse_layers=True)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.eval()
        return model, tokenizer

    def _estimate_fp16_gb(self, model_id: str) -> float:
        """Estimate fp16 model size in GB from config."""
        try:
            from transformers import AutoConfig  # noqa: PLC0415
            from inferx.profiler.model_loader import ModelLoader  # noqa: PLC0415
            cfg = AutoConfig.from_pretrained(model_id)
            loader = ModelLoader()
            params = loader._estimate_param_count(cfg.to_dict())
            return (params * 2) / 1024**3
        except Exception:
            return 14.0  # safe overestimate
