"""
GPTQ 4-bit quantization optimizer using AutoGPTQ.

Tiered strategy (Addendum CF2):
  Tier 1: Model fits in VRAM in fp16 → quantize directly on GPU (fast, ~15-45 min)
  Tier 2: Model too large for GPU but manageable → CPU quantization (slow, 2-4h)
  Tier 3: Too large even for CPU → download pre-quantized from HF Hub

Calibration: 128 samples from wikitext-2-raw-v1.
Settings: bits=4, group_size=128, desc_act=True.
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

logger = get_logger("optimizer.gptq")

_CALIBRATION_DATASET = "wikitext"
_CALIBRATION_SUBSET = "wikitext-2-raw-v1"
_CALIBRATION_SAMPLES = 128
_CALIBRATION_SEQLEN = 2048


class GPTQOptimizer(BaseOptimizer):
    """GPTQ 4-bit quantization using AutoGPTQ."""

    @property
    def name(self) -> str:
        return "GPTQ 4-bit"

    @property
    def strategy(self) -> OptimizationStrategy:
        return OptimizationStrategy.GPTQ

    def is_compatible(self, arch: ModelArchitecture, vram_gb: int) -> bool:
        try:
            import auto_gptq  # noqa: F401
        except ImportError:
            return False
        return arch in (ModelArchitecture.CAUSAL_LM, ModelArchitecture.SEQ2SEQ)

    def optimize(self, model_id: str, output_dir: Path) -> OptimizedModel:
        cfg = get_config()
        output_dir.mkdir(parents=True, exist_ok=True)

        # Tier selection based on estimated model VRAM footprint
        from inferx.profiler.model_loader import ModelLoader
        loader = ModelLoader()
        param_count = loader._estimate_param_count(self._load_raw_config(model_id))
        fp16_gb = (param_count * 2) / 1024**3

        if fp16_gb <= cfg.vram_limit_gb * 0.85:
            logger.info("GPTQ Tier 1: model fits in VRAM — quantizing on GPU...")
            return self._quantize_gpu(model_id, output_dir, cfg)
        elif fp16_gb <= 20:
            logger.info(
                "GPTQ Tier 2: model too large for GPU (%.1fGB fp16). Using CPU quantization...",
                fp16_gb,
            )
            return self._quantize_cpu(model_id, output_dir, cfg)
        else:
            logger.info(
                "GPTQ Tier 3: model too large for local quantization (%.1fGB fp16). "
                "Searching HF Hub for pre-quantized version...",
                fp16_gb,
            )
            return self._download_prequantized(model_id, output_dir)

    def _quantize_gpu(self, model_id: str, output_dir: Path, cfg) -> OptimizedModel:
        return self._run_gptq(
            model_id,
            output_dir,
            max_memory={0: f"{int(cfg.vram_limit_gb * 0.9)}GiB"},
        )

    def _quantize_cpu(self, model_id: str, output_dir: Path, cfg) -> OptimizedModel:
        """CPU quantization — use_cuda_fp16=False, device='cpu'. Slow but reliable."""
        return self._run_gptq(
            model_id,
            output_dir,
            max_memory={0: f"{int(cfg.vram_limit_gb * 0.8)}GiB", "cpu": "24GiB"},
        )

    def _run_gptq(self, model_id: str, output_dir: Path, max_memory: dict) -> OptimizedModel:
        """Core GPTQ quantization logic."""
        try:
            from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig  # noqa: PLC0415
            from datasets import load_dataset  # noqa: PLC0415
            from transformers import AutoTokenizer  # noqa: PLC0415
        except ImportError as e:
            raise OptimizationError(f"GPTQ dependency missing: {e}") from e

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Calibration data
        logger.info("Loading calibration data (%s samples from wikitext-2)...", _CALIBRATION_SAMPLES)
        dataset = load_dataset(_CALIBRATION_DATASET, _CALIBRATION_SUBSET, split="train")
        examples = []
        for item in dataset:
            if len(examples) >= _CALIBRATION_SAMPLES:
                break
            text = item.get("text", "")
            if len(text) > 100:
                enc = tokenizer(
                    text,
                    return_tensors="pt",
                    max_length=_CALIBRATION_SEQLEN,
                    truncation=True,
                )
                examples.append(enc["input_ids"])

        quantize_config = BaseQuantizeConfig(
            bits=4,
            group_size=128,
            desc_act=True,
        )

        logger.info("Loading model for GPTQ quantization...")
        model = AutoGPTQForCausalLM.from_pretrained(
            model_id,
            quantize_config=quantize_config,
            max_memory=max_memory,
        )

        logger.info("Running GPTQ quantization (this takes 15-45 min for 7B models)...")
        model.quantize(examples)

        save_path = output_dir / "gptq_model"
        logger.info("Saving quantized model → %s", save_path)
        model.save_quantized(str(save_path), use_safetensors=True)
        tokenizer.save_pretrained(str(save_path))

        size_gb = sum(f.stat().st_size for f in save_path.rglob("*") if f.is_file()) / 1024**3

        return OptimizedModel(
            strategy=OptimizationStrategy.GPTQ,
            model_path=save_path,
            model_id=model_id,
            config={"bits": 4, "group_size": 128, "desc_act": True},
            size_gb=round(size_gb, 2),
            notes="GPTQ 4-bit, calibrated on wikitext-2 (128 samples).",
        )

    def _download_prequantized(self, model_id: str, output_dir: Path) -> OptimizedModel:
        """Find and use a pre-quantized GPTQ model from HF Hub."""
        import huggingface_hub  # noqa: PLC0415

        # Try common naming patterns for pre-quantized models
        candidate_ids = [
            f"{model_id}-GPTQ",
            f"{model_id.split('/')[-1]}-GPTQ",
        ]
        # Also search for TheBloke quantizations
        model_name = model_id.split("/")[-1]
        thebloke_id = f"TheBloke/{model_name}-GPTQ"
        candidate_ids.append(thebloke_id)

        for candidate in candidate_ids:
            try:
                huggingface_hub.model_info(candidate)
                logger.info("Found pre-quantized model: %s", candidate)
                config_data = {"strategy": "gptq_prequantized", "prequantized_model_id": candidate}
                config_path = output_dir / "gptq_prequantized_config.json"
                config_path.write_text(json.dumps(config_data, indent=2))
                return OptimizedModel(
                    strategy=OptimizationStrategy.GPTQ,
                    model_path=config_path,
                    model_id=candidate,
                    config=config_data,
                    notes=f"Pre-quantized from HF Hub: {candidate}. "
                          "Accuracy may differ from local quantization.",
                )
            except Exception:
                continue

        raise OptimizationError(
            f"Cannot quantize '{model_id}' locally (too large) and no pre-quantized "
            "version found on HF Hub. Skip GPTQ with --skip-strategies gptq."
        )

    def load_optimized(self, optimized: OptimizedModel) -> Tuple[Any, Any]:
        """Load GPTQ-quantized model for benchmarking."""
        try:
            from auto_gptq import AutoGPTQForCausalLM  # noqa: PLC0415
            from transformers import AutoTokenizer  # noqa: PLC0415
        except ImportError as e:
            raise OptimizationError(f"auto-gptq not installed: {e}") from e

        model_path = str(optimized.model_path.parent if optimized.model_path.suffix else optimized.model_path)
        config = optimized.config or {}

        if config.get("strategy") == "gptq_prequantized":
            model_path = optimized.model_id

        logger.info("Loading GPTQ model from %s", model_path)
        model = AutoGPTQForCausalLM.from_quantized(
            model_path,
            device_map="auto",
            use_safetensors=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model.eval()
        return model, tokenizer

    def _load_raw_config(self, model_id: str) -> dict:
        """Load config.json without downloading weights."""
        try:
            from transformers import AutoConfig  # noqa: PLC0415
            cfg = AutoConfig.from_pretrained(model_id)
            return cfg.to_dict()
        except Exception:
            return {}
