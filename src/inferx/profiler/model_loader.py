"""
Load HuggingFace models with VRAM-aware device placement.
Handles: normal loading, CPU offload for large models, trust_remote_code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from inferx.core.config import get_config
from inferx.core.exceptions import ModelLoadError
from inferx.core.logger import get_logger

logger = get_logger("model_loader")

BYTES_PER_GB = 1024**3


@dataclass
class LoadedModel:
    model_id: str
    model: Any          # transformers PreTrainedModel
    tokenizer: Any      # transformers PreTrainedTokenizer
    config: dict        # model config dict (from config.json)
    device_map: Any     # dict or string used for device_map
    dtype_str: str
    estimated_vram_gb: float
    param_count: int


class ModelLoader:
    """Downloads and loads a model from HuggingFace Hub with VRAM awareness."""

    def load(
        self,
        model_id: str,
        device: Optional[str] = None,
        dtype_str: str = "float16",
        trust_remote_code: Optional[bool] = None,
        cache_dir: Optional[Path] = None,
    ) -> LoadedModel:
        """
        Load model and tokenizer from HuggingFace Hub.

        Strategy:
        1. Estimate model VRAM footprint from config (param count × bytes/param)
        2. If fits in VRAM: load to GPU directly
        3. If too large: use device_map='auto' (CPU/GPU split via accelerate)
        4. Return LoadedModel with model, tokenizer, and metadata
        """
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        cfg = get_config()
        device = device or cfg.device
        trust_rc = trust_remote_code if trust_remote_code is not None else cfg.trust_remote_code
        cache_dir_str = str(cache_dir) if cache_dir else (str(cfg.hf_cache_dir) if cfg.hf_cache_dir else None)

        logger.info("Loading model [bold]%s[/bold]...", model_id)

        # Load config to inspect model without downloading weights
        try:
            hf_config = AutoConfig.from_pretrained(
                model_id,
                trust_remote_code=trust_rc,
                cache_dir=cache_dir_str,
            )
        except Exception as e:
            raise ModelLoadError(f"Cannot load config for '{model_id}': {e}") from e

        config_dict = hf_config.to_dict()
        param_count = self._estimate_param_count(config_dict)
        dtype = getattr(torch, dtype_str, torch.float16)
        bytes_per_param = 2 if dtype == torch.float16 else 4
        estimated_vram_gb = (param_count * bytes_per_param) / BYTES_PER_GB

        logger.info(
            "Estimated VRAM: [metric]%.1f GB[/metric] (%.1fB params, %s)",
            estimated_vram_gb,
            param_count / 1e9,
            dtype_str,
        )

        # Decide device map strategy
        vram_limit = cfg.vram_limit_gb
        use_offload = estimated_vram_gb > vram_limit * 0.90

        if use_offload:
            logger.warning(
                "Model too large for pure GPU (%.1f GB > %.0f GB limit). "
                "Using device_map='auto' with CPU offloading — inference will be slower.",
                estimated_vram_gb,
                vram_limit,
            )
            device_map: Any = "auto"
        else:
            device_map = {"": device} if device.startswith("cuda") else {"": "cpu"}

        # Load tokenizer
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                trust_remote_code=trust_rc,
                cache_dir=cache_dir_str,
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
        except Exception as e:
            raise ModelLoadError(f"Cannot load tokenizer for '{model_id}': {e}") from e

        # Load model
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": trust_rc,
            "device_map": device_map,
            "torch_dtype": dtype,
            "cache_dir": cache_dir_str,
            "low_cpu_mem_usage": True,
        }

        try:
            model = self._load_model(model_id, config_dict, load_kwargs)
            model.eval()
        except Exception as e:
            raise ModelLoadError(f"Failed to load model '{model_id}': {e}") from e

        logger.info("[success]Model loaded successfully.[/success]")

        return LoadedModel(
            model_id=model_id,
            model=model,
            tokenizer=tokenizer,
            config=config_dict,
            device_map=device_map,
            dtype_str=dtype_str,
            estimated_vram_gb=estimated_vram_gb,
            param_count=param_count,
        )

    def _load_model(self, model_id: str, config_dict: dict, kwargs: dict) -> Any:
        """Load model using the appropriate AutoModel class."""
        from transformers import (
            AutoModel,
            AutoModelForCausalLM,
            AutoModelForMaskedLM,
            AutoModelForSeq2SeqLM,
        )

        arch_classes = config_dict.get("architectures", [])
        arch_lower = " ".join(arch_classes).lower()

        if "causallm" in arch_lower or "lmheadmodel" in arch_lower:
            return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        elif "seq2seq" in arch_lower or "conditionalgeneration" in arch_lower:
            return AutoModelForSeq2SeqLM.from_pretrained(model_id, **kwargs)
        elif "maskedlm" in arch_lower or "sequenceclassification" in arch_lower:
            return AutoModelForMaskedLM.from_pretrained(model_id, **kwargs)
        else:
            # Generic fallback
            logger.warning("Using AutoModel (generic) for unknown architecture.")
            return AutoModel.from_pretrained(model_id, **kwargs)

    def _estimate_param_count(self, config_dict: dict) -> int:
        """
        Estimate parameter count from config without downloading weights.
        Falls back to a heuristic if the config doesn't have enough info.
        """
        # Some configs expose num_parameters directly
        if "num_parameters" in config_dict:
            return int(config_dict["num_parameters"])

        # Try to calculate from architecture config
        hidden = config_dict.get("hidden_size", config_dict.get("d_model", 0))
        layers = config_dict.get("num_hidden_layers", config_dict.get("num_layers", 0))
        vocab = config_dict.get("vocab_size", 32000)
        heads = config_dict.get("num_attention_heads", 32)

        if hidden and layers:
            # Rough estimate: each transformer layer ≈ 12 * hidden^2
            params = 12 * hidden * hidden * layers + vocab * hidden
            logger.debug("Estimated %dM params from config (hidden=%d, layers=%d)", params // 1e6, hidden, layers)
            return params

        # Unknown model — assume 7B as safe overestimate
        logger.warning("Cannot estimate param count from config. Assuming 7B for VRAM planning.")
        return 7_000_000_000
