"""
Detect model architecture from HuggingFace config.json.
Maps HF architecture names to InferX's ModelArchitecture enum.
"""

from __future__ import annotations

from typing import Any

from inferx.core.exceptions import ArchitectureError
from inferx.core.logger import get_logger
from inferx.core.types import ModelArchitecture

logger = get_logger("architecture_detector")

# Map of HF architecture class names → ModelArchitecture
_ARCH_MAP: dict[str, ModelArchitecture] = {
    # Causal LM
    "LlamaForCausalLM": ModelArchitecture.CAUSAL_LM,
    "MistralForCausalLM": ModelArchitecture.CAUSAL_LM,
    "GPT2LMHeadModel": ModelArchitecture.CAUSAL_LM,
    "GPTNeoXForCausalLM": ModelArchitecture.CAUSAL_LM,
    "GPTJForCausalLM": ModelArchitecture.CAUSAL_LM,
    "GPTBigCodeForCausalLM": ModelArchitecture.CAUSAL_LM,
    "PhiForCausalLM": ModelArchitecture.CAUSAL_LM,
    "Phi3ForCausalLM": ModelArchitecture.CAUSAL_LM,
    "MptForCausalLM": ModelArchitecture.CAUSAL_LM,
    "FalconForCausalLM": ModelArchitecture.CAUSAL_LM,
    "RWForCausalLM": ModelArchitecture.CAUSAL_LM,
    "OlmoForCausalLM": ModelArchitecture.CAUSAL_LM,
    "Gemma2ForCausalLM": ModelArchitecture.CAUSAL_LM,
    "GemmaForCausalLM": ModelArchitecture.CAUSAL_LM,
    "Qwen2ForCausalLM": ModelArchitecture.CAUSAL_LM,
    "CohereForCausalLM": ModelArchitecture.CAUSAL_LM,
    "DeepseekV2ForCausalLM": ModelArchitecture.CAUSAL_LM,
    "BloomForCausalLM": ModelArchitecture.CAUSAL_LM,
    "OPTForCausalLM": ModelArchitecture.CAUSAL_LM,
    "CodeGenForCausalLM": ModelArchitecture.CAUSAL_LM,
    # Seq2Seq
    "T5ForConditionalGeneration": ModelArchitecture.SEQ2SEQ,
    "BartForConditionalGeneration": ModelArchitecture.SEQ2SEQ,
    "PegasusForConditionalGeneration": ModelArchitecture.SEQ2SEQ,
    "MarianMTModel": ModelArchitecture.SEQ2SEQ,
    "MT5ForConditionalGeneration": ModelArchitecture.SEQ2SEQ,
    "LongT5ForConditionalGeneration": ModelArchitecture.SEQ2SEQ,
    # Encoder-only
    "BertForMaskedLM": ModelArchitecture.ENCODER_ONLY,
    "BertForSequenceClassification": ModelArchitecture.ENCODER_ONLY,
    "RobertaForMaskedLM": ModelArchitecture.ENCODER_ONLY,
    "RobertaForSequenceClassification": ModelArchitecture.ENCODER_ONLY,
    "AlbertForMaskedLM": ModelArchitecture.ENCODER_ONLY,
    "DistilBertForMaskedLM": ModelArchitecture.ENCODER_ONLY,
    "ElectraForMaskedLM": ModelArchitecture.ENCODER_ONLY,
    "XLMRobertaForMaskedLM": ModelArchitecture.ENCODER_ONLY,
    "DebertaV2ForSequenceClassification": ModelArchitecture.ENCODER_ONLY,
    # Vision
    "ViTForImageClassification": ModelArchitecture.VISION,
    "CLIPModel": ModelArchitecture.VISION,
    "SiglipModel": ModelArchitecture.VISION,
    # Multimodal
    "LlavaForConditionalGeneration": ModelArchitecture.MULTIMODAL,
    "Idefics2ForConditionalGeneration": ModelArchitecture.MULTIMODAL,
    "PaliGemmaForConditionalGeneration": ModelArchitecture.MULTIMODAL,
}


class ArchitectureDetector:
    """Detects model type from HuggingFace config.json."""

    def detect(self, model_config: dict[str, Any]) -> ModelArchitecture:
        """
        Parse config['architectures'] and map to ModelArchitecture enum.

        Falls back to heuristics (model_type field) if architecture list
        is absent or contains unknown entries.
        """
        architectures: list[str] = model_config.get("architectures", [])

        for arch_name in architectures:
            if arch_name in _ARCH_MAP:
                arch = _ARCH_MAP[arch_name]
                logger.debug("Detected architecture '%s' → %s", arch_name, arch)
                return arch

        # Fallback: check model_type
        model_type: str = model_config.get("model_type", "").lower()
        arch = self._from_model_type(model_type)
        if arch != ModelArchitecture.UNKNOWN:
            logger.debug("Inferred architecture from model_type='%s' → %s", model_type, arch)
            return arch

        logger.warning(
            "Could not detect architecture from config (architectures=%s, model_type='%s'). "
            "Defaulting to CAUSAL_LM. Override with --model-type.",
            architectures,
            model_type,
        )
        return ModelArchitecture.CAUSAL_LM

    def _from_model_type(self, model_type: str) -> ModelArchitecture:
        causal_types = {"gpt", "llama", "mistral", "phi", "falcon", "bloom", "opt", "qwen", "gemma"}
        seq2seq_types = {"t5", "bart", "pegasus", "marian", "mt5"}
        encoder_types = {"bert", "roberta", "albert", "distilbert", "electra", "xlm"}

        for t in causal_types:
            if t in model_type:
                return ModelArchitecture.CAUSAL_LM
        for t in seq2seq_types:
            if t in model_type:
                return ModelArchitecture.SEQ2SEQ
        for t in encoder_types:
            if t in model_type:
                return ModelArchitecture.ENCODER_ONLY

        return ModelArchitecture.UNKNOWN
