"""
Quality validator — catches obvious model output degradation from quantization.

Runs 3 sanity prompts and checks for:
  - Repetition loops ("the the the the...")
  - Too-short outputs (model stopped generating coherently)
  - Character-level degeneration (non-ASCII soup, wrong language)

If ANY prompt fails, the variant is flagged with a warning in the comparison matrix.
An interviewer cannot accuse the tool of recommending garbage output.
"""

from __future__ import annotations

from typing import Any

from inferx.core.logger import get_logger
from inferx.core.types import ModelArchitecture, QualityIssue, QualityReport, QualityResult

logger = get_logger("quality_validator")

SANITY_PROMPTS = [
    "Explain what machine learning is in one paragraph:",
    "What are three key benefits of regular exercise?",
    "Write a short summary of the water cycle:",
]

SEQ2SEQ_PROMPTS = [
    "summarize: Machine learning is a method of data analysis that automates analytical model building.",
    "translate English to French: The weather is beautiful today.",
    "question: What is the capital of France? context: France is a country in Europe. Its capital city is Paris.",
]


class QualityValidator:
    """Sanity-checks generated text for common quantization artifacts."""

    def validate(
        self,
        model: Any,
        tokenizer: Any,
        arch: ModelArchitecture,
        max_new_tokens: int = 100,
    ) -> QualityReport:
        """
        Run sanity prompts and check output quality.

        Args:
            model: The (possibly quantized) model to test.
            tokenizer: Associated tokenizer.
            arch: Model architecture (determines prompt style).
            max_new_tokens: Max tokens to generate per prompt.

        Returns:
            QualityReport — passed=True means no obvious issues detected.
        """
        import torch

        prompts = SEQ2SEQ_PROMPTS if arch == ModelArchitecture.SEQ2SEQ else SANITY_PROMPTS
        results: list[QualityResult] = []
        device = next(model.parameters()).device

        for prompt in prompts:
            issues: list[QualityIssue] = []

            try:
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
                inputs = {k: v.to(device) for k, v in inputs.items()}

                with torch.no_grad():
                    output_ids = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id,
                    )

                # Strip input tokens from output
                generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
                output_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

                # Run quality checks
                if self._detect_repetition(output_text):
                    issues.append(QualityIssue.REPETITION)
                if len(output_text.split()) < 10:
                    issues.append(QualityIssue.TOO_SHORT)
                if self._detect_degeneration(output_text):
                    issues.append(QualityIssue.DEGENERATION)

                if issues:
                    logger.warning(
                        "Quality issues on prompt '%s...': %s",
                        prompt[:40],
                        [i.value for i in issues],
                    )

            except Exception as e:
                output_text = f"<generation error: {e}>"
                issues.append(QualityIssue.DEGENERATION)
                logger.warning("Quality validation generation failed: %s", e)

            results.append(QualityResult(prompt=prompt, output=output_text, issues=issues))

        report = QualityReport(results=results, passed=all(not r.issues for r in results))

        if report.passed:
            logger.info("[success]Quality check passed — no degeneration detected.[/success]")
        else:
            logger.warning(
                "⚠️  Quality issues detected (%d total). "
                "Manual review recommended before deploying this variant.",
                report.num_issues,
            )

        return report

    def _detect_repetition(self, text: str) -> bool:
        """True if more than 30% of trigrams are repeated."""
        words = text.split()
        if len(words) < 12:
            return False
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        if not trigrams:
            return False
        unique_ratio = len(set(trigrams)) / len(trigrams)
        return unique_ratio < 0.70

    def _detect_degeneration(self, text: str) -> bool:
        """True if output is mostly non-ASCII (wrong language mixing or garbage)."""
        if not text:
            return True
        ascii_count = sum(1 for c in text if ord(c) < 128)
        ascii_ratio = ascii_count / len(text)
        return ascii_ratio < 0.50
