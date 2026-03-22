# Benchmark Methodology

## Overview

InferX uses a standardized benchmark suite to enable fair comparison across optimization strategies.
Every optimization variant runs the exact same benchmarks as the baseline.

## Latency Benchmark

**Tool:** CUDA event-based timing (`torch.cuda.Event`)
**Why not `time.time()`:** CPU timers measure wall clock including Python overhead and CUDA async execution.
CUDA events measure actual GPU execution time.

**Protocol:**
1. Build prompt of target length (32/128/512 tokens from filler text)
2. 5 warmup runs (not measured — allows CUDA kernels to warm up)
3. 50 timed runs per prompt length (fixed `max_new_tokens=64` for fair comparison)
4. Sort latencies, compute p50/p95/p99

**Time to First Token (TTFT):** Measured separately by generating exactly 1 token.
TTFT matters for interactive applications — users notice the delay before any response appears.

**Why fixed `max_new_tokens`:** Variable output length makes latency comparison meaningless.
All variants generate exactly 64 tokens — what varies is the optimization technique.

## Throughput Benchmark

**Metric:** Tokens per second (total_generated_tokens / total_time)
**Batch sizes tested:** [1, 2, 4, 8] (stops at OOM)
**Fixed input length:** 128 tokens (standard interactive prompt)

**Warmup:** 1 batch run before timing starts.

## Accuracy Benchmark

**Tool:** [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) v0.4+
**Why not custom:** Custom HellaSwag implementations frequently have tokenization alignment bugs.
lm-eval is battle-tested by the ML community and produces numbers directly comparable to published benchmarks.

**Benchmarks by architecture:**
| Architecture | Task | Metric | Samples |
|---|---|---|---|
| CAUSAL_LM | HellaSwag | acc_norm | 200 |
| SEQ2SEQ | HellaSwag | acc_norm | 200 |
| ENCODER_ONLY | WiC | acc | 200 |

**Why 200 samples:** Full HellaSwag has 10,042 validation samples — takes ~4 hours for large models.
200 samples gives ~95% rank correlation with full benchmark scores, providing useful signal in ~5 minutes.

## Quality Validation

3 sanity prompts are run on every optimization variant. Outputs are checked for:
- **Repetition:** >30% of word trigrams are repeated → "the the the the..."
- **Too short:** Generated output is < 10 words
- **Degeneration:** <50% ASCII characters → garbage/wrong language output

These are fast heuristic checks, not semantic quality measures.
If any check fails, the variant is flagged with ⚠️ in the comparison matrix.
Manual review is recommended before production deployment.

## Memory Measurement

**VRAM used:** `torch.cuda.memory_allocated()` — actual bytes allocated (not reserved)
**VRAM peak:** `torch.cuda.max_memory_allocated()` — peak allocation during inference

Memory is measured after the model is loaded and a benchmark inference is run.
This captures the KV cache allocation that's not visible from model weights alone.

## Statistical Rigor

- All metrics computed from ≥ 50 observations (warmup excluded)
- p95 is used as the primary latency metric (more representative than mean for user-facing latency)
- All optimizers benchmarked sequentially to prevent GPU state interference
- `torch.cuda.reset_peak_memory_stats()` called before each variant's memory measurement
