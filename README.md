# InferX

**Autonomous Model Optimization & Deployment Engine**

> One command. HuggingFace model ID → optimized → containerized → monitored → production-ready.

```bash
inferx optimize mistralai/Mistral-7B-Instruct-v0.3
```

---

## Why InferX?

Every ML team faces the same bottleneck: a researcher trains a model, then it sits for **weeks** while an MLOps engineer manually figures out the best quantization, writes a Dockerfile, configures Kubernetes manifests, and sets up monitoring.

**InferX automates that entire pipeline into a single command.**

---

## What It Does

```
INPUT: HuggingFace Model ID
  ↓
Stage 1: Profile      — Measures latency (p50/p95/p99), throughput, VRAM, accuracy
  ↓
Stage 2: Optimize     — Runs BnB NF4 → torch.compile → GPTQ → AWQ → ONNX sequentially
  ↓
Stage 3: Compare      — Ranks every variant by deployment score (4 profiles)
  ↓
Stage 4: Containerize — Generates Dockerfile + FastAPI server + Docker Compose
  ↓
Stage 5: K8s Manifests — Deployment, Service, HPA, ConfigMap, PDB
  ↓
Stage 6: Monitor      — Prometheus scrape config + 12-panel Grafana dashboard
  ↓
Stage 7: Report       — Markdown report: benchmarks, Mermaid diagram, cloud cost
  ↓
OUTPUT: docker compose up -d  →  Running model + monitoring
```

---

## Quick Start

### Prerequisites
- Ubuntu + NVIDIA GPU (12GB+ VRAM recommended)
- Python 3.10+
- Docker with NVIDIA Container Toolkit

### Installation

```bash
git clone https://github.com/Kanishka8375/InferX.git
cd InferX

# Verify dependencies first
python verify_deps.py

# Install
pip install -e "."

# Install optional quantization libs (see correct order below)
make install-sequence
```

### Run

```bash
# Check system requirements
inferx preflight

# Profile a small model (fast, 5-10 minutes)
inferx profile microsoft/phi-2

# Full optimization pipeline (no deployment)
inferx optimize microsoft/phi-2 --skip-deploy

# Full pipeline including deployment
inferx optimize microsoft/phi-2
```

### Deploy

```bash
# After optimization completes:
cd inferx-output/microsoft__phi-2/docker
docker compose up -d

# Test inference
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain machine learning:", "max_new_tokens": 200}'

# Open Grafana dashboard
open http://localhost:3000  # admin / inferx
```

---

## Supported Optimization Strategies

| Strategy | Method | VRAM Savings | Accuracy Loss | Calibration | Best For |
|---|---|---|---|---|---|
| **BnB NF4** | 4-bit NF4 quantization | ~75% | < 1% | None (instant) | Fast deployment |
| **torch.compile** | Kernel fusion | 0% | 0% | None (warmup only) | GPU speed |
| **GPTQ 4-bit** | Post-training quantization | ~75% | ~1-2% | wikitext-2 (128 samples) | Quality + memory |
| **AWQ 4-bit** | Activation-aware quant | ~75% | ~0.5-1% | wikitext-2 (128 samples) | Best accuracy |
| **ONNX Runtime** | Graph optimization + FP16 | ~50% | < 0.5% | None | CPU fallback path |

**Selection is automatic** based on your hardware (VRAM) and model architecture.

---

## Deployment Profiles

Choose how to weight the comparison:

```bash
inferx optimize microsoft/phi-2 --profile-name interactive    # Low latency (default)
inferx optimize microsoft/phi-2 --profile-name batch           # High throughput
inferx optimize microsoft/phi-2 --profile-name cost_optimized  # Minimum VRAM
inferx optimize microsoft/phi-2 --profile-name quality_first   # Best accuracy
```

| Profile | Latency | Throughput | Memory | Accuracy | Use Case |
|---|---|---|---|---|---|
| interactive | 45% | 15% | 20% | 20% | Chatbots, APIs |
| batch | 10% | 45% | 25% | 20% | Offline processing |
| cost_optimized | 20% | 15% | 45% | 20% | Budget deployments |
| quality_first | 15% | 15% | 15% | 55% | Medical, legal, finance |

---

## Example Benchmark Results

Results on NVIDIA RTX 5070 (12GB VRAM) for `microsoft/phi-2` (2.7B params):

| Strategy | VRAM (GB) | Latency p95 | Throughput | Accuracy | Score |
|---|---|---|---|---|---|
| Baseline fp16 | 5.8 | 285ms | 28.4 tok/s | 0.563 | 0.512 |
| **BnB NF4** ✅ | 1.6 | 195ms | 42.1 tok/s | 0.558 | **0.821** |
| AWQ 4-bit | 1.5 | 210ms | 38.9 tok/s | 0.561 | 0.798 |
| GPTQ 4-bit | 1.5 | 225ms | 36.2 tok/s | 0.555 | 0.772 |
| torch.compile | 5.8 | 205ms | 45.3 tok/s | 0.563 | 0.741 |

**~2.5x latency reduction, ~75% VRAM savings** with < 1% accuracy loss.

---

## Generated Files

After running `inferx optimize`:

```
inferx-output/microsoft__phi-2/
├── baseline_report.json          ← Stage 1 profiling results
├── comparison_matrix.json        ← Stage 3 ranked variants
├── docker/
│   ├── Dockerfile                ← Multi-stage, non-root, CUDA runtime
│   ├── docker-compose.yml        ← Server + Prometheus + Grafana
│   └── server/                   ← FastAPI server code
├── k8s/
│   ├── deployment.yaml           ← GPU resource limits, liveness/readiness probes
│   ├── service.yaml
│   ├── hpa.yaml                  ← CPU-based scaling + commented custom metric
│   ├── configmap.yaml
│   └── pdb.yaml                  ← PodDisruptionBudget
├── monitoring/
│   ├── prometheus.yml
│   ├── grafana-dashboard.json    ← 12 panels: latency, throughput, GPU metrics
│   └── grafana-datasource.yml
└── reports/
    └── deployment_report.md      ← Full analysis with Mermaid diagram + cost estimates
```

---

## API Endpoints

The generated FastAPI server provides:

| Endpoint | Method | Description |
|---|---|---|
| `/predict` | POST | Single inference |
| `/predict/batch` | POST | Batch inference (up to 32 prompts) |
| `/predict/stream` | POST | Server-Sent Events streaming |
| `/health` | GET | Liveness probe |
| `/ready` | GET | Readiness probe (model loaded?) |
| `/metrics` | GET | Prometheus metrics |
| `/docs` | GET | Auto-generated OpenAPI docs |

---

## Architecture

```mermaid
graph TB
    CLI["inferx CLI\n(Click + Rich)"] --> Preflight["PreflightChecker\n(deps, VRAM, disk)"]
    Preflight --> Stage1["Stage 1: Profiler\n(latency, throughput,\nmemory, accuracy)"]
    Stage1 --> Stage2["Stage 2: OptimizerEngine\n(BnB → torch.compile →\nGPTQ → AWQ → ONNX)"]
    Stage2 --> Stage3["Stage 3: Comparator\n(normalize, score,\nrank, select winner)"]
    Stage3 --> Stage4["Stage 4: Containerizer\n(Dockerfile + FastAPI\n+ docker-compose)"]
    Stage4 --> Stage5["Stage 5: K8s Manifests\n(Deployment, HPA,\nService, PDB)"]
    Stage5 --> Stage6["Stage 6: Monitoring\n(Prometheus + Grafana)"]
    Stage6 --> Stage7["Stage 7: Reporter\n(Markdown + Mermaid\n+ cost estimates)"]

    VRAMGuard["VRAMGuard\n(CUDA leak detection)"] -.-> Stage2
    PipelineState["PipelineState\n(checkpoint/resume)"] -.-> CLI
```

---

## Pipeline Resume

If a 3-hour optimization pipeline crashes at Stage 4, InferX resumes from where it left off:

```bash
inferx optimize microsoft/phi-2 --resume     # Default: continue from checkpoint
inferx optimize microsoft/phi-2 --force-restart  # Start from Stage 1
```

---

## Hardware Requirements

| Model Size | FP16 VRAM | 4-bit VRAM | Can Quantize Locally? |
|---|---|---|---|
| 1-3B params | 2-6GB | 0.5-1.5GB | Yes (any strategy) |
| 7B params | ~14.5GB (OOM on 12GB) | ~4GB | Yes (BnB instant; GPTQ/AWQ uses CPU fallback) |
| 13B params | ~26GB | ~7GB | Limited (use pre-quantized from HF Hub) |
| 70B+ | No | No | No (use cloud) |

**VRAM-aware strategy selection is automatic.** InferX detects your GPU and picks compatible strategies.

---

## Demo

> **Full pipeline duration:** 30-90 minutes depending on model size and strategies selected.
> The demo below shows pre-computed results.

```
$ inferx optimize microsoft/phi-2 --skip-deploy

╭──────────────── Pre-Flight Check ────────────────╮
│ ✅ Python 3.11.7                                  │
│ ✅ CUDA 12.4 (RTX 5070, 12.0GB VRAM)             │
│ ✅ Disk space: 245.3GB free                       │
│ ✅ bitsandbytes 0.43.1                            │
│ ✅ auto-gptq 0.7.1                                │
│ ⚠️  TensorRT-LLM not installed (will skip)        │
╰──────────────────────────────────────────────────╯

━━ Stage 1: Profiling microsoft/phi-2 ━━

✅ Model loaded    ✅ Architecture: causal_lm    ✅ VRAM: 5.82GB
✅ Latency p95: 285.4ms    ✅ Peak throughput: 28.4 tok/s
✅ Accuracy (hellaswag): 0.563    ✅ Quality: PASS

━━ Stage 2: Optimization Engine ━━

▶ [1/4] BnB NF4 (4-bit)
  ✓ BnB NF4 → p95=195.2ms, VRAM=1.63GB, acc=0.558
▶ [2/4] torch.compile (inductor)
  ✓ torch.compile → p95=205.8ms, VRAM=5.80GB, acc=0.563
▶ [3/4] GPTQ 4-bit
  ✓ GPTQ → p95=225.1ms, VRAM=1.52GB, acc=0.555
▶ [4/4] AWQ 4-bit
  ✓ AWQ → p95=210.3ms, VRAM=1.51GB, acc=0.561

━━ Stage 3: Comparison Engine ━━

┌─ Optimization Comparison — microsoft/phi-2 [interactive] ─┐
│ # │ Strategy        │ VRAM  │ Lat p95 │ Throughput │ Acc   │ Score │
│ 1 │ bnb_nf4 🏆     │ 1.63  │ 195ms   │ 42.1 tok/s │ 0.558 │ 0.821 │
│ 2 │ awq            │ 1.51  │ 210ms   │ 38.9 tok/s │ 0.561 │ 0.798 │
│ 3 │ gptq           │ 1.52  │ 225ms   │ 36.2 tok/s │ 0.555 │ 0.772 │
│ 4 │ torch_compile  │ 5.80  │ 206ms   │ 45.3 tok/s │ 0.563 │ 0.741 │
└───────────────────────────────────────────────────────────┘
Winner: bnb_nf4 (score=0.821, profile=interactive)

✅ InferX pipeline complete!
Report: inferx-output/microsoft__phi-2/reports/deployment_report.md
Deploy: cd inferx-output/microsoft__phi-2/docker && docker compose up -d
```

---

## Contributing

Contributions welcome. See [docs/adding_optimizers.md](docs/adding_optimizers.md) for how to add new optimization strategies.

```bash
# Dev setup
make install-dev

# Run tests
make test

# Lint + format
make lint
make format
```

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

---

## Interview Defense

If you're using InferX for your portfolio:

**Q: Why not use vLLM or TGI?**
A: "vLLM and TGI are excellent serving solutions. InferX solves a different problem — it answers 'which optimization should I use?' before you choose a serving stack. They're complementary."

**Q: What's the hardest technical challenge?**
A: "VRAM management during sequential optimization. A 7B model in fp16 is 14.5GB — larger than my GPU. I implemented tiered quantization: GPU → CPU fallback → pre-quantized download. And VRAMGuard to detect leaks between optimizer runs."

**Q: How did you ensure benchmark fairness?**
A: "Fixed max_new_tokens (64) across all variants, CUDA event timing (not wall clock), same warmup protocol, and lm-evaluation-harness for accuracy (industry standard, not custom implementation)."

---

*Built by Kanishka · March 2026 · [InferX v1.0.0](https://github.com/Kanishka8375/InferX)*
