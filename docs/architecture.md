# InferX Architecture

## System Overview

InferX is a 7-stage pipeline that takes a HuggingFace model ID as input and produces
a fully optimized, containerized, monitored, production-ready deployment.

```
INPUT: HuggingFace Model ID
  │
  ▼ Stage 1: Profiler
  │   • Download model from HF Hub
  │   • Detect architecture (causal LM, seq2seq, encoder-only)
  │   • Benchmark: latency (p50/p95/p99), throughput, memory, accuracy
  │   • Output: baseline_report.json
  │
  ▼ Stage 2: Optimization Engine
  │   • Select compatible strategies (VRAM-aware)
  │   • Run sequentially: BnB → torch.compile → GPTQ → AWQ → ONNX
  │   • Each variant: same benchmark suite as Stage 1
  │   • VRAMGuard between each run
  │   • Output: per-strategy results
  │
  ▼ Stage 3: Comparison Engine
  │   • Normalize all metrics to [0, 1]
  │   • Score with deployment profile weights (interactive/batch/cost/quality)
  │   • Rank variants, select winner
  │   • Output: comparison_matrix.json + terminal table
  │
  ▼ Stage 4: Containerizer
  │   • Generate FastAPI server code (POST /predict, /predict/batch, /predict/stream)
  │   • Generate multi-stage Dockerfile (model as volume, not baked in)
  │   • Generate docker-compose.yml with Prometheus + Grafana
  │   • Output: docker/ directory
  │
  ▼ Stage 5: K8s Deployer
  │   • Generate Kubernetes manifests (Deployment, Service, HPA, PDB, ConfigMap)
  │   • Validate with kubectl --dry-run=client
  │   • Output: k8s/ directory
  │
  ▼ Stage 6: Monitoring
  │   • Generate prometheus.yml scrape config
  │   • Generate Grafana dashboard JSON (12 panels)
  │   • Output: monitoring/ directory
  │
  ▼ Stage 7: Reporter
      • Render Jinja2 report template
      • Include benchmark tables, Mermaid diagram, cost estimates
      • Output: reports/deployment_report.md
```

## Key Design Decisions

### Sequential Optimization (Not Parallel)
All optimizers run sequentially because of the 12GB VRAM constraint.
Loading a 7B model in fp16 takes ~14.5GB — impossible to do in parallel.
VRAMGuard clears CUDA cache between each strategy to prevent memory leaks.

### Model Volume Mount (Not Baked Into Image)
Docker images contain server code + dependencies (~4GB) but NOT model weights.
Models are mounted as Docker volumes at runtime.
This means: build the image once, swap models by changing the volume mount.

### Docker Compose (Primary) vs Kind (Advanced)
Docker Compose with NVIDIA runtime is the primary deployment target because:
- GPU passthrough works reliably out of the box
- Single-command deployment: `docker compose up -d`
- Full monitoring stack included (Prometheus + Grafana)

Kind is documented but optional because GPU passthrough in Kind requires
additional NVIDIA Container Toolkit configuration that is environment-specific.

### Deployment Profiles (Not Fixed Weights)
The comparison scorer uses deployment profiles instead of fixed weights:
- `interactive`: latency 45%, throughput 15%, memory 20%, accuracy 20%
- `batch`: latency 10%, throughput 45%, memory 25%, accuracy 20%
- `cost_optimized`: latency 20%, throughput 15%, memory 45%, accuracy 20%
- `quality_first`: latency 15%, throughput 15%, memory 15%, accuracy 55%

### lm-evaluation-harness for Accuracy
Accuracy is measured using EleutherAI's lm-evaluation-harness, not a custom
implementation. This ensures numbers are directly comparable to published
benchmarks and eliminates tokenization alignment bugs.

## Module Structure

```
src/inferx/
├── core/           # Config, logging, types, preflight, pipeline state
├── profiler/       # Stage 1: benchmark suite
├── optimizer/      # Stage 2: quantization/compilation strategies
├── comparator/     # Stage 3: metric normalization + scoring
├── server/         # FastAPI inference server (runs inside Docker)
├── containerizer/  # Stage 4: Dockerfile + compose generation
├── deployer/       # Stage 5: K8s manifests + Docker Compose deployment
├── monitoring/     # Stage 6: Prometheus + Grafana config
├── reporter/       # Stage 7: Markdown report generation
└── cli.py          # Click CLI entry point
```
