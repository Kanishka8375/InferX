"""
Generates optimized multi-stage Dockerfiles for InferX inference servers.

Key design (Addendum CF10):
  - Model weights are NOT baked into the image
  - Server image is ~4GB (code + deps only)
  - Model is mounted at runtime via Docker volume
  - Multi-stage build: devel (build) → runtime (prod)
  - Non-root user for security
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from inferx.core.config import get_config
from inferx.core.logger import get_logger
from inferx.core.types import DeploymentConfig, OptimizationStrategy

logger = get_logger("dockerfile_generator")

# Strategy → extra pip packages needed at runtime
_STRATEGY_DEPS: dict[OptimizationStrategy, list[str]] = {
    OptimizationStrategy.BASELINE: [],
    OptimizationStrategy.BNB_NF4: ["bitsandbytes>=0.43"],
    OptimizationStrategy.TORCH_COMPILE: [],
    OptimizationStrategy.GPTQ: ["auto-gptq>=0.7"],
    OptimizationStrategy.AWQ: ["autoawq>=0.2"],
    OptimizationStrategy.ONNX: ["optimum>=1.17", "onnxruntime-gpu>=1.17"],
    OptimizationStrategy.TENSORRT: [],
}


class DockerfileGenerator:
    """Generates multi-stage Dockerfile for the InferX inference server."""

    def generate(
        self,
        deployment_config: DeploymentConfig,
        output_dir: Path,
    ) -> Path:
        """
        Generate Dockerfile and docker-compose.yml.

        Args:
            deployment_config: Deployment configuration.
            output_dir: Directory to write Dockerfile + compose files.

        Returns:
            Path to generated Dockerfile.
        """
        cfg = get_config()
        output_dir.mkdir(parents=True, exist_ok=True)

        strategy = deployment_config.strategy
        extra_deps = _STRATEGY_DEPS.get(strategy, [])

        dockerfile_content = self._render_dockerfile(
            cuda_devel_image=cfg.cuda_devel_image,
            cuda_runtime_image=cfg.cuda_base_image,
            extra_deps=extra_deps,
            strategy=strategy.value,
        )

        compose_content = self._render_compose(deployment_config, cfg)

        dockerfile_path = output_dir / "Dockerfile"
        dockerfile_path.write_text(dockerfile_content)

        compose_path = output_dir / "docker-compose.yml"
        compose_path.write_text(compose_content)

        logger.info("Dockerfile → %s", dockerfile_path)
        logger.info("docker-compose.yml → %s", compose_path)

        return dockerfile_path

    def _render_dockerfile(
        self,
        cuda_devel_image: str,
        cuda_runtime_image: str,
        extra_deps: list[str],
        strategy: str,
    ) -> str:
        extra_pip = " ".join(f'"{d}"' for d in extra_deps)
        extra_pip_cmd = f"RUN pip install {extra_pip}" if extra_deps else "# No strategy-specific deps"

        return f"""# InferX Inference Server — Multi-stage Dockerfile
# Model weights are NOT baked in — mount via volume at runtime.
# Image size: ~4GB (deps only, no model weights)

# ── Stage 1: Builder ─────────────────────────────────────────────────────────
FROM {cuda_devel_image} AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
    python3.11 python3.11-dev python3-pip python3.11-venv \\
    build-essential git curl \\
    && rm -rf /var/lib/apt/lists/*

RUN python3.11 -m pip install --upgrade pip setuptools wheel

# Install base ML deps
RUN pip install --no-cache-dir \\
    torch>=2.2 --index-url https://download.pytorch.org/whl/cu124 \\
    transformers>=4.40 \\
    accelerate>=0.28 \\
    fastapi>=0.110 \\
    "uvicorn[standard]>=0.29" \\
    sse-starlette>=1.8 \\
    prometheus-client>=0.20 \\
    pydantic>=2.0

# Install strategy-specific deps
{extra_pip_cmd}

# ── Stage 2: Runtime ─────────────────────────────────────────────────────────
FROM {cuda_runtime_image} AS runtime

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
    python3.11 python3-pip \\
    curl \\
    nvidia-utils-535 \\
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
COPY --from=builder /usr/local/bin /usr/local/bin

# Security: run as non-root
RUN useradd --create-home --shell /bin/bash inferx
WORKDIR /app
RUN chown inferx:inferx /app
USER inferx

# Copy server code
COPY --chown=inferx:inferx server/ /app/

# Model is mounted at runtime — NOT baked into image
# Mount: docker run -v /path/to/model:/models/current ...
ENV MODEL_PATH=/models/current
ENV MODEL_STRATEGY={strategy}
ENV SERVER_PORT=8080
ENV PYTHONUNBUFFERED=1

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \\
    CMD curl -f http://localhost:$SERVER_PORT/health || exit 1

EXPOSE $SERVER_PORT

CMD ["python3.11", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
"""

    def _render_compose(self, dc: DeploymentConfig, cfg) -> str:
        return f"""# InferX Docker Compose — GPU deployment with monitoring
# Usage:
#   docker compose up -d
#   docker compose down
#
# Model must be at: ./model (mounted to /models/current in container)

version: "3.8"

services:
  inferx-server:
    build: .
    image: {dc.image_name}:{dc.image_tag}
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=0
      - MODEL_PATH=/models/current
      - MODEL_STRATEGY={dc.strategy.value}
      - SERVER_PORT={dc.port}
    ports:
      - "{dc.port}:{dc.port}"
    volumes:
      - ./model:/models/current:ro   # Mount your optimized model here
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:{dc.port}/health"]
      interval: 30s
      timeout: 10s
      retries: 5
      start_period: 120s
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped
    networks:
      - inferx

  prometheus:
    image: prom/prometheus:v2.51.0
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml:ro
    ports:
      - "9090:9090"
    command:
      - "--config.file=/etc/prometheus/prometheus.yml"
      - "--storage.tsdb.retention.time=7d"
    restart: unless-stopped
    networks:
      - inferx

  grafana:
    image: grafana/grafana:10.4.0
    volumes:
      - ./monitoring/grafana-dashboard.json:/etc/grafana/provisioning/dashboards/inferx.json:ro
      - ./monitoring/grafana-datasource.yml:/etc/grafana/provisioning/datasources/prometheus.yml:ro
      - grafana-data:/var/lib/grafana
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=inferx
      - GF_USERS_ALLOW_SIGN_UP=false
    restart: unless-stopped
    networks:
      - inferx

networks:
  inferx:
    driver: bridge

volumes:
  grafana-data:
"""
