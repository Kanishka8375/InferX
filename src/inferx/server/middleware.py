"""
Prometheus metrics middleware for the InferX inference server.

Instruments:
  - request_count: Counter (by endpoint, status_code)
  - request_latency_seconds: Histogram (p50/p95/p99 via quantiles)
  - active_requests: Gauge
  - gpu_utilization_percent: Gauge (polled from nvidia-smi)
  - gpu_memory_used_bytes: Gauge
"""

from __future__ import annotations

import subprocess
import time
from typing import Callable

from prometheus_client import Counter, Gauge, Histogram
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

# ── Prometheus metrics ────────────────────────────────────────────────────────

REQUEST_COUNT = Counter(
    "inferx_request_total",
    "Total number of inference requests",
    labelnames=["endpoint", "status_code"],
)

REQUEST_LATENCY = Histogram(
    "inferx_request_duration_seconds",
    "Inference request latency in seconds",
    labelnames=["endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

ACTIVE_REQUESTS = Gauge(
    "inferx_active_requests",
    "Number of requests currently being processed",
)

TOKENS_GENERATED = Counter(
    "inferx_tokens_generated_total",
    "Total number of tokens generated",
)

GPU_UTILIZATION = Gauge(
    "inferx_gpu_utilization_percent",
    "GPU utilization percentage (from nvidia-smi)",
    labelnames=["gpu_index"],
)

GPU_MEMORY_USED = Gauge(
    "inferx_gpu_memory_used_bytes",
    "GPU memory currently in use (bytes)",
    labelnames=["gpu_index"],
)


class MetricsMiddleware(BaseHTTPMiddleware):
    """Starlette middleware that instruments every request with Prometheus metrics."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        endpoint = request.url.path
        ACTIVE_REQUESTS.inc()

        start_time = time.perf_counter()
        try:
            response = await call_next(request)
            status_code = str(response.status_code)
        except Exception:
            status_code = "500"
            raise
        finally:
            elapsed = time.perf_counter() - start_time
            ACTIVE_REQUESTS.dec()
            REQUEST_COUNT.labels(endpoint=endpoint, status_code=status_code).inc()
            REQUEST_LATENCY.labels(endpoint=endpoint).observe(elapsed)

        return response


def collect_gpu_metrics() -> None:
    """Poll GPU metrics from nvidia-smi and update Prometheus gauges."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            return

        for line in result.stdout.strip().split("\n"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            gpu_idx, util_pct, mem_mib = parts[0], parts[1], parts[2]
            GPU_UTILIZATION.labels(gpu_index=gpu_idx).set(float(util_pct))
            GPU_MEMORY_USED.labels(gpu_index=gpu_idx).set(float(mem_mib) * 1024 * 1024)  # MiB → bytes
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
