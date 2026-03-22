"""
Generates the FastAPI inference server code for a given model configuration.
The generated code is copied into the Docker container — it runs inside the container,
NOT on the host.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from inferx.core.logger import get_logger
from inferx.core.types import DeploymentConfig, ModelArchitecture

logger = get_logger("server_generator")

# Path to the server template source
_SERVER_SRC = Path(__file__).parent.parent / "server"


class ServerGenerator:
    """Copies and customizes the InferX server for a specific model+strategy."""

    def generate(
        self,
        deployment_config: DeploymentConfig,
        arch: ModelArchitecture,
        output_dir: Path,
    ) -> Path:
        """
        Generate server code directory for the Docker container.

        Copies src/inferx/server/ files and injects model-specific config.

        Args:
            deployment_config: Model/deployment configuration.
            arch: Model architecture (determines generation approach).
            output_dir: Container build directory (where Dockerfile lives).

        Returns:
            Path to generated server/ directory.
        """
        server_dir = output_dir / "server"
        server_dir.mkdir(parents=True, exist_ok=True)

        # Copy server source files
        for src_file in ["app.py", "middleware.py", "schemas.py", "__init__.py"]:
            src = _SERVER_SRC / src_file
            if src.exists():
                shutil.copy2(src, server_dir / src_file)
            else:
                logger.warning("Server source file not found: %s", src)

        # Generate requirements.txt
        self._write_requirements(deployment_config, server_dir)

        # Generate .env file for the container
        self._write_env(deployment_config, server_dir)

        logger.info("Server code generated → %s", server_dir)
        return server_dir

    def _write_requirements(self, dc: DeploymentConfig, server_dir: Path) -> None:
        """Write pinned requirements.txt for the container."""
        base_reqs = [
            "torch>=2.2",
            "transformers>=4.40",
            "accelerate>=0.28",
            "fastapi>=0.110",
            "uvicorn[standard]>=0.29",
            "sse-starlette>=1.8",
            "prometheus-client>=0.20",
            "pydantic>=2.0",
            "huggingface-hub>=0.22",
        ]

        from inferx.core.types import OptimizationStrategy
        strategy_reqs: dict[str, list[str]] = {
            OptimizationStrategy.BNB_NF4.value: ["bitsandbytes>=0.43"],
            OptimizationStrategy.GPTQ.value: ["auto-gptq>=0.7"],
            OptimizationStrategy.AWQ.value: ["autoawq>=0.2"],
            OptimizationStrategy.ONNX.value: ["optimum>=1.17", "onnxruntime-gpu>=1.17"],
        }

        extra = strategy_reqs.get(dc.strategy.value, [])
        all_reqs = base_reqs + extra

        req_path = server_dir / "requirements.txt"
        req_path.write_text("\n".join(all_reqs) + "\n")
        logger.debug("requirements.txt written with %d packages", len(all_reqs))

    def _write_env(self, dc: DeploymentConfig, server_dir: Path) -> None:
        """Write .env.example for the container."""
        env_content = f"""# InferX Server Environment Variables
MODEL_PATH={dc.model_volume_path}
MODEL_STRATEGY={dc.strategy.value}
SERVER_PORT={dc.port}
PYTHONUNBUFFERED=1
"""
        (server_dir / ".env.example").write_text(env_content)
