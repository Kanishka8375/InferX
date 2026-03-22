"""
Docker image builder — builds the InferX inference server image locally.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from inferx.core.config import get_config
from inferx.core.exceptions import ContainerizationError
from inferx.core.logger import get_logger
from inferx.core.types import DeploymentConfig

logger = get_logger("builder")


class DockerBuilder:
    """Builds and tags Docker images for InferX deployments."""

    def build(
        self,
        docker_dir: Path,
        deployment_config: DeploymentConfig,
        no_cache: bool = False,
    ) -> str:
        """
        Run docker build in the given directory.

        Args:
            docker_dir: Directory containing Dockerfile.
            deployment_config: Config with image name and tag.
            no_cache: If True, pass --no-cache to docker build.

        Returns:
            Full image reference: "name:tag".

        Raises:
            ContainerizationError: If docker build fails.
        """
        image_ref = f"{deployment_config.image_name}:{deployment_config.image_tag}"
        logger.info("Building Docker image: [cyan]%s[/cyan]...", image_ref)

        cmd = ["docker", "build", "-t", image_ref]
        if no_cache:
            cmd.append("--no-cache")
        cmd.append(str(docker_dir))

        try:
            result = subprocess.run(
                cmd,
                capture_output=False,   # Stream output to terminal
                check=True,
                timeout=1800,           # 30 min max for large images
            )
        except subprocess.CalledProcessError as e:
            raise ContainerizationError(
                f"docker build failed with exit code {e.returncode}. "
                "Check the build output above for details."
            ) from e
        except subprocess.TimeoutExpired as e:
            raise ContainerizationError(
                "docker build timed out after 30 minutes."
            ) from e
        except FileNotFoundError as e:
            raise ContainerizationError(
                "docker not found. Install Docker and ensure it's in PATH."
            ) from e

        logger.info("[success]Docker image built: %s[/success]", image_ref)
        return image_ref

    def image_exists(self, image_ref: str) -> bool:
        """Check if a Docker image already exists locally."""
        result = subprocess.run(
            ["docker", "image", "inspect", image_ref],
            capture_output=True,
            timeout=10,
        )
        return result.returncode == 0

    def get_image_size_gb(self, image_ref: str) -> float:
        """Return image size in GB."""
        result = subprocess.run(
            ["docker", "image", "inspect", image_ref, "--format", "{{.Size}}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            try:
                return int(result.stdout.strip()) / 1024**3
            except ValueError:
                pass
        return 0.0
