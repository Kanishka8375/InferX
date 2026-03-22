"""
Kind cluster manager — for advanced users who want local K8s deployment.

NOTE: Kind + GPU is complex (requires NVIDIA container toolkit + custom config).
See docs/k8s-gpu-setup.md for setup instructions.
Docker Compose is the recommended deployment for local demos (see deployer.py).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from inferx.core.logger import get_logger

logger = get_logger("kind_manager")

_KIND_CONFIG = """# Kind cluster config with GPU support
apiVersion: kind.x-k8s.io/v1alpha4
kind: Cluster
nodes:
  - role: control-plane
    extraMounts:
      - hostPath: /dev/dri
        containerPath: /dev/dri
"""


class KindManager:
    """Manages local Kind Kubernetes clusters for development testing."""

    def create_cluster(self, name: str = "inferx", config_path: Path | None = None) -> bool:
        """
        Create a Kind cluster. GPU support requires NVIDIA container toolkit.

        Args:
            name: Cluster name.
            config_path: Path to Kind config YAML. Uses default GPU config if None.

        Returns:
            True if cluster created successfully.
        """
        if self.cluster_exists(name):
            logger.info("Kind cluster '%s' already exists.", name)
            return True

        cmd = ["kind", "create", "cluster", "--name", name]
        if config_path:
            cmd += ["--config", str(config_path)]

        try:
            subprocess.run(cmd, check=True, timeout=300)
            logger.info("Kind cluster '%s' created.", name)
            return True
        except subprocess.CalledProcessError as e:
            logger.error("Failed to create Kind cluster: %s", e)
            return False
        except FileNotFoundError:
            logger.error("kind not found. Install with: go install sigs.k8s.io/kind@latest")
            return False

    def cluster_exists(self, name: str) -> bool:
        """Check if a Kind cluster with the given name exists."""
        result = subprocess.run(
            ["kind", "get", "clusters"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.returncode == 0 and name in result.stdout

    def load_image(self, image_ref: str, cluster_name: str = "inferx") -> bool:
        """Load a local Docker image into the Kind cluster."""
        logger.info("Loading image '%s' into Kind cluster '%s'...", image_ref, cluster_name)
        try:
            subprocess.run(
                ["kind", "load", "docker-image", image_ref, "--name", cluster_name],
                check=True,
                timeout=300,
            )
            return True
        except subprocess.CalledProcessError as e:
            logger.error("Failed to load image into Kind: %s", e)
            return False

    def delete_cluster(self, name: str = "inferx") -> None:
        """Delete the Kind cluster."""
        try:
            subprocess.run(["kind", "delete", "cluster", "--name", name], check=True, timeout=60)
            logger.info("Kind cluster '%s' deleted.", name)
        except subprocess.CalledProcessError as e:
            logger.warning("Failed to delete Kind cluster: %s", e)

    def write_default_config(self, path: Path) -> Path:
        """Write the default Kind config with GPU support to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_KIND_CONFIG)
        return path
