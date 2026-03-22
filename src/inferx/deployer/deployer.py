"""
Deployer — Stage 5 of the InferX pipeline.

Primary deployment target: Docker Compose (GPU passthrough works reliably).
K8s manifests are generated as artifacts and validated with dry-run.

See docs/k8s-gpu-setup.md for Kind cluster GPU setup instructions.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

from inferx.core.exceptions import DeploymentError
from inferx.core.logger import get_logger
from inferx.core.types import DeploymentConfig

logger = get_logger("deployer")


class Deployer:
    """Deploys InferX inference server via Docker Compose."""

    def deploy_compose(self, compose_dir: Path, wait_healthy: bool = True) -> bool:
        """
        Run docker compose up -d and wait for health check to pass.

        Args:
            compose_dir: Directory containing docker-compose.yml.
            wait_healthy: If True, poll /health until ready (up to 3 min).

        Returns:
            True if deployment is healthy.
        """
        logger.info("Deploying with Docker Compose from %s...", compose_dir)

        cmd = ["docker", "compose", "up", "-d", "--build"]
        try:
            result = subprocess.run(
                cmd,
                cwd=str(compose_dir),
                check=True,
                timeout=600,
            )
        except subprocess.CalledProcessError as e:
            raise DeploymentError(f"docker compose up failed: {e}") from e

        if wait_healthy:
            return self._wait_for_health(compose_dir)
        return True

    def stop_compose(self, compose_dir: Path) -> None:
        """Stop the Docker Compose deployment."""
        try:
            subprocess.run(
                ["docker", "compose", "down"],
                cwd=str(compose_dir),
                check=True,
                timeout=60,
            )
            logger.info("Deployment stopped.")
        except subprocess.CalledProcessError as e:
            logger.warning("docker compose down failed: %s", e)

    def validate_k8s_manifests(self, manifests_dir: Path) -> bool:
        """
        Validate K8s manifests with kubectl --dry-run=client.
        Requires kubectl to be installed (non-fatal if not).

        Returns:
            True if all manifests are valid (or kubectl not available).
        """
        try:
            result = subprocess.run(
                ["kubectl", "version", "--client"],
                capture_output=True, timeout=10,
            )
            if result.returncode != 0:
                logger.debug("kubectl not available — skipping manifest validation.")
                return True
        except FileNotFoundError:
            logger.debug("kubectl not found — skipping manifest validation.")
            return True

        all_valid = True
        for yaml_file in sorted(manifests_dir.glob("*.yaml")):
            if yaml_file.name.startswith("ingress"):
                continue  # Ingress is commented out
            try:
                result = subprocess.run(
                    ["kubectl", "apply", "--dry-run=client", "-f", str(yaml_file)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if result.returncode == 0:
                    logger.debug("✅ %s — valid", yaml_file.name)
                else:
                    logger.warning("❌ %s — validation failed: %s", yaml_file.name, result.stderr[:200])
                    all_valid = False
            except Exception as e:
                logger.warning("Cannot validate %s: %s", yaml_file.name, e)

        if all_valid:
            logger.info("✅ All K8s manifests passed dry-run validation.")
        else:
            logger.warning("⚠️  Some K8s manifests failed dry-run validation.")

        return all_valid

    def _wait_for_health(self, compose_dir: Path, timeout_s: int = 180, port: int = 8080) -> bool:
        """Poll /health endpoint until it returns 200 or timeout."""
        import urllib.request
        import urllib.error

        url = f"http://localhost:{port}/health"
        logger.info("Waiting for server to be healthy at %s (up to %ds)...", url, timeout_s)

        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(url, timeout=5) as resp:
                    if resp.status == 200:
                        logger.info("[success]Server is healthy! ✅[/success]")
                        return True
            except Exception:
                pass
            time.sleep(5)

        logger.error("Server did not become healthy within %ds.", timeout_s)
        return False
