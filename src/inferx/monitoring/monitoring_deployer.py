"""
Monitoring deployer — deploys Prometheus + Grafana via Docker Compose.
Monitoring config is generated first, then included in the compose file.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from inferx.core.logger import get_logger
from inferx.monitoring.grafana_dashboard import GrafanaDashboardGenerator
from inferx.monitoring.prometheus_config import PrometheusConfigGenerator

logger = get_logger("monitoring_deployer")


class MonitoringDeployer:
    """Generates and deploys Prometheus + Grafana monitoring stack."""

    def __init__(self) -> None:
        self.prometheus_gen = PrometheusConfigGenerator()
        self.grafana_gen = GrafanaDashboardGenerator()

    def generate_configs(
        self,
        output_dir: Path,
        service_name: str = "inferx-server",
        port: int = 8080,
    ) -> Path:
        """
        Generate all monitoring configuration files.

        Args:
            output_dir: Root output directory.
            service_name: Name of the inference service (for Prometheus target).
            port: Port the inference server listens on.

        Returns:
            Path to monitoring/ directory.
        """
        self.prometheus_gen.generate(output_dir, service_name=service_name, port=port)
        self.grafana_gen.generate(output_dir)

        monitoring_dir = output_dir / "monitoring"
        logger.info("Monitoring configs generated → %s", monitoring_dir)
        return monitoring_dir

    def is_stack_running(self, compose_dir: Path) -> bool:
        """Check if Prometheus and Grafana containers are running."""
        result = subprocess.run(
            ["docker", "compose", "ps", "--services", "--filter", "status=running"],
            cwd=str(compose_dir),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if result.returncode != 0:
            return False
        running = result.stdout.strip().split("\n")
        return "prometheus" in running and "grafana" in running

    def print_access_info(self, grafana_port: int = 3000, prometheus_port: int = 9090) -> None:
        """Print access URLs for the monitoring stack."""
        from inferx.core.logger import console
        console.print(f"\n[bold green]Monitoring Stack Running![/bold green]")
        console.print(f"  Grafana:    http://localhost:{grafana_port}  (admin / inferx)")
        console.print(f"  Prometheus: http://localhost:{prometheus_port}")
        console.print(f"  Dashboard:  http://localhost:{grafana_port}/d/inferx-dashboard\n")
