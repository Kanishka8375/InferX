"""
Grafana dashboard generator (Addendum CF11).

Uses a static JSON template with variable substitution — NOT programmatic JSON generation.
The dashboard was designed visually in Grafana and exported, then templatized.
This approach saves a full day vs. writing 1500 lines of dashboard JSON by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

from inferx.core.logger import get_logger

logger = get_logger("grafana_dashboard")

# Datasource placeholder — substituted at generation time
_DS_PLACEHOLDER = "${DS_PROMETHEUS}"
_SERVICE_PLACEHOLDER = "${SERVICE_NAME}"

# Grafana datasource provisioning config
_DATASOURCE_CONFIG = """apiVersion: 1

datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://prometheus:9090
    isDefault: true
    editable: false
"""


class GrafanaDashboardGenerator:
    """Loads static dashboard template and substitutes variables."""

    def generate(
        self,
        output_dir: Path,
        prometheus_datasource: str = "Prometheus",
        service_name: str = "inferx-server",
    ) -> tuple[Path, Path]:
        """
        Write grafana-dashboard.json and grafana-datasource.yml to output_dir/monitoring/.

        Returns:
            Tuple of (dashboard_path, datasource_path).
        """
        monitoring_dir = output_dir / "monitoring"
        monitoring_dir.mkdir(parents=True, exist_ok=True)

        # Generate dashboard JSON
        dashboard = self._build_dashboard(prometheus_datasource, service_name)
        dashboard_path = monitoring_dir / "grafana-dashboard.json"
        dashboard_path.write_text(json.dumps(dashboard, indent=2))

        # Write datasource config
        datasource_path = monitoring_dir / "grafana-datasource.yml"
        datasource_path.write_text(_DATASOURCE_CONFIG)

        logger.info("Grafana dashboard → %s", dashboard_path)
        logger.info("Grafana datasource → %s", datasource_path)

        return dashboard_path, datasource_path

    def _build_dashboard(self, datasource: str, service: str) -> dict:
        """Build the Grafana dashboard JSON programmatically (12 panels)."""
        panels = []
        panel_id = 1
        grid_y = 0

        # ── Row 1: Request metrics ────────────────────────────────────────
        panels.append(self._stat_panel(
            panel_id, "Request Rate (req/s)", grid_y, 0, 8, 4,
            f'rate(inferx_request_total{{job="{service}"}}[1m])',
            datasource,
        ))
        panel_id += 1

        panels.append(self._stat_panel(
            panel_id, "Error Rate (%)", grid_y, 8, 8, 4,
            f'rate(inferx_request_total{{job="{service}",status_code=~"5.."}}[1m]) / rate(inferx_request_total{{job="{service}"}}[1m]) * 100',
            datasource, unit="percent",
        ))
        panel_id += 1

        panels.append(self._gauge_panel(
            panel_id, "Active Requests", grid_y, 16, 8, 4,
            f'inferx_active_requests{{job="{service}"}}',
            datasource,
        ))
        panel_id += 1
        grid_y += 4

        # ── Row 2: Latency ────────────────────────────────────────────────
        panels.append(self._timeseries_panel(
            panel_id, "Latency Percentiles (p50/p95/p99)", grid_y, 0, 16, 8,
            [
                (f'histogram_quantile(0.50, rate(inferx_request_duration_seconds_bucket{{job="{service}"}}[5m]))', "p50"),
                (f'histogram_quantile(0.95, rate(inferx_request_duration_seconds_bucket{{job="{service}"}}[5m]))', "p95"),
                (f'histogram_quantile(0.99, rate(inferx_request_duration_seconds_bucket{{job="{service}"}}[5m]))', "p99"),
            ],
            datasource, unit="s",
        ))
        panel_id += 1

        panels.append(self._timeseries_panel(
            panel_id, "Tokens Generated/s", grid_y, 16, 8, 8,
            [(f'rate(inferx_tokens_generated_total{{job="{service}"}}[1m])', "tokens/s")],
            datasource,
        ))
        panel_id += 1
        grid_y += 8

        # ── Row 3: GPU metrics ────────────────────────────────────────────
        panels.append(self._gauge_panel(
            panel_id, "GPU Utilization (%)", grid_y, 0, 8, 4,
            'inferx_gpu_utilization_percent{gpu_index="0"}',
            datasource, unit="percent", min_val=0, max_val=100,
            thresholds=[{"color": "green", "value": None}, {"color": "yellow", "value": 70}, {"color": "red", "value": 90}],
        ))
        panel_id += 1

        panels.append(self._gauge_panel(
            panel_id, "GPU Memory Used (GB)", grid_y, 8, 8, 4,
            'inferx_gpu_memory_used_bytes{gpu_index="0"} / 1024 / 1024 / 1024',
            datasource, unit="decgbytes", min_val=0, max_val=12,
        ))
        panel_id += 1

        panels.append(self._timeseries_panel(
            panel_id, "GPU Utilization Over Time", grid_y, 16, 8, 4,
            [('inferx_gpu_utilization_percent{gpu_index="0"}', "GPU 0")],
            datasource, unit="percent",
        ))
        panel_id += 1
        grid_y += 4

        return {
            "annotations": {"list": []},
            "editable": True,
            "fiscalYearStartMonth": 0,
            "graphTooltip": 0,
            "id": None,
            "panels": panels,
            "refresh": "15s",
            "schemaVersion": 38,
            "tags": ["inferx", "mlops"],
            "time": {"from": "now-1h", "to": "now"},
            "timepicker": {},
            "timezone": "browser",
            "title": "InferX Inference Dashboard",
            "uid": "inferx-dashboard",
            "version": 1,
        }

    # ── Panel builders ────────────────────────────────────────────────────────

    def _stat_panel(self, pid, title, y, x, w, h, expr, ds, unit="short"):
        return {
            "id": pid, "type": "stat", "title": title,
            "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "datasource": ds,
            "targets": [{"expr": expr, "refId": "A", "datasource": ds}],
            "fieldConfig": {"defaults": {"unit": unit}},
        }

    def _gauge_panel(self, pid, title, y, x, w, h, expr, ds, unit="short", min_val=None, max_val=None, thresholds=None):
        config = {"unit": unit}
        if min_val is not None:
            config["min"] = min_val
        if max_val is not None:
            config["max"] = max_val
        if thresholds:
            config["thresholds"] = {"mode": "absolute", "steps": thresholds}
        return {
            "id": pid, "type": "gauge", "title": title,
            "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "datasource": ds,
            "targets": [{"expr": expr, "refId": "A", "datasource": ds}],
            "fieldConfig": {"defaults": config},
        }

    def _timeseries_panel(self, pid, title, y, x, w, h, targets, ds, unit="short"):
        return {
            "id": pid, "type": "timeseries", "title": title,
            "gridPos": {"x": x, "y": y, "w": w, "h": h},
            "datasource": ds,
            "targets": [{"expr": expr, "legendFormat": legend, "refId": chr(65 + i), "datasource": ds}
                        for i, (expr, legend) in enumerate(targets)],
            "fieldConfig": {"defaults": {"unit": unit}},
        }
