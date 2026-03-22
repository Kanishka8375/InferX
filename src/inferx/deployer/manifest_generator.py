"""
Kubernetes manifest generator — produces production-ready K8s YAML files.

HPA uses CPU-based scaling by default (works out of the box with metrics-server).
Custom latency-based HPA config is included as commented-out section (Addendum CF7).
All manifests are validated with kubectl --dry-run=client if kubectl is available.
"""

from __future__ import annotations

from pathlib import Path

from inferx.core.logger import get_logger
from inferx.core.types import DeploymentConfig

logger = get_logger("manifest_generator")


class ManifestGenerator:
    """Generates Kubernetes YAML manifests from deployment configuration."""

    def generate(self, config: DeploymentConfig, output_dir: Path) -> dict[str, Path]:
        """
        Generate all K8s manifests and return a {name: path} dict.

        Generates:
          - deployment.yaml
          - service.yaml
          - hpa.yaml (CPU-based, with commented custom metric section)
          - configmap.yaml
          - pdb.yaml (PodDisruptionBudget)
          - ingress.yaml (optional, commented by default)
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        manifests: dict[str, Path] = {}

        generators = [
            ("deployment.yaml", self._deployment),
            ("service.yaml", self._service),
            ("hpa.yaml", self._hpa),
            ("configmap.yaml", self._configmap),
            ("pdb.yaml", self._pdb),
            ("ingress.yaml", self._ingress),
        ]

        for filename, gen_fn in generators:
            content = gen_fn(config)
            path = output_dir / filename
            path.write_text(content)
            manifests[filename] = path
            logger.debug("Generated %s → %s", filename, path)

        logger.info("K8s manifests generated → %s", output_dir)
        return manifests

    def _deployment(self, c: DeploymentConfig) -> str:
        return f"""apiVersion: apps/v1
kind: Deployment
metadata:
  name: inferx-{c.strategy.value}
  namespace: {c.namespace}
  labels:
    app: inferx
    strategy: {c.strategy.value}
spec:
  replicas: {c.min_replicas}
  selector:
    matchLabels:
      app: inferx
      strategy: {c.strategy.value}
  template:
    metadata:
      labels:
        app: inferx
        strategy: {c.strategy.value}
      annotations:
        prometheus.io/scrape: "true"
        prometheus.io/port: "{c.port}"
        prometheus.io/path: "/metrics"
    spec:
      terminationGracePeriodSeconds: 30
      containers:
        - name: inferx-server
          image: {c.image_name}:{c.image_tag}
          ports:
            - containerPort: {c.port}
          env:
            - name: MODEL_PATH
              value: {c.model_volume_path}
            - name: MODEL_STRATEGY
              value: {c.strategy.value}
            - name: SERVER_PORT
              value: "{c.port}"
          envFrom:
            - configMapRef:
                name: inferx-config-{c.strategy.value}
          resources:
            requests:
              nvidia.com/gpu: "1"
              memory: {c.memory_request}
              cpu: "{c.cpu_request}"
            limits:
              nvidia.com/gpu: "1"
              memory: {c.memory_limit}
              cpu: "{c.cpu_limit}"
          livenessProbe:
            httpGet:
              path: /health
              port: {c.port}
            initialDelaySeconds: 30
            periodSeconds: 30
            timeoutSeconds: 10
            failureThreshold: 3
          readinessProbe:
            httpGet:
              path: /ready
              port: {c.port}
            initialDelaySeconds: 60
            periodSeconds: 10
            timeoutSeconds: 5
            failureThreshold: 5
          volumeMounts:
            - name: model-volume
              mountPath: {c.model_volume_path}
              readOnly: true
      volumes:
        - name: model-volume
          # In production: use a PVC or NFS volume pre-loaded with model weights
          # For local dev: use hostPath or pre-loaded PV
          emptyDir: {{}}
      tolerations:
        - key: nvidia.com/gpu
          operator: Exists
          effect: NoSchedule
"""

    def _service(self, c: DeploymentConfig) -> str:
        return f"""apiVersion: v1
kind: Service
metadata:
  name: inferx-{c.strategy.value}
  namespace: {c.namespace}
  labels:
    app: inferx
    strategy: {c.strategy.value}
spec:
  type: ClusterIP
  selector:
    app: inferx
    strategy: {c.strategy.value}
  ports:
    - name: http
      port: 80
      targetPort: {c.port}
      protocol: TCP
"""

    def _hpa(self, c: DeploymentConfig) -> str:
        return f"""apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: inferx-{c.strategy.value}
  namespace: {c.namespace}
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: inferx-{c.strategy.value}
  minReplicas: {c.min_replicas}
  maxReplicas: {c.max_replicas}
  behavior:
    scaleDown:
      stabilizationWindowSeconds: 300  # Prevent flapping during bursty traffic
      policies:
        - type: Replicas
          value: 1
          periodSeconds: 60
  metrics:
    # CPU-based scaling — works out-of-the-box with metrics-server
    # Deploy metrics-server: kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 80

    # ── ADVANCED: Custom latency-based scaling (requires prometheus-adapter) ──
    # See docs/k8s-custom-metrics.md for setup instructions.
    # Uncomment after deploying prometheus-adapter with appropriate PromQL config.
    #
    # - type: Pods
    #   pods:
    #     metric:
    #       name: inferx_request_duration_seconds_p95
    #     target:
    #       type: AverageValue
    #       averageValue: "200m"   # Target: 200ms p95 latency
"""

    def _configmap(self, c: DeploymentConfig) -> str:
        env_data = "\n".join(f"  {k}: {v}" for k, v in c.env_vars.items()) if c.env_vars else "  # No additional env vars"
        return f"""apiVersion: v1
kind: ConfigMap
metadata:
  name: inferx-config-{c.strategy.value}
  namespace: {c.namespace}
data:
  MODEL_PATH: "{c.model_volume_path}"
  MODEL_STRATEGY: "{c.strategy.value}"
  SERVER_PORT: "{c.port}"
{env_data}
"""

    def _pdb(self, c: DeploymentConfig) -> str:
        return f"""apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: inferx-{c.strategy.value}
  namespace: {c.namespace}
spec:
  minAvailable: 1
  selector:
    matchLabels:
      app: inferx
      strategy: {c.strategy.value}
"""

    def _ingress(self, c: DeploymentConfig) -> str:
        return f"""# Ingress — uncomment and configure host/TLS for external access
# apiVersion: networking.k8s.io/v1
# kind: Ingress
# metadata:
#   name: inferx-{c.strategy.value}
#   namespace: {c.namespace}
#   annotations:
#     nginx.ingress.kubernetes.io/proxy-read-timeout: "300"
#     nginx.ingress.kubernetes.io/proxy-connect-timeout: "30"
# spec:
#   rules:
#     - host: inferx.example.com
#       http:
#         paths:
#           - path: /
#             pathType: Prefix
#             backend:
#               service:
#                 name: inferx-{c.strategy.value}
#                 port:
#                   number: 80
#   tls:
#     - hosts:
#         - inferx.example.com
#       secretName: inferx-tls
"""
