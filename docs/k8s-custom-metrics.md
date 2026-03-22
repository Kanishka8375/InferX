# Custom Latency-Based HPA with Prometheus Adapter

This guide explains how to enable latency-based HPA scaling (the commented-out section in `k8s/hpa.yaml`).

## Why CPU Scaling Isn't Enough

For GPU inference, CPU utilization is typically < 20% even under full load.
The CPU is barely used — the GPU does all the work. CPU-based HPA will never trigger scaling.

The ideal metric is **p95 request latency**: when latency exceeds 200ms, add a replica.

## Prerequisites

- Prometheus deployed in your cluster (included in InferX Docker Compose)
- prometheus-adapter: translates PromQL queries to K8s custom metrics API

## Setup prometheus-adapter

```bash
# Add prometheus-community Helm repo
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts

# Install prometheus-adapter
helm install prometheus-adapter prometheus-community/prometheus-adapter \
  --namespace monitoring \
  --create-namespace \
  --set prometheus.url=http://prometheus.monitoring.svc.cluster.local \
  --set prometheus.port=9090
```

## Configure Custom Metric Mapping

Create a ConfigMap that maps the PromQL query to a K8s custom metric:

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: prometheus-adapter-config
  namespace: monitoring
data:
  config.yaml: |
    rules:
      - seriesQuery: 'inferx_request_duration_seconds_bucket{job="inferx-server"}'
        resources:
          overrides:
            namespace: {resource: namespace}
            pod: {resource: pod}
        name:
          matches: "inferx_request_duration_seconds_bucket"
          as: "inferx_request_duration_seconds_p95"
        metricsQuery: |
          histogram_quantile(0.95,
            sum(rate(inferx_request_duration_seconds_bucket{<<.LabelMatchers>>}[2m]))
            by (le, <<.GroupBy>>)
          )
```

## Enable in HPA

Uncomment the custom metric section in `k8s/hpa.yaml`:

```yaml
metrics:
  - type: Pods
    pods:
      metric:
        name: inferx_request_duration_seconds_p95
      target:
        type: AverageValue
        averageValue: "200m"   # 200ms = 0.2 seconds in SI units
```

## Verify

```bash
# Check custom metrics are available
kubectl get --raw /apis/custom.metrics.k8s.io/v1beta1 | jq .

# Should show inferx_request_duration_seconds_p95 in the list
```
