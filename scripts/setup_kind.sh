#!/usr/bin/env bash
# Setup Kind cluster with GPU support for InferX local K8s deployment
#
# Prerequisites:
#   - Docker with NVIDIA container toolkit configured
#   - kubectl installed
#   - Go installed (for kind binary installation)
#
# See docs/k8s-gpu-setup.md for full setup guide.

set -e

CLUSTER_NAME="${CLUSTER_NAME:-inferx}"

echo "Setting up Kind cluster: $CLUSTER_NAME"

# Install kind if not present
if ! command -v kind &> /dev/null; then
    echo "Installing kind..."
    go install sigs.k8s.io/kind@latest
fi

# Create Kind config with GPU support
cat > /tmp/kind-config.yaml << EOF
apiVersion: kind.x-k8s.io/v1alpha4
kind: Cluster
nodes:
  - role: control-plane
    extraMounts:
      - hostPath: /dev/dri
        containerPath: /dev/dri
EOF

# Create cluster
if kind get clusters | grep -q "$CLUSTER_NAME"; then
    echo "Cluster '$CLUSTER_NAME' already exists."
else
    kind create cluster --name "$CLUSTER_NAME" --config /tmp/kind-config.yaml
fi

# Configure kubectl
kind export kubeconfig --name "$CLUSTER_NAME"

# Install NVIDIA device plugin
echo "Installing NVIDIA device plugin..."
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.14.5/nvidia-device-plugin.yml

# Install metrics-server (for CPU-based HPA)
echo "Installing metrics-server..."
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml

echo ""
echo "Kind cluster '$CLUSTER_NAME' is ready!"
echo "To load an InferX image: kind load docker-image inferx/phi-2:bnb_nf4 --name $CLUSTER_NAME"
echo "To apply manifests: kubectl apply -f inferx-output/.../k8s/"
