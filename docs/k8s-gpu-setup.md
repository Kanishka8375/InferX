# Kubernetes + GPU Setup Guide

This guide covers setting up a local Kind cluster with GPU support for InferX.

> **Note:** For most development and demo purposes, Docker Compose is recommended
> (see the main README). GPU passthrough in Kind is complex and environment-specific.
> Use this guide if you specifically need a local K8s environment.

## Prerequisites

- Ubuntu 22.04 (recommended)
- NVIDIA RTX GPU with recent driver (≥ 535)
- Docker with NVIDIA Container Toolkit configured
- kubectl installed
- Go 1.21+ (for Kind installation)

## Step 1: Configure NVIDIA Container Toolkit

```bash
# Install NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit

# Configure Docker to use NVIDIA runtime as default
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Verify
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

## Step 2: Create Kind Cluster with GPU Support

```bash
bash scripts/setup_kind.sh
```

Or manually:

```bash
# Install Kind
go install sigs.k8s.io/kind@latest

# Create cluster config
cat > kind-config.yaml << EOF
apiVersion: kind.x-k8s.io/v1alpha4
kind: Cluster
nodes:
  - role: control-plane
    extraMounts:
      - hostPath: /dev/dri
        containerPath: /dev/dri
EOF

kind create cluster --name inferx --config kind-config.yaml
```

## Step 3: Install NVIDIA Device Plugin

```bash
kubectl apply -f https://raw.githubusercontent.com/NVIDIA/k8s-device-plugin/v0.14.5/nvidia-device-plugin.yml

# Verify GPU is available to the cluster
kubectl get nodes -o json | jq '.items[].status.allocatable["nvidia.com/gpu"]'
```

## Step 4: Deploy InferX

```bash
# Load the locally built image into Kind
kind load docker-image inferx/phi-2:bnb_nf4 --name inferx

# Create namespace
kubectl create namespace inferx

# Apply manifests
kubectl apply -f inferx-output/microsoft__phi-2/k8s/

# Check deployment
kubectl rollout status deployment/inferx-bnb_nf4 -n inferx

# Port-forward for local access
kubectl port-forward svc/inferx-bnb_nf4 8080:80 -n inferx
```

## Troubleshooting

**GPU not visible in cluster:**
```bash
# Check device plugin is running
kubectl get pods -n kube-system | grep nvidia
# Should show: nvidia-device-plugin-xxxxx   1/1   Running
```

**Pod stuck in Pending:**
```bash
kubectl describe pod <pod-name> -n inferx
# Look for: "Insufficient nvidia.com/gpu"
```

**CUDA version mismatch:**
Ensure the CUDA base image in the Dockerfile matches your driver version.
Run `nvidia-smi` to check your driver's CUDA version.
