"""Tests for Kubernetes manifest generation."""

import subprocess
from pathlib import Path

import pytest

from inferx.deployer.manifest_generator import ManifestGenerator


@pytest.fixture
def generator():
    return ManifestGenerator()


def test_generates_all_manifest_files(generator, dummy_deploy_config, tmp_path):
    manifests = generator.generate(dummy_deploy_config, tmp_path)
    expected = {"deployment.yaml", "service.yaml", "hpa.yaml", "configmap.yaml", "pdb.yaml", "ingress.yaml"}
    assert expected == set(manifests.keys())


def test_all_manifest_files_exist(generator, dummy_deploy_config, tmp_path):
    manifests = generator.generate(dummy_deploy_config, tmp_path)
    for name, path in manifests.items():
        assert path.exists(), f"{name} was not created"


def test_deployment_yaml_has_gpu_resource(generator, dummy_deploy_config, tmp_path):
    manifests = generator.generate(dummy_deploy_config, tmp_path)
    content = manifests["deployment.yaml"].read_text()
    assert "nvidia.com/gpu" in content


def test_deployment_yaml_has_probes(generator, dummy_deploy_config, tmp_path):
    manifests = generator.generate(dummy_deploy_config, tmp_path)
    content = manifests["deployment.yaml"].read_text()
    assert "livenessProbe" in content
    assert "readinessProbe" in content


def test_hpa_has_cpu_metric(generator, dummy_deploy_config, tmp_path):
    manifests = generator.generate(dummy_deploy_config, tmp_path)
    content = manifests["hpa.yaml"].read_text()
    assert "cpu" in content.lower()


def test_hpa_has_custom_metric_commented(generator, dummy_deploy_config, tmp_path):
    """Custom latency-based HPA should be present but commented out."""
    manifests = generator.generate(dummy_deploy_config, tmp_path)
    content = manifests["hpa.yaml"].read_text()
    assert "prometheus-adapter" in content or "latency" in content.lower()
    # Should be commented out
    assert "#" in content


def test_pdb_min_available(generator, dummy_deploy_config, tmp_path):
    manifests = generator.generate(dummy_deploy_config, tmp_path)
    content = manifests["pdb.yaml"].read_text()
    assert "minAvailable: 1" in content


def test_ingress_commented_out(generator, dummy_deploy_config, tmp_path):
    """Ingress should be commented out by default."""
    manifests = generator.generate(dummy_deploy_config, tmp_path)
    content = manifests["ingress.yaml"].read_text()
    # Entire content should be commented (each line starts with #)
    non_empty_lines = [l.strip() for l in content.strip().splitlines() if l.strip()]
    for line in non_empty_lines:
        assert line.startswith("#"), f"Ingress line not commented: {line}"


@pytest.mark.skipif(
    __import__("shutil").which("kubectl") is None,
    reason="kubectl not available",
)
def test_manifests_pass_kubectl_dry_run(generator, dummy_deploy_config, tmp_path):
    """K8s manifests should pass kubectl --dry-run=client validation."""
    manifests = generator.generate(dummy_deploy_config, tmp_path)

    for name, path in manifests.items():
        if name == "ingress.yaml":
            continue  # Ingress is commented out
        result = subprocess.run(
            ["kubectl", "apply", "--dry-run=client", "-f", str(path)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, f"{name} failed dry-run: {result.stderr}"
