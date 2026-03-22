"""Tests for Dockerfile generation (golden file approach)."""

import pytest

from inferx.containerizer.dockerfile_generator import DockerfileGenerator
from inferx.core.types import DeploymentConfig, OptimizationStrategy


@pytest.fixture
def generator():
    return DockerfileGenerator()


def test_generates_dockerfile(generator, dummy_deploy_config, tmp_path):
    path = generator.generate(dummy_deploy_config, tmp_path)
    assert path.exists()
    assert path.name == "Dockerfile"


def test_generates_compose(generator, dummy_deploy_config, tmp_path):
    generator.generate(dummy_deploy_config, tmp_path)
    assert (tmp_path / "docker-compose.yml").exists()


def test_dockerfile_has_multistage(generator, dummy_deploy_config, tmp_path):
    path = generator.generate(dummy_deploy_config, tmp_path)
    content = path.read_text()
    assert "AS builder" in content
    assert "AS runtime" in content


def test_dockerfile_uses_non_root_user(generator, dummy_deploy_config, tmp_path):
    path = generator.generate(dummy_deploy_config, tmp_path)
    content = path.read_text()
    assert "USER inferx" in content


def test_dockerfile_has_healthcheck(generator, dummy_deploy_config, tmp_path):
    path = generator.generate(dummy_deploy_config, tmp_path)
    content = path.read_text()
    assert "HEALTHCHECK" in content


def test_dockerfile_model_is_volume_not_baked_in(generator, dummy_deploy_config, tmp_path):
    """Model weights must NOT be COPY'd into the image — volume mount only."""
    path = generator.generate(dummy_deploy_config, tmp_path)
    content = path.read_text()
    # The COPY of model weights should not appear in the Dockerfile
    assert "COPY model" not in content.lower()
    assert "COPY weights" not in content.lower()
    # But the volume mount env var should be present
    assert "MODEL_PATH=" in content


def test_bnb_dockerfile_includes_bitsandbytes(generator, tmp_path):
    config = DeploymentConfig(
        model_id="test/model",
        strategy=OptimizationStrategy.BNB_NF4,
        image_name="test", image_tag="latest",
    )
    path = generator.generate(config, tmp_path)
    content = path.read_text()
    assert "bitsandbytes" in content


def test_compose_has_gpu_runtime(generator, dummy_deploy_config, tmp_path):
    generator.generate(dummy_deploy_config, tmp_path)
    compose = (tmp_path / "docker-compose.yml").read_text()
    assert "nvidia" in compose
    assert "gpu" in compose


def test_compose_has_prometheus(generator, dummy_deploy_config, tmp_path):
    generator.generate(dummy_deploy_config, tmp_path)
    compose = (tmp_path / "docker-compose.yml").read_text()
    assert "prometheus" in compose
    assert "grafana" in compose
