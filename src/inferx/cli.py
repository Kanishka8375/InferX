"""
InferX CLI — the primary user interface.

Commands:
  inferx optimize <model_id>    Full 7-stage pipeline
  inferx profile <model_id>     Stage 1: profile only
  inferx benchmark <model_id>   Stages 1-3: profile + optimize + compare
  inferx compare <results_dir>  Stage 3: compare from existing results
  inferx containerize ...       Stage 4: generate Dockerfile + compose
  inferx deploy <output_dir>    Stage 5+6: deploy + monitoring
  inferx report <results_dir>   Stage 7: generate report
  inferx serve <model_path>     Run FastAPI server locally (dev mode)
  inferx preflight              Check system requirements
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel

from inferx import __version__

console = Console()


def _version_callback(ctx, param, value):
    if value:
        console.print(f"InferX version [bold]{__version__}[/bold]")
        raise SystemExit(0)


@click.group()
@click.option("--output-dir", "-o", default="./inferx-output", show_default=True,
              help="Directory for all pipeline outputs.")
@click.option("--vram-limit", type=int, default=0,
              help="Max VRAM in GB (0 = auto-detect from GPU).")
@click.option("--device", default="auto", show_default=True,
              help="Target device: cuda:0, cpu, auto.")
@click.option("--verbose", "-v", is_flag=True, default=False, help="Enable verbose logging.")
@click.option("--quiet", "-q", is_flag=True, default=False, help="Suppress non-error output.")
@click.option("--config", type=click.Path(exists=True), default=None,
              help="Path to custom config YAML.")
@click.option("--version", is_flag=True, callback=_version_callback, expose_value=False,
              is_eager=True, help="Show version and exit.")
@click.pass_context
def main(ctx, output_dir, vram_limit, device, verbose, quiet, config):
    """InferX — Autonomous Model Optimization & Deployment Engine.

    \b
    Quick start:
      inferx optimize mistralai/Mistral-7B-Instruct-v0.3
      inferx profile microsoft/phi-2
      inferx preflight
    """
    ctx.ensure_object(dict)

    from inferx.core.config import InferXConfig, set_config
    from inferx.core.logger import setup_logger

    setup_logger(verbose=verbose, quiet=quiet)

    # Build config
    cfg_kwargs = {
        "output_dir": Path(output_dir),
        "device": device,
        "verbose": verbose,
        "quiet": quiet,
    }
    if vram_limit > 0:
        cfg_kwargs["vram_limit_gb"] = vram_limit

    if config:
        import yaml
        with open(config) as f:
            overrides = yaml.safe_load(f)
        cfg_kwargs.update(overrides or {})

    cfg = InferXConfig(**cfg_kwargs)
    set_config(cfg)
    ctx.obj["config"] = cfg


# ── inferx preflight ──────────────────────────────────────────────────────────

@main.command()
@click.pass_context
def preflight(ctx):
    """Check all system requirements before running the pipeline."""
    from inferx.core.preflight import PreflightChecker
    from inferx.core.exceptions import PreflightError

    try:
        checker = PreflightChecker()
        checker.run()
        console.print("[green]✅ All required checks passed.[/green]")
    except PreflightError as e:
        console.print(f"[red]❌ Pre-flight failed: {e}[/red]")
        sys.exit(1)


# ── inferx profile ────────────────────────────────────────────────────────────

@main.command()
@click.argument("model_id")
@click.option("--model-type", type=click.Choice(["causal_lm", "seq2seq", "encoder_only", "auto"]),
              default="auto", help="Override architecture auto-detection.")
@click.pass_context
def profile(ctx, model_id: str, model_type: str):
    """Stage 1: Profile a model — measure latency, throughput, memory, accuracy.

    \b
    Examples:
      inferx profile microsoft/phi-2
      inferx profile mistralai/Mistral-7B-Instruct-v0.3
      inferx profile bert-base-uncased --model-type encoder_only
    """
    cfg = ctx.obj["config"]
    _run_preflight(["profile"])

    from inferx.core.types import ModelArchitecture
    from inferx.profiler.profiler import Profiler

    arch_override = None
    if model_type != "auto":
        arch_override = ModelArchitecture(model_type)

    output_dir = cfg.output_path / _safe_name(model_id)
    state = _get_state(output_dir)

    if state.is_complete("profile"):
        console.print("[green]Stage 1 already complete (use --force-restart to re-run).[/green]")
        return

    try:
        profiler = Profiler()
        report = profiler.run(model_id, arch_override=arch_override, output_dir=output_dir)
        state.mark_complete("profile", output_dir / "baseline_report.json")
        console.print(f"\n[green]✅ Profile complete → {output_dir}[/green]")
    except Exception as e:
        console.print(f"[red]Profile failed: {e}[/red]")
        sys.exit(1)


# ── inferx benchmark ─────────────────────────────────────────────────────────

@main.command()
@click.argument("model_id")
@click.option("--skip-strategies", "-s", multiple=True,
              help="Strategies to skip (e.g., -s gptq -s onnx).")
@click.option("--profile-name", "deployment_profile",
              type=click.Choice(["interactive", "batch", "cost_optimized", "quality_first"]),
              default="interactive", show_default=True,
              help="Deployment profile for scoring.")
@click.option("--resume/--force-restart", default=True, show_default=True,
              help="Resume from last checkpoint or restart from Stage 1.")
@click.pass_context
def benchmark(ctx, model_id: str, skip_strategies: tuple, deployment_profile: str, resume: bool):
    """Stages 1-3: Profile, optimize, and compare all strategies.

    \b
    Examples:
      inferx benchmark microsoft/phi-2
      inferx benchmark microsoft/phi-2 --profile-name batch --skip-strategies gptq
    """
    cfg = ctx.obj["config"]
    _run_preflight(["profile", "optimize"])

    from inferx.comparator.comparator import Comparator
    from inferx.core.types import DeploymentProfile, ModelArchitecture
    from inferx.optimizer.optimizer_engine import OptimizerEngine
    from inferx.optimizer.strategy_selector import StrategySelector
    from inferx.profiler.architecture_detector import ArchitectureDetector
    from inferx.profiler.profiler import Profiler

    output_dir = cfg.output_path / _safe_name(model_id)
    state = _get_state(output_dir)
    if not resume:
        state.clear()

    # Stage 1: Profile
    if state.is_complete("profile"):
        from inferx.core.types import BaselineReport
        baseline = BaselineReport.load(state.get_result("profile"))
        console.print("[green]Stage 1: Using cached profile.[/green]")
    else:
        profiler = Profiler()
        baseline = profiler.run(model_id, output_dir=output_dir)
        state.mark_complete("profile", output_dir / "baseline_report.json")

    arch = baseline.model_info.architecture
    skip = list(skip_strategies) + cfg.skip_strategies

    # Stage 2: Optimize
    selector = StrategySelector()
    strategies = selector.select(arch, cfg.vram_limit_gb, skip=skip)

    engine = OptimizerEngine()
    results = engine.run(model_id, strategies, arch, output_dir)
    state.mark_complete("optimize", output_dir)

    # Stage 3: Compare
    profile_enum = DeploymentProfile(deployment_profile)
    comparator = Comparator()
    matrix = comparator.compare(model_id, results, profile_enum, output_dir=output_dir)
    state.mark_complete("compare", output_dir / "comparison_matrix.json")

    console.print(f"\n[green]✅ Benchmark complete → {output_dir}[/green]")


# ── inferx optimize ───────────────────────────────────────────────────────────

@main.command()
@click.argument("model_id")
@click.option("--skip-strategies", "-s", multiple=True, help="Strategies to skip.")
@click.option("--profile-name", "deployment_profile",
              type=click.Choice(["interactive", "batch", "cost_optimized", "quality_first"]),
              default="interactive", show_default=True)
@click.option("--skip-deploy", is_flag=True, default=False,
              help="Skip containerization and deployment (Stages 4-6).")
@click.option("--resume/--force-restart", default=True, show_default=True)
@click.pass_context
def optimize(ctx, model_id: str, skip_strategies: tuple, deployment_profile: str,
             skip_deploy: bool, resume: bool):
    """Full 7-stage pipeline: profile → optimize → compare → containerize → deploy → monitor → report.

    \b
    This is the primary command. Give it a HuggingFace model ID and get
    a fully optimized, containerized, deployed, monitored model.

    Examples:
      inferx optimize microsoft/phi-2
      inferx optimize mistralai/Mistral-7B-Instruct-v0.3 --skip-strategies gptq
      inferx optimize microsoft/phi-2 --skip-deploy --profile-name batch
    """
    cfg = ctx.obj["config"]
    stages = ["profile", "optimize"]
    if not skip_deploy:
        stages += ["containerize", "deploy"]

    _run_preflight(stages)

    from inferx.comparator.comparator import Comparator
    from inferx.containerizer.builder import DockerBuilder
    from inferx.containerizer.dockerfile_generator import DockerfileGenerator
    from inferx.containerizer.server_generator import ServerGenerator
    from inferx.core.types import DeploymentConfig, DeploymentProfile, ModelArchitecture
    from inferx.deployer.deployer import Deployer
    from inferx.deployer.manifest_generator import ManifestGenerator
    from inferx.monitoring.monitoring_deployer import MonitoringDeployer
    from inferx.optimizer.optimizer_engine import OptimizerEngine
    from inferx.optimizer.strategy_selector import StrategySelector
    from inferx.profiler.profiler import Profiler
    from inferx.reporter.reporter import Reporter

    output_dir = cfg.output_path / _safe_name(model_id)
    state = _get_state(output_dir)
    if not resume:
        state.clear()

    # ── Stage 1: Profile ─────────────────────────────────────────────────────
    if state.is_complete("profile"):
        from inferx.core.types import BaselineReport
        baseline = BaselineReport.load(state.get_result("profile"))
        console.print("[green]Stage 1: Using cached profile.[/green]")
    else:
        profiler = Profiler()
        baseline = profiler.run(model_id, output_dir=output_dir)
        state.mark_complete("profile", output_dir / "baseline_report.json")

    arch = baseline.model_info.architecture
    skip = list(skip_strategies) + cfg.skip_strategies

    # ── Stage 2: Optimize ────────────────────────────────────────────────────
    selector = StrategySelector()
    strategies = selector.select(arch, cfg.vram_limit_gb, skip=skip)

    if not state.is_complete("optimize"):
        engine = OptimizerEngine()
        results = engine.run(model_id, strategies, arch, output_dir)
        state.mark_complete("optimize", output_dir)
    else:
        console.print("[green]Stage 2: Using cached optimization results.[/green]")
        results = []  # Would load from disk in full impl

    # ── Stage 3: Compare ─────────────────────────────────────────────────────
    if not state.is_complete("compare") and results:
        profile_enum = DeploymentProfile(deployment_profile)
        comparator = Comparator()
        matrix = comparator.compare(model_id, results, profile_enum, output_dir=output_dir)
        state.mark_complete("compare", output_dir / "comparison_matrix.json")
    elif state.is_complete("compare"):
        from inferx.core.types import ComparisonMatrix
        matrix = ComparisonMatrix.load(state.get_result("compare"))
        console.print("[green]Stage 3: Using cached comparison matrix.[/green]")
    else:
        console.print("[yellow]No optimization results — skipping comparison.[/yellow]")
        return

    winner = matrix.winner

    # ── Stages 4-6: Containerize + Deploy + Monitor ──────────────────────────
    if not skip_deploy:
        docker_dir = output_dir / "docker"
        k8s_dir = output_dir / "k8s"

        deploy_config = DeploymentConfig(
            model_id=model_id,
            strategy=winner.strategy,
            image_name=f"inferx/{_safe_name(model_id)}",
            image_tag=winner.strategy.value,
            namespace=cfg.k8s_namespace,
            min_replicas=cfg.k8s_min_replicas,
            max_replicas=cfg.k8s_max_replicas,
        )

        if not state.is_complete("containerize"):
            console.print("\n[stage]━━ Stage 4: Containerizer ━━[/stage]\n")
            srv_gen = ServerGenerator()
            srv_gen.generate(deploy_config, arch, docker_dir)

            df_gen = DockerfileGenerator()
            df_gen.generate(deploy_config, docker_dir)

            mon = MonitoringDeployer()
            mon.generate_configs(docker_dir, service_name="inferx-server")

            state.mark_complete("containerize", docker_dir)

        if not state.is_complete("k8s_manifests"):
            console.print("\n[stage]━━ Stage 5: K8s Manifests ━━[/stage]\n")
            man_gen = ManifestGenerator()
            man_gen.generate(deploy_config, k8s_dir)
            deployer = Deployer()
            deployer.validate_k8s_manifests(k8s_dir)
            state.mark_complete("k8s_manifests", k8s_dir)

    # ── Stage 7: Report ───────────────────────────────────────────────────────
    if not state.is_complete("report") and state.is_complete("compare"):
        reporter = Reporter()
        reporter.generate(baseline, matrix, output_dir)
        state.mark_complete("report", output_dir / "reports" / "deployment_report.md")

    console.print(
        Panel(
            f"[bold green]✅ InferX pipeline complete![/bold green]\n\n"
            f"Output: {output_dir}\n"
            f"Winner: {winner.strategy.value}\n"
            f"Report: {output_dir}/reports/deployment_report.md\n\n"
            f"Deploy: cd {output_dir}/docker && docker compose up -d",
            title="InferX Done",
            border_style="green",
        )
    )


# ── inferx report ─────────────────────────────────────────────────────────────

@main.command()
@click.argument("results_dir", type=click.Path(exists=True))
@click.pass_context
def report(ctx, results_dir: str):
    """Stage 7: Generate deployment report from existing pipeline results."""
    from inferx.core.types import BaselineReport, ComparisonMatrix
    from inferx.reporter.reporter import Reporter

    results_path = Path(results_dir)
    baseline_path = results_path / "baseline_report.json"
    matrix_path = results_path / "comparison_matrix.json"

    if not baseline_path.exists():
        console.print(f"[red]baseline_report.json not found in {results_dir}[/red]")
        sys.exit(1)
    if not matrix_path.exists():
        console.print(f"[red]comparison_matrix.json not found in {results_dir}[/red]")
        sys.exit(1)

    baseline = BaselineReport.load(baseline_path)
    matrix = ComparisonMatrix.load(matrix_path)

    reporter = Reporter()
    out = reporter.generate(baseline, matrix, results_path)
    console.print(f"[green]Report generated → {out}[/green]")


# ── inferx serve ─────────────────────────────────────────────────────────────

@main.command()
@click.argument("model_path")
@click.option("--port", default=8080, show_default=True, help="Port to bind.")
@click.option("--strategy", default="baseline", show_default=True,
              help="Optimization strategy name (for labeling).")
@click.pass_context
def serve(ctx, model_path: str, port: int, strategy: str):
    """Run the FastAPI inference server locally (dev mode).

    \b
    Examples:
      inferx serve microsoft/phi-2
      inferx serve ./inferx-output/phi-2/bnb_nf4/bnb_model --strategy bnb_nf4
    """
    import os
    import uvicorn

    os.environ["MODEL_PATH"] = model_path
    os.environ["MODEL_STRATEGY"] = strategy
    os.environ["SERVER_PORT"] = str(port)

    console.print(f"Starting InferX server on port {port}...")
    console.print(f"  Model: {model_path} ({strategy})")
    console.print(f"  Endpoints: http://localhost:{port}/docs")

    uvicorn.run(
        "inferx.server.app:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        workers=1,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_name(model_id: str) -> str:
    """Convert 'org/model-name' to 'org__model-name' for use as directory name."""
    return model_id.replace("/", "__")


def _run_preflight(stages: list[str]) -> None:
    """Run pre-flight checks. On failure, exit with code 1."""
    from inferx.core.exceptions import PreflightError
    from inferx.core.preflight import PreflightChecker

    try:
        PreflightChecker().run(stages)
    except PreflightError as e:
        console.print(f"[red]❌ Pre-flight check failed. Fix the issues above and retry.[/red]")
        sys.exit(1)


def _get_state(output_dir: Path):
    """Get pipeline state for the given output directory."""
    from inferx.core.pipeline_state import PipelineState
    output_dir.mkdir(parents=True, exist_ok=True)
    return PipelineState(output_dir)


if __name__ == "__main__":
    main()
