"""ForgeML CLI entrypoint."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Annotated

import typer

from forgeml import __version__
from forgeml.config import load_config

app = typer.Typer(
    name="forgeml",
    help="ForgeML: Guided Local MLOps Platform CLI.",
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """Print the installed ForgeML version."""
    typer.echo(f"forgeml {__version__}")


@app.command("list-adapters")
def list_adapters_cmd() -> None:
    """List all registered ForgeML trainer adapters."""
    from forgeml.trainers.registry import list_adapters

    for name in list_adapters():
        typer.echo(name)


@app.command("inspect-prod")
def inspect_prod(
    model_id: Annotated[
        str | None,
        typer.Argument(help="Optional logical model_id to inspect in prod/."),
    ] = None,
    prod_dir: Annotated[
        Path,
        typer.Option("--prod-dir", help="Production bundles root directory."),
    ] = Path("prod"),
) -> None:
    """Inspect promoted production model bundles under prod/."""
    import json

    if model_id:
        manifest_path = prod_dir / model_id / "bundle_manifest.json"
        if not manifest_path.exists():
            typer.echo(f"No promoted model found for '{model_id}' in {prod_dir}.")
            raise typer.Exit(code=1)
        typer.echo(manifest_path.read_text(encoding="utf-8"))
        return

    registry_path = prod_dir / "registry.json"
    if not registry_path.exists():
        typer.echo(f"No promoted models in {prod_dir}.")
        return
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    for mid, entry in sorted(registry.items()):
        typer.echo(
            f"{mid}: run_id={entry['run_id']} adapter={entry['adapter']} "
            f"{entry['primary_metric']}={entry['primary_score']:.4f}"
        )


@app.command("validate-config")
def validate_config(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to a ForgeML run YAML config."),
    ],
    base: Annotated[
        Path | None,
        typer.Option("--base", help="Optional base YAML defaults file."),
    ] = None,
) -> None:
    """Validate a ForgeML run YAML file against the Pydantic schema."""
    cfg = load_config(config, base_path=base)
    typer.echo(
        f"Valid config: run_id={cfg.run_id} model_id={cfg.model_id} "
        f"adapter={cfg.adapter} task={cfg.task_type} dry_run={cfg.dry_run}"
    )


@app.command()
def profile(
    dataset: Annotated[
        Path,
        typer.Argument(help="Path to dataset file or directory containing splits."),
    ],
    target: Annotated[
        str | None,
        typer.Option("--target", "-t", help="Target column name for class-balance checks."),
    ] = None,
    group: Annotated[
        str | None,
        typer.Option("--group", "-g", help="Entity/patient ID column for leakage checks."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Print the full profile as JSON."),
    ] = False,
) -> None:
    """Inspect a dataset path and report split status, duplicates, and cohort issues."""
    from forgeml.wizard.profiler import profile_dataset

    report = profile_dataset(dataset, target_column=target, group_column=group)
    if as_json:
        typer.echo(report.model_dump_json(indent=2))
        return

    typer.echo(
        f"Dataset: {report.dataset_path} ({report.file_format}) | "
        f"split_status={report.split_status} | rows={report.total_rows} | "
        f"cols={report.n_columns} | duplicates={report.duplicate_rows}"
    )
    if report.issues:
        typer.echo("Issues:")
        for issue in report.issues:
            typer.echo(f"  [{issue.severity.upper()}] {issue.code}: {issue.message}")
    else:
        typer.echo("No data quality or split issues detected.")


@app.command()
def run(
    config: Annotated[
        Path,
        typer.Option("--config", "-c", help="Path to a ForgeML run YAML config."),
    ],
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Run the pipeline in dry-run mode (logs to MLflow)."),
    ] = False,
    base: Annotated[
        Path | None,
        typer.Option("--base", help="Optional base YAML defaults file."),
    ] = None,
    stop_after_stage: Annotated[
        int,
        typer.Option("--stop-after-stage", min=1, max=4, help="Stop after stage 1-4."),
    ] = 4,
) -> None:
    """Execute the ForgeML train-and-promote pipeline from a YAML config."""
    from pipelines.train_promote_flow import train_promote_flow

    cfg = load_config(config, base_path=base)
    if dry_run:
        cfg = cfg.model_copy(update={"dry_run": True})

    result = train_promote_flow(cfg, stop_after_stage=stop_after_stage)
    typer.echo(
        f"Run finished: status={result['status']} "
        f"model_id={result['model_id']} "
        f"promoted={result['promoted']} "
        f"mlflow_run_id={result['mlflow_run_id']} "
        f"tracking_uri={result['tracking_uri']}"
    )


@app.command()
def wizard(
    cli: Annotated[
        bool,
        typer.Option(
            "--cli", help="Run the interactive wizard in the terminal instead of Streamlit."
        ),
    ] = False,
    dataset: Annotated[
        Path | None,
        typer.Option("--dataset", "-d", help="Dataset path (enables CLI wizard mode)."),
    ] = None,
    adapter: Annotated[
        str | None,
        typer.Option(
            "--adapter",
            "-a",
            help="Adapter name (xgboost_clf, lightgbm_clf, qlora_sft, timm_vision).",
        ),
    ] = None,
    task: Annotated[
        str | None,
        typer.Option(
            "--task",
            help="Task type (classification, regression, text_generation, image_classification).",
        ),
    ] = None,
    target: Annotated[
        str | None,
        typer.Option("--target", "-t", help="Target/response column."),
    ] = None,
    prompt_col: Annotated[
        str | None,
        typer.Option("--prompt-col", help="Prompt column for text_generation."),
    ] = None,
    messages_col: Annotated[
        str | None,
        typer.Option("--messages-col", help="Messages column for text_generation."),
    ] = None,
    group: Annotated[
        str | None,
        typer.Option("--group", "-g", help="Group/entity ID column for leakage prevention."),
    ] = None,
    model_id: Annotated[
        str | None,
        typer.Option("--model-id", "-m", help="Logical model_id for prod/<model_id> isolation."),
    ] = None,
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", "-r", help="Run ID for compiled YAML filename."),
    ] = None,
    vram_gb: Annotated[
        float,
        typer.Option("--vram-gb", help="Available GPU VRAM in GB for recommendations."),
    ] = 12.0,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory where compiled run YAML will be saved."),
    ] = Path("configs/runs"),
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Accept recommendations without interactive prompts."),
    ] = False,
    port: Annotated[
        int,
        typer.Option("--port", help="Port for the unified ForgeML Studio web UI."),
    ] = 5000,
) -> None:
    """Launch the unified ForgeML Studio UI (or --cli for terminal wizard mode)."""
    from forgeml.wizard.app import launch_streamlit_ui, run_cli_wizard

    use_cli = cli or dataset is not None or yes
    if not use_cli:
        if importlib.util.find_spec("streamlit") is not None:
            exit_code = launch_streamlit_ui(port=port)
            if exit_code != 0:
                raise typer.Exit(code=exit_code)
            return
        typer.echo(
            "Streamlit is not installed (install with `pip install -e '.[wizard]'`). "
            "Falling back to CLI wizard mode."
        )

    run_cli_wizard(
        dataset_path=str(dataset) if dataset is not None else None,
        adapter=adapter,  # type: ignore[arg-type]
        task_type=task,  # type: ignore[arg-type]
        target_column=target,
        prompt_column=prompt_col,
        messages_column=messages_col,
        group_column=group,
        model_id=model_id,
        run_id=run_id,
        vram_gb=vram_gb,
        output_dir=output_dir,
        non_interactive=yes,
    )


@app.command()
def tournament(
    dataset: Annotated[Path, typer.Option("--dataset", "-d", help="Dataset file path.")],
    model_id: Annotated[str, typer.Option("--model-id", "-m", help="Logical model_id.")],
    target: Annotated[str, typer.Option("--target", "-t", help="Target column name.")],
    task: Annotated[
        str, typer.Option("--task", help="classification | multilabel_classification | regression")
    ] = "classification",
    depth: Annotated[str, typer.Option("--depth", help="fast | balanced | thorough")] = "fast",
    splits: Annotated[
        str, typer.Option("--splits", help="Comma-separated split schemes.")
    ] = "cv_5fold,holdout_70_30",
    promote: Annotated[
        bool, typer.Option("--promote/--no-promote", help="Promote winner to prod/.")
    ] = True,
) -> None:
    """Run a fair multi-model, multi-preset, multi-split Auto-Tournament from CLI."""
    from forgeml.tournament import TournamentRequest, run_auto_tournament

    req = TournamentRequest(
        dataset_path=str(dataset),
        model_id=model_id,
        target_column=target,
        task_type=task,  # type: ignore[arg-type]
        depth=depth,  # type: ignore[arg-type]
        split_schemes=[s.strip() for s in splits.split(",") if s.strip()],  # type: ignore[arg-type]
        promote_winner=promote,
    )
    summary = run_auto_tournament(req)
    typer.echo(
        f"Tournament finished in {summary.elapsed_sec}s "
        f"({summary.completed_trials}/{summary.total_trials} trials):"
    )
    for t in summary.leaderboard[:10]:
        if t.status == "ok":
            typer.echo(
                f"  #{t.rank} {t.display_name} ({t.preset}) | "
                f"{t.primary_metric}={t.mean_score:.4f} ± {t.std_score:.4f} | "
                f"schemes={t.per_scheme_scores} | {t.train_time_sec}s"
            )
    if summary.winner:
        typer.echo(f"Winner: {summary.winner.display_name} ({summary.winner.preset})")


@app.command()
def drift(
    model_id: Annotated[str, typer.Argument(help="Promoted model_id to evaluate drift for.")],
    prod_dir: Annotated[Path, typer.Option("--prod-dir")] = Path("prod"),
    monitoring_dir: Annotated[Path, typer.Option("--monitoring-dir")] = Path(
        "artifacts/monitoring"
    ),
    min_samples: Annotated[int, typer.Option("--min-samples")] = 10,
) -> None:
    """Compute live PSI/KS feature drift & OOD rate for a deployed model."""
    from forgeml.monitoring.drift import compute_drift_report

    rep = compute_drift_report(
        prod_dir=prod_dir,
        monitoring_dir=monitoring_dir,
        model_id=model_id,
        min_samples=min_samples,
    )
    typer.echo(rep.model_dump_json(indent=2))


@app.command("sync-bundle")
def sync_bundle(
    direction: Annotated[str, typer.Argument(help="'push' or 'pull'")],
    model_id: Annotated[str, typer.Argument(help="Logical model_id in prod/.")],
    remote_uri: Annotated[
        str,
        typer.Option("--remote-uri", help="Remote URI (s3://..., gs://..., or local mirror path)."),
    ],
    prod_dir: Annotated[Path, typer.Option("--prod-dir")] = Path("prod"),
) -> None:
    """Push or pull a promoted production bundle between local prod/ and cloud object storage."""
    import json

    from forgeml.cloud import pull_bundle_from_remote, sync_bundle_to_remote

    if direction == "push":
        res = sync_bundle_to_remote(
            local_prod_dir=prod_dir, model_id=model_id, remote_uri=remote_uri
        )
    elif direction == "pull":
        res = pull_bundle_from_remote(
            remote_uri=remote_uri, model_id=model_id, local_prod_dir=prod_dir
        )
    else:
        typer.echo("direction must be 'push' or 'pull'.")
        raise typer.Exit(code=2)
    typer.echo(json.dumps(res, indent=2))


@app.command()
def ui(
    prod_dir: Annotated[
        Path,
        typer.Option("--prod-dir", help="Production bundles directory to serve."),
    ] = Path("prod"),
    tracking_uri: Annotated[
        str | None,
        typer.Option(
            "--tracking-uri", help="MLflow tracking URI (defaults to FORGEML_TRACKING_URI)."
        ),
    ] = None,
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[
        int, typer.Option("--port", help="Port for unified ForgeML Control Plane.")
    ] = 5000,
) -> None:
    """Launch the unified MLflow-style ForgeML Control Plane + Serving API on port 5000."""
    import uvicorn

    from forgeml.serving.app import create_app

    api = create_app(prod_dir=prod_dir, tracking_uri=tracking_uri)
    uvicorn.run(api, host=host, port=port)


@app.command()
def serve(
    prod_dir: Annotated[
        Path,
        typer.Option("--prod-dir", help="Production bundles directory to serve."),
    ] = Path("prod"),
    tracking_uri: Annotated[
        str | None,
        typer.Option(
            "--tracking-uri", help="MLflow tracking URI (defaults to FORGEML_TRACKING_URI)."
        ),
    ] = None,
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 5000,
) -> None:
    """Launch the ForgeML Control Plane & FastAPI serving server."""
    import uvicorn

    from forgeml.serving.app import create_app

    api = create_app(prod_dir=prod_dir, tracking_uri=tracking_uri)
    uvicorn.run(api, host=host, port=port)


if __name__ == "__main__":
    app()
