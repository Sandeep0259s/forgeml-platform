"""Compiles wizard decisions and cleaning plans into reproducible run YAMLs (Iteration 2)."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

import yaml

from forgeml.config import (
    CleaningConfig,
    DatasetConfig,
    EvaluationConfig,
    ExportConfig,
    FeatureEngineeringConfig,
    FeatureSelectionConfig,
    HardwareConfig,
    MLflowConfig,
    RunConfig,
    RunMetadata,
)
from forgeml.data.clean import CleaningPreview
from forgeml.wizard.recommender import RecommendationBundle


def _compute_overrides(
    recommended: dict[str, Any],
    chosen: dict[str, Any],
    prefix: str = "",
) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    all_keys = sorted(set(recommended.keys()) | set(chosen.keys()))
    for key in all_keys:
        full_key = f"{prefix}.{key}" if prefix else key
        rec_val = recommended.get(key)
        ch_val = chosen.get(key)
        if isinstance(rec_val, dict) and isinstance(ch_val, dict):
            nested = _compute_overrides(rec_val, ch_val, prefix=full_key)
            overrides.update(nested)
        elif rec_val != ch_val:
            overrides[full_key] = {"recommended": rec_val, "chosen": ch_val}
    return overrides


def compile_run_config(
    *,
    run_id: str,
    model_id: str,
    dataset_path: str | Path,
    recommendation: RecommendationBundle,
    target_column: str | None = None,
    target_columns: list[str] | None = None,
    label_delimiter: str = ",",
    prompt_column: str | None = None,
    messages_column: str | None = None,
    group_column: str | None = None,
    time_column: str | None = None,
    entity_id_column: str | None = None,
    max_rows: int | None = None,
    train_path: str | None = None,
    val_path: str | None = None,
    test_path: str | None = None,
    split_strategy: str | None = None,
    test_size: float | None = None,
    val_size: float | None = None,
    n_splits: int | None = None,
    cleaning: CleaningConfig | None = None,
    feature_engineering: FeatureEngineeringConfig | None = None,
    feature_selection: FeatureSelectionConfig | None = None,
    hyperparameters: dict[str, Any] | None = None,
    evaluation: EvaluationConfig | None = None,
    export: ExportConfig | None = None,
    mlflow: MLflowConfig | None = None,
    hardware: HardwareConfig | None = None,
    seed: int = 42,
    cleaning_preview: dict[str, CleaningPreview] | None = None,
) -> RunConfig:
    """Compile user + recommended wizard choices into a strictly validated RunConfig."""
    final_split = split_strategy or recommendation.split_strategy
    final_test_size = recommendation.test_size if test_size is None else test_size
    final_val_size = recommendation.val_size if val_size is None else val_size
    final_n_splits = recommendation.n_splits if n_splits is None else n_splits
    final_cleaning = cleaning or recommendation.cleaning
    final_fe = feature_engineering or recommendation.feature_engineering
    final_fs = feature_selection or recommendation.feature_selection
    final_hparams = (
        dict(recommendation.hyperparameters) if hyperparameters is None else dict(hyperparameters)
    )
    final_eval = evaluation or recommendation.evaluation
    final_export = export or recommendation.export
    final_mlflow = mlflow or MLflowConfig(experiment_name=f"forgeml-{model_id}")
    final_hardware = hardware or HardwareConfig()

    rec_snapshot = {
        "split_strategy": recommendation.split_strategy,
        "test_size": recommendation.test_size,
        "val_size": recommendation.val_size,
        "n_splits": recommendation.n_splits,
        "cleaning": recommendation.cleaning.model_dump(mode="json"),
        "hyperparameters": recommendation.hyperparameters,
        "evaluation": recommendation.evaluation.model_dump(mode="json"),
        "export": recommendation.export.model_dump(mode="json"),
    }
    chosen_snapshot = {
        "split_strategy": final_split,
        "test_size": final_test_size,
        "val_size": final_val_size,
        "n_splits": final_n_splits,
        "cleaning": final_cleaning.model_dump(mode="json"),
        "hyperparameters": final_hparams,
        "evaluation": final_eval.model_dump(mode="json"),
        "export": final_export.model_dump(mode="json"),
    }
    overrides = _compute_overrides(rec_snapshot, chosen_snapshot)

    cleaning_summary: dict[str, Any] = {}
    if cleaning_preview:
        cleaning_summary = {
            split_name: preview.model_dump(mode="json")
            for split_name, preview in cleaning_preview.items()
        }

    dataset_cfg = DatasetConfig(
        path=str(dataset_path),
        target_column=target_column,
        target_columns=target_columns or [],
        label_delimiter=label_delimiter,
        prompt_column=prompt_column,
        messages_column=messages_column,
        group_column=group_column,
        time_column=time_column,
        entity_id_column=entity_id_column,
        max_rows=max_rows,
        split_strategy=final_split,  # type: ignore[arg-type]
        train_path=train_path if final_split == "pre_split" else None,
        val_path=val_path if final_split == "pre_split" else None,
        test_path=test_path if final_split == "pre_split" else None,
        test_size=final_test_size,
        val_size=final_val_size,
        n_splits=final_n_splits,
    )

    return RunConfig(
        run_id=run_id,
        model_id=model_id,
        adapter=recommendation.adapter,
        task_type=recommendation.task_type,
        dry_run=False,
        seed=seed,
        dataset=dataset_cfg,
        cleaning=final_cleaning,
        feature_engineering=final_fe,
        feature_selection=final_fs,
        hyperparameters=final_hparams,
        evaluation=final_eval,
        export=final_export,
        mlflow=final_mlflow,
        hardware=final_hardware,
        metadata=RunMetadata(
            recommended_by=recommendation.recommended_by,
            user_overrides=overrides,
            cleaning_plan_summary=cleaning_summary,
        ),
    )


def render_config_yaml(config: RunConfig) -> str:
    """Serialize a validated RunConfig to clean, Git-diffable YAML."""
    payload = config.model_dump(mode="json", exclude_none=True)
    header = f"# Compiled by ForgeML Guided Wizard ({config.metadata.recommended_by})\n"
    return header + yaml.safe_dump(payload, sort_keys=False)


def diff_config_yaml(new_yaml: str, reference_path: str | Path | None = None) -> str:
    """Produce a unified diff preview against an existing/template YAML (or empty file)."""
    if reference_path is not None and Path(reference_path).exists():
        old_text = Path(reference_path).read_text(encoding="utf-8")
        from_label = str(reference_path)
    else:
        old_text = ""
        from_label = "/dev/null"

    diff_lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_yaml.splitlines(keepends=True),
        fromfile=from_label,
        tofile="compiled_run.yaml",
    )
    return "".join(diff_lines)


def write_compiled_config(
    config: RunConfig,
    output_dir: str | Path = "configs/runs",
    output_path: str | Path | None = None,
) -> Path:
    """Validate and write a compiled run YAML to configs/runs/<run_id>.yaml."""
    # Re-validate defensively before touching disk
    validated = RunConfig.model_validate(config.model_dump(mode="json"))
    dest = (
        Path(output_path)
        if output_path is not None
        else Path(output_dir) / f"{validated.run_id}.yaml"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(render_config_yaml(validated), encoding="utf-8")
    return dest
