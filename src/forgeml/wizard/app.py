"""Interactive Guided Setup Wizard UI (Streamlit + CLI fallback, Iteration 2)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import typer
import yaml

from forgeml.config import (
    AdapterName,
    CleaningConfig,
    EvaluationConfig,
    ExportConfig,
    HardwareConfig,
    TaskType,
)
from forgeml.wizard.compiler import (
    compile_run_config,
    diff_config_yaml,
    render_config_yaml,
    write_compiled_config,
)
from forgeml.wizard.profiler import preview_dataset_cleaning, profile_dataset
from forgeml.wizard.recommender import recommend_configuration

ADAPTER_OPTIONS: list[AdapterName] = ["xgboost_clf", "lightgbm_clf", "qlora_sft", "timm_vision"]
TASK_OPTIONS: list[TaskType] = [
    "classification",
    "regression",
    "text_generation",
    "image_classification",
]


def _default_task_for_adapter(adapter: AdapterName) -> TaskType:
    if adapter == "qlora_sft":
        return "text_generation"
    if adapter == "timm_vision":
        return "image_classification"
    return "classification"


def run_cli_wizard(
    *,
    dataset_path: str | None = None,
    adapter: AdapterName | None = None,
    task_type: TaskType | None = None,
    target_column: str | None = None,
    prompt_column: str | None = None,
    messages_column: str | None = None,
    group_column: str | None = None,
    model_id: str | None = None,
    run_id: str | None = None,
    vram_gb: float = 12.0,
    output_dir: str | Path = "configs/runs",
    non_interactive: bool = False,
) -> Path:
    """Run the 6-step Guided Setup Wizard in the terminal and write a validated run YAML."""
    typer.echo("=== ForgeML Guided Setup Wizard (CLI) ===")

    # Step 1: Select Model & Task
    chosen_adapter: AdapterName = adapter or (
        "xgboost_clf"
        if non_interactive
        else typer.prompt(
            f"1/6 Adapter ({', '.join(ADAPTER_OPTIONS)})",
            default="xgboost_clf",
        )
    )
    default_task = _default_task_for_adapter(chosen_adapter)
    chosen_task: TaskType = task_type or (
        default_task
        if non_interactive
        else typer.prompt(
            f"    Task type ({', '.join(TASK_OPTIONS)})",
            default=default_task,
        )
    )

    # Step 2: Inspect Dataset Path
    chosen_dataset = dataset_path or typer.prompt("2/6 Dataset path (file or split directory)")
    chosen_target = target_column
    chosen_prompt = prompt_column
    chosen_messages = messages_column

    if not non_interactive:
        if chosen_task == "text_generation":
            if not chosen_messages and not chosen_prompt:
                chosen_prompt = typer.prompt(
                    "    Prompt column (blank if using messages)", default=""
                )
                chosen_prompt = chosen_prompt or None
            if chosen_prompt and not chosen_target:
                chosen_target = typer.prompt("    Target/response column", default="response")
            elif not chosen_prompt and not chosen_messages:
                chosen_messages = typer.prompt("    Messages column", default="messages")
        elif not chosen_target:
            chosen_target = typer.prompt("    Target column")

    profile = profile_dataset(
        chosen_dataset,
        target_column=chosen_target,
        group_column=group_column,
    )
    typer.echo(
        f"\n[Profile] format={profile.file_format} split_status={profile.split_status} "
        f"rows={profile.total_rows} cols={profile.n_columns} duplicates={profile.duplicate_rows}"
    )
    for issue in profile.issues:
        typer.echo(f"  - [{issue.severity.upper()}] ({issue.code}) {issue.message}")

    # Step 3 & 5: Recommendations
    rec = recommend_configuration(
        profile,
        adapter=chosen_adapter,
        task_type=chosen_task,
        vram_gb=vram_gb,
    )
    chosen_group = group_column or rec.suggested_group_column
    chosen_split = rec.split_strategy
    if not non_interactive:
        chosen_split = typer.prompt("3/6 Split strategy", default=rec.split_strategy)
        if chosen_group:
            chosen_group = typer.prompt("    Group column (blank for none)", default=chosen_group)
            chosen_group = chosen_group or None

    # Step 4: Cleaning preview before mutation
    cleaning = rec.cleaning
    if not non_interactive:
        drop_dups = typer.confirm(
            f"4/6 Drop exact duplicates? (detected={profile.duplicate_rows})",
            default=rec.cleaning.drop_duplicates,
        )
        missing_strat = typer.prompt(
            "    Missing value strategy (none/drop/median/mean/most_frequent)",
            default=rec.cleaning.missing_strategy,
        )
        cleaning = CleaningConfig(
            drop_duplicates=drop_dups,
            missing_strategy=missing_strat,  # type: ignore[arg-type]
            drop_columns=rec.cleaning.drop_columns,
            clip_outliers_iqr=rec.cleaning.clip_outliers_iqr,
        )

    previews = preview_dataset_cleaning(
        chosen_dataset,
        cleaning=cleaning,
        target_column=chosen_target,
        group_column=chosen_group,
    )
    for split_name, prev in previews.items():
        typer.echo(
            f"[Cleaning Preview:{split_name}] {prev.rows_before} -> {prev.rows_after} rows "
            f"(dups_dropped={prev.rows_dropped_duplicates}, "
            f"missing_dropped={prev.rows_dropped_missing}, "
            f"imputation_deferred_to_train={prev.imputation_deferred_to_train})"
        )

    # Step 5: Hardware-aware recommendations summary
    typer.echo(f"\n[Recommendations ({rec.recommended_by}, {vram_gb:.1f} GB VRAM)]")
    for key, rationale in rec.rationales.items():
        typer.echo(f"  - {key}: {rationale}")

    # Step 6: Compile YAML
    default_model_id = Path(chosen_dataset).stem.replace(" ", "_") or "forgeml_model"
    final_model_id = model_id or (
        default_model_id
        if non_interactive
        else typer.prompt("6/6 Logical model_id (for prod/<model_id>)", default=default_model_id)
    )
    default_run_id = f"{final_model_id}_run_001"
    final_run_id = run_id or (
        default_run_id if non_interactive else typer.prompt("    run_id", default=default_run_id)
    )

    compiled = compile_run_config(
        run_id=final_run_id,
        model_id=final_model_id,
        dataset_path=chosen_dataset,
        recommendation=rec,
        target_column=chosen_target,
        prompt_column=chosen_prompt,
        messages_column=chosen_messages,
        group_column=chosen_group,
        split_strategy=chosen_split,
        cleaning=cleaning,
        hardware=HardwareConfig(vram_gb=vram_gb),
        cleaning_preview=previews,
    )

    yaml_text = render_config_yaml(compiled)
    template_path = Path("configs/templates") / f"{chosen_adapter}.yaml"
    diff_text = diff_config_yaml(
        yaml_text, reference_path=template_path if template_path.exists() else None
    )
    typer.echo("\n--- Compiled YAML Diff Preview ---")
    typer.echo(diff_text)

    if non_interactive or typer.confirm(
        f"Write config to {Path(output_dir) / f'{final_run_id}.yaml'}?", default=True
    ):
        out_path = write_compiled_config(compiled, output_dir=output_dir)
        typer.echo(f"Saved compiled config: {out_path}")
        typer.echo(f"Launch with: forgeml run --config {out_path}")
        return out_path

    raise typer.Abort()


def run_streamlit_app() -> None:
    """Render the interactive 6-step Streamlit Guided Setup Wizard."""
    import streamlit as st

    st.set_page_config(page_title="ForgeML Guided Setup Wizard", layout="wide")
    st.title("ForgeML: Guided Setup Wizard")
    st.caption(
        "Profile a dataset, check split leakage, preview cleaning, and compile a valid YAML."
    )

    # Step 1: Model & Task
    st.header("1. Select Model & Task")
    col1, col2, col3, col4 = st.columns(4)
    adapter: AdapterName = col1.selectbox("Adapter", ADAPTER_OPTIONS, index=0)  # type: ignore[assignment]
    default_task = _default_task_for_adapter(adapter)
    task_type: TaskType = col2.selectbox(  # type: ignore[assignment]
        "Task Type", TASK_OPTIONS, index=TASK_OPTIONS.index(default_task)
    )
    model_id = col3.text_input("Model ID (product namespace)", value="my_model")
    run_id = col4.text_input("Run ID", value=f"{model_id}_run_001")
    vram_gb = st.sidebar.number_input(
        "Available GPU VRAM (GB)", min_value=2.0, max_value=96.0, value=12.0, step=1.0
    )

    # Step 2: Inspect Dataset Path
    st.header("2. Inspect Dataset Path")
    dataset_path = st.text_input(
        "Dataset file or split directory path", value="data/raw/sample.csv"
    )
    c_target, c_prompt, c_group = st.columns(3)
    target_column = c_target.text_input("Target / response column", value="target") or None
    prompt_column = (
        c_prompt.text_input(
            "Prompt column (LLM only)", value="prompt" if task_type == "text_generation" else ""
        )
        or None
    )
    group_column = c_group.text_input("Group / patient ID column (optional)", value="") or None

    if not dataset_path or not Path(dataset_path).exists():
        st.info("Enter an existing dataset file or directory path to inspect it.")
        return

    try:
        profile = profile_dataset(
            dataset_path,
            target_column=target_column,
            group_column=group_column,
        )
    except Exception as exc:
        st.error(f"Failed to profile dataset: {exc}")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", profile.total_rows)
    m2.metric("Columns", profile.n_columns)
    m3.metric("Duplicates", profile.duplicate_rows)
    m4.metric("Split Status", profile.split_status)

    for issue in profile.issues:
        if issue.severity == "error":
            st.error(f"**{issue.code}**: {issue.message}")
        elif issue.severity == "warning":
            st.warning(f"**{issue.code}**: {issue.message}")
        else:
            st.info(f"**{issue.code}**: {issue.message}")

    with st.expander("Column Schema & Missingness", expanded=False):
        st.dataframe([c.model_dump() for c in profile.columns], use_container_width=True)

    rec = recommend_configuration(
        profile, adapter=adapter, task_type=task_type, vram_gb=float(vram_gb)
    )

    # Step 3: Splitting Policy
    st.header("3. Splitting Policy & Guardrails")
    split_options = ["train_val_test", "stratified_kfold", "group_kfold", "pre_split"]
    split_strategy = st.selectbox(
        "Split Strategy",
        split_options,
        index=split_options.index(rec.split_strategy),
    )
    s1, s2, s3 = st.columns(3)
    test_size = s1.slider("Test size", 0.05, 0.5, float(rec.test_size), 0.05)
    val_size = s2.slider("Val size", 0.0, 0.4, float(rec.val_size), 0.05)
    n_splits = s3.slider("K-Fold splits", 2, 10, int(rec.n_splits), 1)
    effective_group = group_column or rec.suggested_group_column

    # Step 4: Cleaning Plan (Preview Before Mutation)
    st.header("4. Cleaning Plan (Preview Before Mutation)")
    cl1, cl2, cl3 = st.columns(3)
    drop_duplicates = cl1.checkbox("Drop exact duplicates", value=rec.cleaning.drop_duplicates)
    missing_options = ["none", "drop", "median", "mean", "most_frequent"]
    missing_strategy = cl2.selectbox(
        "Missing value strategy",
        missing_options,
        index=missing_options.index(rec.cleaning.missing_strategy),
    )
    clip_outliers = cl3.checkbox("Flag/clip IQR outliers (fit on train)", value=False)
    drop_columns = st.multiselect(
        "Drop columns (optional)",
        options=[c.name for c in profile.columns if c.name not in {target_column, effective_group}],
    )
    cleaning = CleaningConfig(
        drop_duplicates=drop_duplicates,
        missing_strategy=missing_strategy,  # type: ignore[arg-type]
        drop_columns=drop_columns,
        clip_outliers_iqr=clip_outliers,
    )
    previews = preview_dataset_cleaning(
        dataset_path,
        cleaning=cleaning,
        target_column=target_column,
        group_column=effective_group,
    )
    st.json({k: v.model_dump() for k, v in previews.items()})

    # Step 5: Hardware-Aware Hyperparameter Recommendations
    st.header("5. Hardware-Aware Hyperparameter Recommendations")
    for key, note in rec.rationales.items():
        st.caption(f"- **{key}**: {note}")
    raw_hparams = st.text_area(
        "Hyperparameters (YAML/JSON editable)",
        value=yaml.safe_dump(rec.hyperparameters, sort_keys=False),
        height=180,
    )
    try:
        parsed_hparams: dict[str, Any] = yaml.safe_load(raw_hparams) or {}
        if not isinstance(parsed_hparams, dict):
            raise ValueError("Hyperparameters must be a YAML mapping.")
    except Exception as exc:
        st.error(f"Invalid hyperparameters YAML: {exc}")
        return

    ev1, ev2, ev3 = st.columns(3)
    primary_metric = ev1.text_input("Primary Eval Metric", value=rec.evaluation.primary_metric)
    min_improvement = ev2.number_input(
        "Min Improvement", value=float(rec.evaluation.min_improvement), step=0.005
    )
    higher_is_better = ev3.checkbox("Higher is better", value=rec.evaluation.higher_is_better)
    export_format = st.selectbox(
        "Export Format",
        ["joblib", "onnx", "gguf", "torchscript"],
        index=["joblib", "onnx", "gguf", "torchscript"].index(rec.export.format),
    )

    # Step 6: Compile YAML & Launch
    st.header("6. Compile YAML & Launch")
    try:
        compiled = compile_run_config(
            run_id=run_id,
            model_id=model_id,
            dataset_path=dataset_path,
            recommendation=rec,
            target_column=target_column,
            prompt_column=prompt_column,
            group_column=effective_group,
            split_strategy=split_strategy,
            test_size=test_size,
            val_size=val_size,
            n_splits=n_splits,
            cleaning=cleaning,
            hyperparameters=parsed_hparams,
            evaluation=EvaluationConfig(
                primary_metric=primary_metric,
                min_improvement=float(min_improvement),
                higher_is_better=higher_is_better,
            ),
            export=ExportConfig(format=export_format),  # type: ignore[arg-type]
            hardware=HardwareConfig(vram_gb=float(vram_gb)),
            cleaning_preview=previews,
        )
    except Exception as exc:
        st.error(f"Config validation failed: {exc}")
        return

    yaml_text = render_config_yaml(compiled)
    st.code(yaml_text, language="yaml")
    if compiled.metadata.user_overrides:
        with st.expander("Recorded User Overrides", expanded=False):
            st.code(json.dumps(compiled.metadata.user_overrides, indent=2), language="json")

    if st.button("Write Compiled YAML", type="primary"):
        out_path = write_compiled_config(compiled, output_dir="configs/runs")
        st.success(f"Wrote `{out_path}`. Run with: `forgeml run --config {out_path}`")


def launch_streamlit_ui() -> int:
    """Launch Streamlit targeting this module."""
    app_file = Path(__file__).resolve()
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_file)]
    return subprocess.call(cmd)


if __name__ == "__main__":
    run_streamlit_app()
