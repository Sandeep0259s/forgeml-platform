"""Interactive Guided Setup Wizard UI (Streamlit + CLI fallback, Iteration 2)."""

from __future__ import annotations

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


def _render_wizard_view(vram_gb: float) -> None:
    """Render the Guided Setup Wizard function inside ForgeML Studio."""
    import streamlit as st

    st.header("Guided Setup Wizard")
    st.caption(
        "Point to any dataset -> auto-profile rows, features & preprocessing needs -> "
        "pick model & hyperparameters -> compile a reproducible YAML & launch training."
    )

    # Step 1: Select & Inspect Dataset Path
    st.subheader("1. Dataset Path & Automatic Inspection")
    raw_dir = Path("data/raw")
    discovered_files = (
        sorted(str(p) for p in raw_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        if raw_dir.exists()
        else []
    )
    picker_options = [*discovered_files, "Custom path..."]
    picked = st.selectbox(
        "Quick-pick dataset from data/raw/ (or choose Custom path)", picker_options
    )
    dataset_path = (
        st.text_input(
            "Custom dataset file or split directory path", value="data/raw/ilpd_liver.csv"
        )
        if picked == "Custom path..."
        else picked
    )

    if not dataset_path or not Path(dataset_path).exists():
        st.info("Enter an existing dataset file or split directory path to inspect it.")
        return

    # Initial schema scan to populate column dropdowns automatically
    try:
        initial_profile = profile_dataset(dataset_path)
    except Exception as exc:
        st.error(f"Failed to inspect dataset: {exc}")
        return

    col_names = [c.name for c in initial_profile.columns]
    default_target_idx = max(len(col_names) - 1, 0)

    st.header("2. Select Model, Task & Target Columns")
    m_c1, m_c2, m_c3, m_c4 = st.columns(4)
    adapter: AdapterName = m_c1.selectbox("Model Adapter", ADAPTER_OPTIONS, index=0)  # type: ignore[assignment]
    default_task = _default_task_for_adapter(adapter)
    task_type: TaskType = m_c2.selectbox(  # type: ignore[assignment]
        "Task Type", TASK_OPTIONS, index=TASK_OPTIONS.index(default_task)
    )
    default_model_id = Path(dataset_path).stem.replace(" ", "_").lower() or "my_model"
    model_id = m_c3.text_input("Model ID (prod/<model_id>)", value=default_model_id)
    run_id = m_c4.text_input("Run ID", value=f"{model_id}_run_001")

    t_c1, t_c2, t_c3 = st.columns(3)
    target_column: str | None = (
        t_c1.selectbox("Target / response column", col_names, index=default_target_idx)
        if col_names
        else None
    )
    prompt_column: str | None = None
    if task_type == "text_generation":
        prompt_options = ["(none)", *col_names]
        picked_prompt = t_c2.selectbox("Prompt column (LLM)", prompt_options, index=0)
        prompt_column = None if picked_prompt == "(none)" else picked_prompt
    else:
        t_c2.caption("Prompt column applies to `qlora_sft` text datasets.")

    group_options = ["(none)", *col_names]
    default_grp_idx = (
        group_options.index(initial_profile.candidate_group_columns[0])
        if initial_profile.candidate_group_columns
        and initial_profile.candidate_group_columns[0] in group_options
        else 0
    )
    picked_group = t_c3.selectbox(
        "Group / patient ID column (anti-leakage)", group_options, index=default_grp_idx
    )
    group_column = None if picked_group == "(none)" else picked_group

    profile = profile_dataset(
        dataset_path,
        target_column=target_column,
        group_column=group_column,
    )

    # Overview metrics
    n_features = max(
        profile.n_columns - (1 if target_column else 0) - (1 if group_column else 0), 0
    )
    total_missing = sum(c.missing_count for c in profile.columns)
    cat_cols = [
        c.name
        for c in profile.columns
        if c.inferred_kind == "categorical" and c.name != target_column
    ]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Rows", profile.total_rows)
    k2.metric("Features", n_features)
    k3.metric("Missing Cells", total_missing)
    k4.metric("Exact Duplicates", profile.duplicate_rows)
    k5.metric("Split Status", profile.split_status)

    # Explicit "Is Preprocessing Needed?" verdict
    prep_reasons: list[str] = []
    if total_missing > 0:
        prep_reasons.append(f"{total_missing} missing value(s) -> train-only imputation needed")
    if profile.duplicate_rows > 0:
        prep_reasons.append(
            f"{profile.duplicate_rows} exact duplicate row(s) -> deduplication recommended"
        )
    if cat_cols:
        cats_preview = ", ".join(cat_cols[:4])
        prep_reasons.append(
            f"{len(cat_cols)} categorical feature(s) ({cats_preview}) -> OneHotEncoder bundled"
        )
    if profile.outliers_flagged > 0:
        prep_reasons.append(f"{profile.outliers_flagged} row(s) with IQR outliers flagged")
    if profile.is_imbalanced:
        prep_reasons.append(
            f"Class imbalance (minority share {profile.minority_class_ratio:.1%}) "
            "-> class weighting / PR-AUC"
        )

    if prep_reasons:
        st.warning("**Preprocessing Needed:**\n" + "\n".join(f"- {r}" for r in prep_reasons))
    else:
        st.success(
            "**No major preprocessing issues detected** — dataset is clean and ready to split."
        )

    for issue in profile.issues:
        if issue.severity == "error":
            st.error(f"**{issue.code}**: {issue.message}")
        elif issue.severity == "warning":
            st.warning(f"**{issue.code}**: {issue.message}")
        else:
            st.info(f"**{issue.code}**: {issue.message}")

    c_schema, c_class = st.columns([2, 1])
    with c_schema, st.expander("Column Schema, Types & Missingness", expanded=True):
        st.dataframe([c.model_dump() for c in profile.columns], use_container_width=True)
    with c_class:
        if profile.class_distribution:
            st.subheader("Target Distribution")
            st.bar_chart(profile.class_distribution)

    rec = recommend_configuration(
        profile, adapter=adapter, task_type=task_type, vram_gb=float(vram_gb)
    )

    # Step 3: Splitting Policy & Guardrails
    st.header("3. Splitting Policy & Leakage Guardrails")
    split_options = ["train_val_test", "stratified_kfold", "group_kfold", "pre_split"]
    split_strategy = st.selectbox(
        "Split Strategy",
        split_options,
        index=split_options.index(rec.split_strategy),
        help=rec.rationales.get("split_strategy", ""),
    )
    s1, s2, s3 = st.columns(3)
    test_size = s1.slider("Test size", 0.05, 0.5, float(rec.test_size), 0.05)
    val_size = s2.slider("Val size", 0.0, 0.4, float(rec.val_size), 0.05)
    n_splits = s3.slider("K-Fold splits", 2, 10, int(rec.n_splits), 1)
    effective_group = group_column or rec.suggested_group_column

    # Step 4: Preprocessing Interface (Preview Before Mutation)
    st.header("4. Preprocessing & Cleaning Plan (Preview Before Mutation)")
    cl1, cl2, cl3 = st.columns(3)
    drop_duplicates = cl1.checkbox("Drop exact duplicates", value=rec.cleaning.drop_duplicates)
    missing_options = ["none", "drop", "median", "mean", "most_frequent"]
    missing_strategy = cl2.selectbox(
        "Missing value strategy (fit strictly on train split)",
        missing_options,
        index=missing_options.index(rec.cleaning.missing_strategy),
    )
    clip_outliers = cl3.checkbox("Clip numeric IQR outliers (fit strictly on train)", value=False)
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
    st.dataframe(
        [{"split": k, **v.model_dump()} for k, v in previews.items()],
        use_container_width=True,
    )

    # Step 5: Hardware-Aware Hyperparameter Recommendations & Gate Settings
    st.header("5. Hyperparameters, Eval Gate & Export Settings")
    for key, note in rec.rationales.items():
        st.caption(f"- **{key}**: {note}")
    raw_hparams = st.text_area(
        "Hyperparameters (editable YAML)",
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

    ev1, ev2, ev3, ev4 = st.columns(4)
    primary_metric = ev1.text_input("Primary Eval Metric", value=rec.evaluation.primary_metric)
    min_improvement = ev2.number_input(
        "Min Improvement", value=float(rec.evaluation.min_improvement), step=0.005
    )
    higher_is_better = ev3.checkbox("Higher is better", value=rec.evaluation.higher_is_better)
    export_format = ev4.selectbox(
        "Export Format",
        ["joblib", "onnx", "gguf", "torchscript"],
        index=["joblib", "onnx", "gguf", "torchscript"].index(rec.export.format),
    )

    # Step 6: Compile YAML & Launch
    st.header("6. Compile YAML & Launch Pipeline")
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
    tab_yaml, tab_diff, tab_overrides = st.tabs(
        ["Compiled YAML", "Diff vs Template", "User Overrides"]
    )
    with tab_yaml:
        st.code(yaml_text, language="yaml")
    with tab_diff:
        tmpl = Path("configs/templates") / f"{adapter}.yaml"
        st.code(
            diff_config_yaml(yaml_text, reference_path=tmpl if tmpl.exists() else None),
            language="diff",
        )
    with tab_overrides:
        st.json(compiled.metadata.user_overrides or {"status": "Using all recommended defaults"})

    b1, b2 = st.columns(2)
    if b1.button("Save Compiled YAML", type="primary"):
        out_path = write_compiled_config(compiled, output_dir="configs/runs")
        st.success(f"Saved `{out_path}`. Run from CLI with: `forgeml run --config {out_path}`")

    if b2.button("Save YAML & Run Full Pipeline Now"):
        out_path = write_compiled_config(compiled, output_dir="configs/runs")
        st.info(f"Saved `{out_path}` — executing Validate -> Train -> Eval/Gate -> Bundle...")
        from pipelines.train_promote_flow import train_promote_flow

        with st.spinner("Running ForgeML pipeline..."):
            result = train_promote_flow(compiled)
        if result.get("promoted"):
            st.success(
                f"Model `{result['model_id']}` promoted to `prod/{result['model_id']}`! "
                f"(status={result['status']}, mlflow_run_id={result['mlflow_run_id']})"
            )
        else:
            st.warning(
                f"Run finished without promotion (status={result['status']}, "
                f"gate_passed={result.get('gate_passed')})."
            )
        stage_3 = result["stages"][2] if len(result["stages"]) >= 3 else {}
        if stage_3:
            st.json(
                {
                    "primary_metric": stage_3.get("primary_metric"),
                    "primary_score": stage_3.get("primary_score"),
                    "baseline_score": stage_3.get("baseline_score"),
                    "delta": stage_3.get("delta"),
                    "reason": stage_3.get("reason"),
                }
            )
            plots = stage_3.get("eval_report", {}).get("plot_paths", {})
            if plots:
                cols = st.columns(min(len(plots), 3))
                for idx, (pname, ppath) in enumerate(plots.items()):
                    if Path(ppath).exists():
                        cols[idx % len(cols)].image(ppath, caption=pname)


def run_streamlit_app() -> None:
    """Render the unified single-page ForgeML Studio web app (Wizard + MLflow + Serving + Prod)."""
    import streamlit as st

    from forgeml.wizard.studio_views import (
        render_experiments_tab,
        render_prod_registry_tab,
        render_serving_tab,
    )

    st.set_page_config(page_title="ForgeML Studio", layout="wide")
    st.title("ForgeML Studio")
    st.caption("Unified Local MLOps Control Plane — Wizard, Experiments, Live Serving & Prod.")

    st.sidebar.title("ForgeML Functions")
    page = st.sidebar.radio(
        "Navigate",
        [
            "1. Guided Setup Wizard",
            "2. Experiments & MLflow",
            "3. Live Serving & Playground",
            "4. Production Registry (prod/)",
        ],
    )
    st.sidebar.divider()
    st.sidebar.subheader("Settings")
    vram_gb = float(
        st.sidebar.number_input(
            "Available GPU VRAM (GB)", min_value=2.0, max_value=96.0, value=12.0, step=1.0
        )
    )
    tracking_uri = st.sidebar.text_input("MLflow Tracking URI", value="sqlite:///mlflow.db")
    prod_dir = st.sidebar.text_input("Production Bundles Dir", value="prod")

    if page.startswith("1."):
        _render_wizard_view(vram_gb=vram_gb)
    elif page.startswith("2."):
        render_experiments_tab(tracking_uri=tracking_uri)
    elif page.startswith("3."):
        render_serving_tab(prod_dir=prod_dir)
    else:
        render_prod_registry_tab(prod_dir=prod_dir)


def launch_streamlit_ui(port: int = 5000) -> int:
    """Launch unified ForgeML Studio on the requested port (default 5000)."""
    app_file = Path(__file__).resolve()
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_file),
        "--server.port",
        str(port),
    ]
    return subprocess.call(cmd)


if __name__ == "__main__":
    run_streamlit_app()
