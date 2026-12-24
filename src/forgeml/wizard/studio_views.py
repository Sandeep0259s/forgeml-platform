"""Unified ForgeML Studio tabs: Experiments (MLflow), Live Serving Playground, and Prod Registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mlflow.tracking import MlflowClient

from forgeml.serving.app import (
    ModelBundleStore,
    _predict_single,
    validate_payload_against_schema,
)


def _sample_payload_from_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Construct a valid default JSON payload from a model's schema.json."""
    sample: dict[str, Any] = {}
    for field_name, spec in schema.get("properties", {}).items():
        ftype = spec.get("type")
        if ftype == "number":
            lo = spec.get("observed_min", 0.0)
            hi = spec.get("observed_max", 10.0)
            sample[field_name] = round((float(lo) + float(hi)) / 2.0, 2)
        elif ftype == "integer":
            lo = spec.get("observed_min", 0)
            hi = spec.get("observed_max", 10)
            sample[field_name] = int((int(lo) + int(hi)) // 2)
        elif ftype == "boolean":
            sample[field_name] = False
        elif ftype == "string":
            observed = spec.get("observed_values") or []
            sample[field_name] = str(observed[0]) if observed else "sample text"
        elif ftype == "array":
            sample[field_name] = [{"role": "user", "content": "Hello"}]
        else:
            sample[field_name] = None
    return sample


def render_experiments_tab(tracking_uri: str = "sqlite:///mlflow.db") -> None:
    """Render built-in MLflow experiment tracker (runs, metrics, loss curves, plots, configs)."""
    import streamlit as st

    st.header("Experiments & Run Tracker (MLflow)")
    st.caption(f"Reading directly from `{tracking_uri}` — every promoted and rejected run.")

    try:
        client = MlflowClient(tracking_uri=tracking_uri)
        experiments = [e for e in client.search_experiments() if e.lifecycle_stage == "active"]
    except Exception as exc:
        st.error(f"Could not connect to MLflow store `{tracking_uri}`: {exc}")
        return

    if not experiments:
        st.info("No experiments recorded yet. Run a pipeline in the **Guided Setup Wizard** tab!")
        return

    exp_map = {e.name: e for e in sorted(experiments, key=lambda x: x.name)}
    selected_exp_name = st.selectbox("Experiment", list(exp_map.keys()))
    exp = exp_map[selected_exp_name]

    runs = client.search_runs(
        [exp.experiment_id],
        order_by=["attributes.start_time DESC"],
    )
    if not runs:
        st.info(f"No runs yet in experiment `{selected_exp_name}`.")
        return

    summary_rows: list[dict[str, Any]] = []
    for run in runs:
        p = run.data.params
        m = run.data.metrics
        t = run.data.tags
        summary_rows.append(
            {
                "run_id": p.get("run_id", run.info.run_name),
                "model_id": p.get("model_id", "-"),
                "adapter": p.get("adapter", "-"),
                "status": t.get("forgeml.status", run.info.status),
                "primary_metric": p.get("primary_metric", "-"),
                "primary_score": m.get("primary_score"),
                "gate_delta": m.get("gate_delta"),
                "test_f1_macro": m.get("test_f1_macro"),
                "test_roc_auc": m.get("test_roc_auc"),
                "peak_vram_mb": m.get("peak_vram_mb"),
                "mlflow_run_id": run.info.run_id,
            }
        )
    st.dataframe(summary_rows, use_container_width=True)

    run_labels = [f"{r['run_id']} ({r['status']}) [{r['mlflow_run_id'][:8]}]" for r in summary_rows]
    picked_idx = st.selectbox(
        "Inspect Run Details", range(len(runs)), format_func=lambda i: run_labels[i]
    )
    run = runs[picked_idx]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", run.data.tags.get("forgeml.status", run.info.status))
    pm = run.data.params.get("primary_metric", "metric")
    ps = run.data.metrics.get("primary_score")
    c2.metric(f"Primary ({pm})", f"{ps:.4f}" if ps is not None else "-")
    delta = run.data.metrics.get("gate_delta")
    c3.metric("Gate Delta", f"{delta:+.4f}" if delta is not None else "-")
    c4.metric("Peak VRAM (MB)", f"{run.data.metrics.get('peak_vram_mb', 0.0):.1f}")

    if run.data.tags.get("forgeml.gate_reason"):
        st.info(f"**Gate Verdict:** {run.data.tags['forgeml.gate_reason']}")

    t_metrics, t_loss, t_plots, t_params = st.tabs(
        ["Metrics & Gate", "Loss Curves", "Evaluation Plots", "Params & Compiled YAML"]
    )

    with t_metrics:
        st.json(dict(sorted(run.data.metrics.items())))

    with t_loss:
        train_hist = client.get_metric_history(run.info.run_id, "train_loss_curve")
        val_hist = client.get_metric_history(run.info.run_id, "val_loss_curve")
        if train_hist or val_hist:
            chart_data: dict[str, dict[int, float]] = {}
            if train_hist:
                chart_data["train_loss"] = {m.step: m.value for m in train_hist}
            if val_hist:
                chart_data["val_loss"] = {m.step: m.value for m in val_hist}
            st.line_chart(chart_data)
        else:
            st.info("No step-by-step loss curve recorded for this run.")

    with t_plots:
        model_id = run.data.params.get("model_id", "")
        run_name = run.data.params.get("run_id", "")
        eval_plots_dir = Path("artifacts/eval") / model_id / run_name / "plots"
        if eval_plots_dir.exists():
            pngs = sorted(eval_plots_dir.glob("*.png"))
            if pngs:
                cols = st.columns(min(len(pngs), 3))
                for idx, png in enumerate(pngs):
                    cols[idx % len(cols)].image(
                        str(png), caption=png.stem.replace("_", " ").title()
                    )
            else:
                st.info("No plots saved for this run.")
        else:
            st.info(f"No local plot directory found at `{eval_plots_dir}`.")

    with t_params:
        st.subheader("Logged Parameters")
        st.json(dict(sorted(run.data.params.items())))
        run_yaml_path = Path("configs/runs") / f"{run.data.params.get('run_id', '')}.yaml"
        if run_yaml_path.exists():
            st.subheader(f"Compiled Config ({run_yaml_path})")
            st.code(run_yaml_path.read_text(encoding="utf-8"), language="yaml")


def render_serving_tab(prod_dir: str | Path = "prod") -> None:
    """Render interactive Model Serving Playground + 422 Schema Validator directly in the Studio."""
    import streamlit as st

    st.header("Live Model Serving & Prediction Playground")
    st.caption(
        "Test promoted models under `prod/<model_id>/` using auto-generated forms or raw JSON "
        "(with strict 422 schema validation and `PredictionEnvelope` output)."
    )

    store = ModelBundleStore(prod_dir)
    models = store.list_models()
    if not models:
        st.info("No promoted models found in `prod/`. Train and promote a model in the Wizard tab!")
        return

    model_ids = [m["model_id"] for m in models]
    selected_id = st.selectbox("Select Promoted Model (`prod/<model_id>`)", model_ids)
    loaded = store.get(selected_id)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Model ID", loaded.model_id)
    m2.metric("Version (run_id)", str(loaded.manifest.get("model_version", "-")))
    m3.metric("Adapter", str(loaded.manifest.get("adapter", "-")))
    ps = loaded.manifest.get("primary_score")
    pm = loaded.manifest.get("primary_metric", "score")
    m4.metric(f"Promoted {pm}", f"{ps:.4f}" if isinstance(ps, (int, float)) else "-")

    t_form, t_json, t_schema, t_plots = st.tabs(
        [
            "Interactive Prediction Form",
            "Raw JSON & 422 Schema Tester",
            "Schema & Manifest",
            "Plots",
        ]
    )

    with t_form:
        st.subheader(f"Predict with `{selected_id}`")
        props = loaded.schema.get("properties", {})
        defaults = _sample_payload_from_schema(loaded.schema)

        with st.form(f"predict_form_{selected_id}"):
            payload: dict[str, Any] = {}
            field_items = list(props.items())
            cols = st.columns(3) if len(field_items) > 1 else [st.container()]
            for idx, (fname, spec) in enumerate(field_items):
                col = cols[idx % len(cols)]
                ftype = spec.get("type")
                default_val = defaults.get(fname)
                if ftype == "number":
                    payload[fname] = col.number_input(
                        fname,
                        value=float(default_val if default_val is not None else 0.0),
                        format="%.4f",
                    )
                elif ftype == "integer":
                    payload[fname] = int(
                        col.number_input(
                            fname,
                            value=int(default_val if default_val is not None else 0),
                            step=1,
                        )
                    )
                elif ftype == "boolean":
                    payload[fname] = col.checkbox(fname, value=bool(default_val))
                elif ftype == "string":
                    observed = spec.get("observed_values") or []
                    if observed and len(observed) <= 25:
                        payload[fname] = col.selectbox(fname, observed, index=0)
                    else:
                        payload[fname] = col.text_area(fname, value=str(default_val or ""))
                else:
                    raw = col.text_input(fname, value=json.dumps(default_val))
                    try:
                        payload[fname] = json.loads(raw)
                    except Exception:
                        payload[fname] = raw
            submitted = st.form_submit_button("Run Prediction", type="primary")

        if submitted:
            errors = validate_payload_against_schema(payload, loaded.schema)
            if errors:
                st.error("HTTP 422 — Schema Validation Failed")
                st.json({"detail": errors})
            else:
                envelope = _predict_single(loaded, payload)
                _render_prediction_envelope(envelope)

    with t_json:
        st.subheader("Raw JSON & 422 Schema Mismatch Tester")
        st.caption(
            "Edit the JSON below (try deleting a required field or putting text in a number field) "
            "to test ForgeML's strict 422 schema guard."
        )
        default_json = json.dumps(_sample_payload_from_schema(loaded.schema), indent=2)
        raw_input = st.text_area(
            "Request JSON Payload",
            value=default_json,
            height=260,
            key=f"raw_json_{selected_id}",
        )
        if st.button("Validate & Predict (JSON)", type="primary", key=f"run_json_{selected_id}"):
            try:
                parsed = json.loads(raw_input)
            except json.JSONDecodeError as exc:
                st.error(f"HTTP 422 — Invalid JSON: {exc}")
            else:
                errors = validate_payload_against_schema(parsed, loaded.schema)
                if errors:
                    st.error("HTTP 422 — Schema Mismatch Rejected")
                    st.json({"status_code": 422, "detail": errors})
                else:
                    envelope = _predict_single(loaded, parsed)
                    st.success("HTTP 200 — Valid PredictionEnvelope")
                    _render_prediction_envelope(envelope)

    with t_schema:
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("schema.json")
            st.json(loaded.schema)
        with c_right:
            st.subheader("viz_manifest.json & bundle_manifest.json")
            st.json({"viz_manifest": loaded.viz_manifest, "bundle_manifest": loaded.manifest})

    with t_plots:
        plots_dir = loaded.bundle_dir / "plots"
        if plots_dir.exists():
            pngs = sorted(plots_dir.glob("*.png"))
            if pngs:
                cols = st.columns(min(len(pngs), 3))
                for idx, png in enumerate(pngs):
                    cols[idx % len(cols)].image(
                        str(png), caption=png.stem.replace("_", " ").title()
                    )
            else:
                st.info("No plots bundled with this model.")
        else:
            st.info("No plots directory in promoted bundle.")


def _render_prediction_envelope(envelope: Any) -> None:
    import streamlit as st

    c1, c2, c3 = st.columns(3)
    c1.metric("Prediction", str(envelope.prediction))
    c2.metric(
        "Confidence",
        f"{envelope.confidence:.2%}" if envelope.confidence is not None else "-",
    )
    c3.metric("Model Version", envelope.model_version)

    left, right = st.columns(2)
    with left:
        if envelope.probabilities:
            st.subheader("Class Probabilities")
            st.bar_chart(envelope.probabilities)
    with right:
        if envelope.feature_contributions:
            st.subheader("Top Feature Contributions (SHAP)")
            top_k = dict(list(envelope.feature_contributions.items())[:10])
            st.bar_chart(top_k)

    with st.expander("Raw PredictionEnvelope JSON", expanded=False):
        st.json(envelope.model_dump(mode="json"))


def render_prod_registry_tab(
    prod_dir: str | Path = "prod",
    bundles_dir: str | Path = "artifacts/bundles",
) -> None:
    """Render Production Registry (`prod/`) vs. Archived Candidate Bundles."""
    import streamlit as st

    st.header("Production Registry (`prod/`) & Candidate Archive")
    store = ModelBundleStore(prod_dir)
    models = store.list_models()

    st.subheader("Currently Promoted Models (`prod/`)")
    if models:
        st.dataframe(models, use_container_width=True)
    else:
        st.info("No promoted models yet.")

    st.subheader("All Archived Candidate Bundles (`artifacts/bundles/`)")
    bundles_root = Path(bundles_dir)
    archived: list[dict[str, Any]] = []
    if bundles_root.exists():
        for manifest_file in sorted(bundles_root.glob("*/*/bundle_manifest.json")):
            try:
                data = json.loads(manifest_file.read_text(encoding="utf-8"))
                archived.append(
                    {
                        "model_id": data.get("model_id"),
                        "run_id": data.get("run_id"),
                        "adapter": data.get("adapter"),
                        "primary_metric": data.get("primary_metric"),
                        "primary_score": data.get("primary_score"),
                        "gate_passed": data.get("gate_passed"),
                        "promoted": data.get("promoted"),
                        "export_format": data.get("export_format"),
                        "created_at": data.get("created_at"),
                    }
                )
            except Exception:
                continue

    if archived:
        st.dataframe(archived, use_container_width=True)
    else:
        st.info("No archived candidate bundles yet.")
