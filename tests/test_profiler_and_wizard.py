"""Unit tests for Iteration 2 profiler, recommender, and YAML compiler."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from forgeml.config import CleaningConfig, load_config
from forgeml.wizard.compiler import (
    compile_run_config,
    diff_config_yaml,
    render_config_yaml,
    write_compiled_config,
)
from forgeml.wizard.profiler import preview_dataset_cleaning, profile_dataset
from forgeml.wizard.recommender import recommend_configuration


def test_profiler_detects_missing_splits_small_cohort_duplicates_and_imbalance(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "clinical.csv"
    rows = [
        {"patient_id": f"pt_{i // 2}", "biomarker": float(i), "outcome": 1 if i < 6 else 0}
        for i in range(60)
    ]
    rows[3]["biomarker"] = None  # missing value
    rows.append(dict(rows[0]))  # exact duplicate
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    profile = profile_dataset(csv_path, target_column="outcome")
    assert profile.split_status == "single_unsplit"
    assert profile.has_issue("missing_splits")
    assert profile.has_issue("small_cohort")
    assert profile.has_issue("duplicate_rows")
    assert profile.has_issue("missing_values")
    assert profile.has_issue("class_imbalance")
    assert "patient_id" in profile.candidate_group_columns
    assert profile.duplicate_rows == 1
    assert profile.is_small_cohort is True
    assert profile.is_imbalanced is True


def test_profiler_detects_cross_split_leakage(tmp_path: Path) -> None:
    ds_dir = tmp_path / "presplit"
    ds_dir.mkdir()
    pd.DataFrame({"patient_id": ["p1", "p2", "p3"], "val": [1.0, 2.0, 3.0], "y": [0, 1, 0]}).to_csv(
        ds_dir / "train.csv", index=False
    )
    pd.DataFrame({"patient_id": ["p2", "p4"], "val": [2.0, 4.0], "y": [1, 1]}).to_csv(
        ds_dir / "val.csv", index=False
    )
    pd.DataFrame({"patient_id": ["p5", "p6"], "val": [5.0, 6.0], "y": [0, 1]}).to_csv(
        ds_dir / "test.csv", index=False
    )

    profile = profile_dataset(ds_dir, target_column="y", group_column="patient_id")
    assert profile.split_status == "train_val_test"
    assert profile.has_issue("cross_split_duplicate_leakage")
    assert profile.has_issue("cross_split_group_leakage")
    assert profile.cross_split_duplicates["train_vs_val"] == 1
    assert profile.cross_split_group_overlaps["train_vs_val"] == 1


def test_cleaning_preview_does_not_mutate_and_defers_imputation(tmp_path: Path) -> None:
    csv_path = tmp_path / "clean_preview.csv"
    df = pd.DataFrame(
        {
            "f1": [1.0, 1.0, None, 4.0, 5.0],
            "label": [0, 0, 1, 1, 0],
        }
    )
    df.to_csv(csv_path, index=False)

    previews = preview_dataset_cleaning(
        csv_path,
        cleaning=CleaningConfig(drop_duplicates=True, missing_strategy="median"),
        target_column="label",
    )
    prev = previews["all"]
    assert prev.rows_before == 5
    assert prev.rows_dropped_duplicates == 1
    assert prev.rows_after == 4
    assert prev.imputation_deferred_to_train is True
    # Original file untouched
    assert len(pd.read_csv(csv_path)) == 5


def test_recommender_and_compiler_track_overrides_and_write_valid_yaml(tmp_path: Path) -> None:
    csv_path = tmp_path / "tabular.csv"
    rows = [{"a": float(i), "b": float(i * 2), "y": 1 if i < 20 else 0} for i in range(200)]
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    profile = profile_dataset(csv_path, target_column="y")
    rec = recommend_configuration(
        profile, adapter="xgboost_clf", task_type="classification", vram_gb=12.0
    )

    assert rec.split_strategy == "stratified_kfold"
    assert rec.evaluation.primary_metric == "pr_auc"
    assert "scale_pos_weight" in rec.hyperparameters
    assert rec.hyperparameters["max_depth"] == 4

    custom_hparams = dict(rec.hyperparameters, max_depth=5)
    compiled = compile_run_config(
        run_id="tabular_exp_01",
        model_id="biomarker_clf",
        dataset_path=csv_path,
        recommendation=rec,
        target_column="y",
        hyperparameters=custom_hparams,
    )
    assert compiled.metadata.recommended_by == rec.recommended_by
    assert "hyperparameters.max_depth" in compiled.metadata.user_overrides
    assert compiled.metadata.user_overrides["hyperparameters.max_depth"] == {
        "recommended": 4,
        "chosen": 5,
    }

    yaml_text = render_config_yaml(compiled)
    diff = diff_config_yaml(yaml_text)
    assert "+run_id: tabular_exp_01" in diff

    out_path = write_compiled_config(compiled, output_dir=tmp_path / "runs")
    reloaded = load_config(out_path)
    assert reloaded.model_id == "biomarker_clf"
    assert reloaded.hyperparameters["max_depth"] == 5


def test_qlora_jsonl_profiling_and_vram_recommendations(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "instructions.jsonl"
    samples = [
        {"prompt": f"Summarize clinical note #{i}", "response": f"Summary {i}"} for i in range(25)
    ]
    jsonl_path.write_text("\n".join(json.dumps(s) for s in samples), encoding="utf-8")

    profile = profile_dataset(jsonl_path, target_column="response")
    assert profile.file_format == "jsonl"
    assert profile.total_rows == 25

    rec_12gb = recommend_configuration(
        profile, adapter="qlora_sft", task_type="text_generation", vram_gb=12.0
    )
    assert rec_12gb.hyperparameters["load_in_4bit"] is True
    assert rec_12gb.hyperparameters["max_seq_length"] == 1024
    assert rec_12gb.evaluation.primary_metric == "eval_loss"
    assert rec_12gb.evaluation.higher_is_better is False

    rec_6gb = recommend_configuration(
        profile, adapter="qlora_sft", task_type="text_generation", vram_gb=6.0
    )
    assert rec_6gb.hyperparameters["max_seq_length"] == 512
    assert rec_6gb.hyperparameters["per_device_train_batch_size"] == 1
