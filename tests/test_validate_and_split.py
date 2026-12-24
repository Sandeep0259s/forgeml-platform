"""Unit tests for Stage 1 validation, leakage checks, cleaning, and splitting."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from forgeml.config import RunConfig
from forgeml.data.validate import (
    DataValidationError,
    compute_dataset_hash,
    validate_and_prepare_splits,
)


def test_stage1_rejects_deliberate_train_val_duplicate(tmp_path: Path) -> None:
    ds_dir = tmp_path / "dup_splits"
    ds_dir.mkdir()
    pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "y": [0, 1, 0, 1]}).to_csv(
        ds_dir / "train.csv", index=False
    )
    pd.DataFrame({"f1": [3.0, 9.0], "y": [0, 1]}).to_csv(ds_dir / "val.csv", index=False)

    cfg = RunConfig.model_validate(
        {
            "run_id": "dup_test",
            "model_id": "tabular_m1",
            "adapter": "xgboost_clf",
            "dataset": {"path": str(ds_dir), "target_column": "y", "split_strategy": "pre_split"},
        }
    )

    with pytest.raises(DataValidationError, match="Duplicate sample leakage"):
        validate_and_prepare_splits(cfg)


def test_stage1_rejects_patient_group_leakage(tmp_path: Path) -> None:
    ds_dir = tmp_path / "group_leak"
    ds_dir.mkdir()
    pd.DataFrame(
        {"patient_id": ["p1", "p2", "p3"], "f1": [10.0, 20.0, 30.0], "y": [0, 1, 0]}
    ).to_csv(ds_dir / "train.csv", index=False)
    # Different feature value (no exact row dup), but same patient_id 'p2'
    pd.DataFrame({"patient_id": ["p2", "p4"], "f1": [21.5, 40.0], "y": [1, 0]}).to_csv(
        ds_dir / "val.csv", index=False
    )

    cfg = RunConfig.model_validate(
        {
            "run_id": "group_leak_test",
            "model_id": "clinical_m1",
            "adapter": "xgboost_clf",
            "dataset": {
                "path": str(ds_dir),
                "target_column": "y",
                "group_column": "patient_id",
                "split_strategy": "pre_split",
            },
        }
    )

    with pytest.raises(DataValidationError, match="Group leakage detected"):
        validate_and_prepare_splits(cfg)


@pytest.mark.parametrize("strategy", ["train_val_test", "stratified_kfold", "group_kfold"])
def test_stage1_clean_single_file_splits_have_zero_leakage(tmp_path: Path, strategy: str) -> None:
    csv_path = tmp_path / f"{strategy}.csv"
    rows = [
        {
            "patient_id": f"pt_{i // 2}",
            "x1": float(i),
            "x2": float(i * 3 % 11),
            "y": i % 2,
        }
        for i in range(60)
    ]
    rows.append(dict(rows[0]))  # exact duplicate cleaned before splitting
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    cfg = RunConfig.model_validate(
        {
            "run_id": f"run_{strategy}",
            "model_id": "clinical_m2",
            "adapter": "xgboost_clf",
            "dataset": {
                "path": str(csv_path),
                "target_column": "y",
                "group_column": "patient_id" if strategy == "group_kfold" else None,
                "split_strategy": strategy,
                "n_splits": 4,
            },
        }
    )

    out_dir = tmp_path / "processed" / strategy
    splits, report = validate_and_prepare_splits(cfg, output_dir=out_dir)

    assert report.passed is True
    assert report.duplicate_overlap_counts == {}
    assert report.group_overlap_counts == {}
    assert sum(report.row_counts.values()) == 60
    assert (out_dir / "validation_report.json").exists()

    if strategy in {"stratified_kfold", "group_kfold"}:
        assert "cv_fold" in splits["train"].columns
    if strategy == "group_kfold":
        train_groups = set(splits["train"]["patient_id"])
        test_groups = set(splits["test"]["patient_id"])
        assert train_groups.isdisjoint(test_groups)


def test_stage1_validates_chat_messages_jsonl(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "chat.jsonl"
    records = [
        {
            "messages": [
                {"role": "user", "content": f"Question {i}"},
                {"role": "assistant", "content": f"Answer {i}"},
            ]
        }
        for i in range(20)
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    cfg = RunConfig.model_validate(
        {
            "run_id": "chat_run_01",
            "model_id": "chat_helper",
            "adapter": "qlora_sft",
            "task_type": "text_generation",
            "dataset": {
                "path": str(jsonl_path),
                "messages_column": "messages",
                "split_strategy": "train_val_test",
                "test_size": 0.2,
                "val_size": 0.1,
            },
            "cleaning": {"drop_duplicates": True, "missing_strategy": "drop"},
        }
    )

    splits, report = validate_and_prepare_splits(cfg, output_dir=tmp_path / "processed_chat")
    assert report.passed is True
    assert set(splits.keys()) == {"train", "val", "test"}


def test_dvc_pointer_hash_preferred_over_sha256(tmp_path: Path) -> None:
    data_file = tmp_path / "sample.csv"
    data_file.write_text("a,y\n1,0\n2,1\n", encoding="utf-8")

    sha_hash, tracked = compute_dataset_hash([data_file])
    assert sha_hash.startswith("sha256:")
    assert tracked is False

    dvc_file = tmp_path / "sample.csv.dvc"
    dvc_file.write_text("outs:\n- md5: abcdef1234567890\n  path: sample.csv\n", encoding="utf-8")

    dvc_hash, tracked_dvc = compute_dataset_hash([data_file])
    assert dvc_hash == "dvc:abcdef1234567890"
    assert tracked_dvc is True
