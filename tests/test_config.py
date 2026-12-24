"""Unit tests for ForgeML Pydantic configuration schema and YAML loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from forgeml.config import RunConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "relative_path",
    [
        "configs/runs/dry_run.yaml",
        "configs/templates/xgboost_clf.yaml",
        "configs/templates/qlora_sft.yaml",
    ],
)
def test_repository_configs_are_valid(relative_path: str) -> None:
    cfg = load_config(REPO_ROOT / relative_path, base_path=REPO_ROOT / "configs/base.yaml")
    assert isinstance(cfg, RunConfig)
    assert cfg.run_id
    assert cfg.model_id
    assert cfg.seed >= 0


def test_missing_model_id_rejected() -> None:
    with pytest.raises(ValidationError, match="model_id"):
        RunConfig.model_validate(
            {
                "run_id": "no_model_id",
                "adapter": "xgboost_clf",
                "dataset": {"path": "data/raw/sample.csv", "target_column": "y"},
            }
        )


def test_invalid_split_sizes_rejected() -> None:
    with pytest.raises(ValidationError, match="strictly less than 1.0"):
        RunConfig.model_validate(
            {
                "run_id": "bad_splits",
                "model_id": "demo_model",
                "adapter": "xgboost_clf",
                "dataset": {
                    "path": "data/raw/sample.csv",
                    "target_column": "y",
                    "split_strategy": "train_val_test",
                    "test_size": 0.6,
                    "val_size": 0.4,
                },
            }
        )


def test_group_kfold_requires_group_column() -> None:
    with pytest.raises(ValidationError, match="group_column is required"):
        RunConfig.model_validate(
            {
                "run_id": "missing_group_col",
                "model_id": "demo_model",
                "adapter": "xgboost_clf",
                "dataset": {
                    "path": "data/raw/sample.csv",
                    "target_column": "y",
                    "split_strategy": "group_kfold",
                },
            }
        )


def test_text_generation_requires_prompt_and_target_or_messages() -> None:
    with pytest.raises(ValidationError, match="messages_column"):
        RunConfig.model_validate(
            {
                "run_id": "bad_llm_ds",
                "model_id": "llm_demo",
                "adapter": "qlora_sft",
                "task_type": "text_generation",
                "dataset": {"path": "data/raw/inst.jsonl", "target_column": "response"},
            }
        )

    valid_messages = RunConfig.model_validate(
        {
            "run_id": "chat_llm_ds",
            "model_id": "llm_demo",
            "adapter": "qlora_sft",
            "task_type": "text_generation",
            "dataset": {"path": "data/raw/chat.jsonl", "messages_column": "messages"},
        }
    )
    assert valid_messages.dataset.messages_column == "messages"


def test_explicit_split_paths_require_pre_split_strategy() -> None:
    with pytest.raises(ValidationError, match="pre_split"):
        RunConfig.model_validate(
            {
                "run_id": "bad_paths",
                "model_id": "demo_model",
                "adapter": "xgboost_clf",
                "dataset": {
                    "path": "data/raw",
                    "target_column": "y",
                    "split_strategy": "train_val_test",
                    "train_path": "data/raw/train.csv",
                },
            }
        )


def test_unknown_yaml_fields_forbidden(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        yaml.safe_dump(
            {
                "run_id": "extra_field",
                "model_id": "demo_model",
                "adapter": "xgboost_clf",
                "dataset": {"path": "data/raw/a.csv", "target_column": "y"},
                "unexpected_key": 123,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_config(bad_cfg)


def test_missing_config_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")
