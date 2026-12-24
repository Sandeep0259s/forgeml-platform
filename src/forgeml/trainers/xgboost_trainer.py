"""Tabular XGBoost adapter (backward-compatible alias backed by TabularTrainer)."""

from __future__ import annotations

from forgeml.data.features import IQRClipper
from forgeml.trainers.registry import register_trainer
from forgeml.trainers.tabular_trainer import TabularTrainer


@register_trainer("xgboost_clf")
class XGBoostTrainer(TabularTrainer):
    """Tabular XGBoost adapter bundling leak-free feature processing and CV/eval tracking."""

    adapter_name = "xgboost_clf"


__all__ = ["IQRClipper", "XGBoostTrainer"]
