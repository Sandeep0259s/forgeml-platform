"""Leak-free OOF Stacking & Soft-Blending Ensemble adapter (v2.4)."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import (
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge

from forgeml.config import RunConfig
from forgeml.trainers.registry import register_trainer
from forgeml.trainers.tabular_trainer import TabularTrainer

DEFAULT_BASE_MODELS: list[dict[str, Any]] = [
    {"adapter": "random_forest", "params": {"n_estimators": 120}},
    {"adapter": "extra_trees", "params": {"n_estimators": 120}},
    {"adapter": "gradient_boosting", "params": {"max_iter": 120}},
]


def build_stacking_estimator(
    config: RunConfig,
    *,
    device: str,
    n_classes: int | None,
    n_rows: int,
    build_base_fn: Any,
) -> Any:
    """Build a Stacking or soft Voting ensemble over ForgeML base estimators."""
    if config.task_type not in {"classification", "regression"}:
        raise ValueError(
            "stacking_ensemble supports 'classification' and 'regression', "
            f"got '{config.task_type}'."
        )

    hp = dict(config.hyperparameters)
    base_models = list(hp.get("base_models") or DEFAULT_BASE_MODELS)
    mode = str(hp.get("mode", "stacking")).lower()
    cv_folds = max(2, int(hp.get("cv", 3)))
    weights = hp.get("weights")
    is_reg = config.task_type == "regression"

    estimators: list[tuple[str, Any]] = []
    seen: dict[str, int] = {}
    for spec in base_models:
        adapter_name = str(spec.get("adapter", "random_forest"))
        if adapter_name == "stacking_ensemble":
            continue
        params = dict(spec.get("params") or {})
        count = seen.get(adapter_name, 0)
        seen[adapter_name] = count + 1
        est_key = adapter_name if count == 0 else f"{adapter_name}_{count}"
        sub_cfg = config.model_copy(
            update={
                "adapter": adapter_name,
                "hyperparameters": params,
                "seed": config.seed + count,
            }
        )
        est = build_base_fn(
            sub_cfg,
            device=device,
            n_classes=n_classes,
            n_rows=n_rows,
            live_label=f"Stack({est_key})",
            record_curve=False,
        )
        estimators.append((est_key, est))

    if len(estimators) < 2:
        raise ValueError("stacking_ensemble requires at least 2 base_models.")

    if mode == "blend":
        if is_reg:
            return VotingRegressor(estimators=estimators, weights=weights)
        return VotingClassifier(estimators=estimators, voting="soft", weights=weights)

    if is_reg:
        return StackingRegressor(
            estimators=estimators,
            final_estimator=Ridge(alpha=1.0),
            cv=cv_folds,
            passthrough=False,
        )
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000, random_state=config.seed),
        cv=cv_folds,
        stack_method="auto",
        passthrough=False,
    )


@register_trainer("stacking_ensemble")
class StackingEnsembleTrainer(TabularTrainer):
    """Out-of-fold Stacking & Soft-Blending ensemble inheriting ForgeML tabular features."""
