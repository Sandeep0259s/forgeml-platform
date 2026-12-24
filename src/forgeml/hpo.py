"""Optuna Bayesian HPO engine with deterministic CPU fallback for Auto-Tournament finalists."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

# Declarative hyperparameter search spaces per adapter.
# Each entry: (kind, low, high, log) or ("categorical", choices)
HPO_SEARCH_SPACES: dict[str, dict[str, tuple[Any, ...]]] = {
    "xgboost": {
        "n_estimators": ("int", 80, 450, False),
        "max_depth": ("int", 3, 10, False),
        "learning_rate": ("float", 0.015, 0.25, True),
        "subsample": ("float", 0.65, 1.0, False),
        "colsample_bytree": ("float", 0.55, 1.0, False),
        "min_child_weight": ("float", 1.0, 10.0, False),
        "reg_lambda": ("float", 0.1, 10.0, True),
    },
    "lightgbm": {
        "n_estimators": ("int", 80, 450, False),
        "num_leaves": ("int", 15, 95, False),
        "max_depth": ("int", 3, 12, False),
        "learning_rate": ("float", 0.015, 0.25, True),
        "subsample": ("float", 0.65, 1.0, False),
        "colsample_bytree": ("float", 0.55, 1.0, False),
        "min_child_samples": ("int", 5, 50, False),
        "reg_lambda": ("float", 0.01, 10.0, True),
    },
    "catboost": {
        "iterations": ("int", 120, 500, False),
        "depth": ("int", 4, 8, False),
        "learning_rate": ("float", 0.02, 0.22, True),
        "l2_leaf_reg": ("float", 1.0, 10.0, True),
    },
    "random_forest": {
        "n_estimators": ("int", 100, 400, False),
        "max_depth": ("categorical", [None, 6, 10, 16, 24]),
        "min_samples_split": ("int", 2, 12, False),
        "min_samples_leaf": ("int", 1, 6, False),
        "max_features": ("categorical", ["sqrt", "log2", 0.7, 1.0]),
    },
    "extra_trees": {
        "n_estimators": ("int", 100, 400, False),
        "max_depth": ("categorical", [None, 8, 14, 22]),
        "min_samples_split": ("int", 2, 10, False),
        "min_samples_leaf": ("int", 1, 5, False),
    },
    "gradient_boosting": {
        "max_iter": ("int", 80, 350, False),
        "max_depth": ("categorical", [None, 4, 6, 10]),
        "learning_rate": ("float", 0.02, 0.25, True),
        "l2_regularization": ("float", 1e-3, 5.0, True),
        "min_samples_leaf": ("int", 5, 40, False),
    },
    "linear": {
        "C": ("float", 0.02, 20.0, True),
        "alpha": ("float", 0.01, 20.0, True),
    },
    "svm": {
        "C": ("float", 0.1, 20.0, True),
        "gamma": ("categorical", ["scale", "auto"]),
    },
    "knn": {
        "n_neighbors": ("int", 3, 25, False),
        "weights": ("categorical", ["uniform", "distance"]),
        "p": ("categorical", [1, 2]),
    },
    "decision_tree": {
        "max_depth": ("int", 3, 18, False),
        "min_samples_split": ("int", 2, 15, False),
        "min_samples_leaf": ("int", 1, 8, False),
    },
    "mlp": {
        "alpha": ("float", 1e-5, 1e-1, True),
        "learning_rate_init": ("float", 3e-4, 1e-2, True),
        "hidden_layer_sizes": ("categorical", [(64, 32), (128, 64), (128, 64, 32)]),
    },
    "xgb_ranker": {
        "n_estimators": ("int", 80, 350, False),
        "max_depth": ("int", 3, 8, False),
        "learning_rate": ("float", 0.02, 0.2, True),
        "subsample": ("float", 0.7, 1.0, False),
    },
    "lgbm_ranker": {
        "n_estimators": ("int", 80, 350, False),
        "num_leaves": ("int", 15, 63, False),
        "learning_rate": ("float", 0.02, 0.2, True),
    },
    "catboost_ranker": {
        "iterations": ("int", 120, 400, False),
        "depth": ("int", 4, 8, False),
        "learning_rate": ("float", 0.02, 0.2, True),
    },
}


def _filter_space_for_task(
    adapter: str,
    task_type: str,
) -> dict[str, tuple[Any, ...]]:
    space = dict(HPO_SEARCH_SPACES.get(adapter, {}))
    if adapter == "linear":
        if task_type == "regression":
            space.pop("C", None)
        else:
            space.pop("alpha", None)
    return space


def _sample_random(
    rng: np.random.Generator,
    space: dict[str, tuple[Any, ...]],
) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, spec in space.items():
        kind = spec[0]
        if kind == "int":
            _, low, high, _ = spec
            params[name] = int(rng.integers(int(low), int(high) + 1))
        elif kind == "float":
            _, low, high, is_log = spec
            if is_log:
                val = math.exp(float(rng.uniform(math.log(low), math.log(high))))
            else:
                val = float(rng.uniform(low, high))
            params[name] = round(val, 6)
        elif kind == "categorical":
            choices = list(spec[1])
            params[name] = choices[int(rng.integers(0, len(choices)))]
    return params


def run_bayesian_hpo(
    *,
    adapter: str,
    task_type: str,
    objective_fn: Callable[[dict[str, Any]], float | None],
    n_trials: int = 8,
    higher_is_better: bool = True,
    seed: int = 42,
    base_params: dict[str, Any] | None = None,
    timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Optimize hyperparameters for an adapter using Optuna TPE (or random fallback).

    Returns a summary dict with `best_params`, `best_score`, `engine` ('optuna_tpe' or
    'random_fallback'), `n_completed`, and `history`.
    """
    space = _filter_space_for_task(adapter, task_type)
    base = dict(base_params or {})
    if not space or n_trials <= 0:
        return {
            "best_params": base,
            "best_score": None,
            "engine": "noop",
            "n_completed": 0,
            "history": [],
        }

    history: list[dict[str, Any]] = []
    best_params = dict(base)
    best_score: float | None = None

    def _is_better(score: float, current_best: float | None) -> bool:
        if current_best is None:
            return True
        return score > current_best if higher_is_better else score < current_best

    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        direction = "maximize" if higher_is_better else "minimize"
        sampler = optuna.samplers.TPESampler(seed=seed)
        study = optuna.create_study(direction=direction, sampler=sampler)

        def _optuna_obj(trial: optuna.Trial) -> float:
            sampled: dict[str, Any] = dict(base)
            for name, spec in space.items():
                kind = spec[0]
                if kind == "int":
                    _, low, high, is_log = spec
                    sampled[name] = int(trial.suggest_int(name, int(low), int(high), log=is_log))
                elif kind == "float":
                    _, low, high, is_log = spec
                    sampled[name] = round(
                        float(trial.suggest_float(name, float(low), float(high), log=is_log)), 6
                    )
                elif kind == "categorical":
                    choices = list(spec[1])
                    idx = trial.suggest_categorical(f"{name}__idx", list(range(len(choices))))
                    sampled[name] = choices[int(idx)]

            score = objective_fn(sampled)
            if score is None or not math.isfinite(score):
                raise optuna.TrialPruned()
            history.append({"trial": trial.number, "score": float(score), "params": sampled})
            return float(score)

        study.optimize(_optuna_obj, n_trials=n_trials, timeout=timeout_sec, catch=(Exception,))
        for rec in history:
            if _is_better(rec["score"], best_score):
                best_score = rec["score"]
                best_params = dict(rec["params"])

        return {
            "best_params": best_params,
            "best_score": best_score,
            "engine": "optuna_tpe",
            "n_completed": len(history),
            "history": history,
        }
    except ImportError:
        rng = np.random.default_rng(seed)
        for idx in range(n_trials):
            sampled = {**base, **_sample_random(rng, space)}
            score = objective_fn(sampled)
            if score is None or not math.isfinite(score):
                continue
            history.append({"trial": idx, "score": float(score), "params": sampled})
            if _is_better(float(score), best_score):
                best_score = float(score)
                best_params = dict(sampled)

        return {
            "best_params": best_params,
            "best_score": best_score,
            "engine": "random_fallback",
            "n_completed": len(history),
            "history": history,
        }
