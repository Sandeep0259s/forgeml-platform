"""Pluggable ForgeML model adapters (Iteration 3)."""

from forgeml.trainers.base import BaseTrainer, DataBundle, TrainResult, load_data_bundle
from forgeml.trainers.registry import (
    create_trainer,
    ensure_builtins_registered,
    get_trainer,
    list_adapters,
    register_trainer,
)

__all__ = [
    "BaseTrainer",
    "DataBundle",
    "TrainResult",
    "create_trainer",
    "ensure_builtins_registered",
    "get_trainer",
    "list_adapters",
    "load_data_bundle",
    "register_trainer",
]
