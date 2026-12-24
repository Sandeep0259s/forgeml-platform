"""Adapter registry mapping YAML adapter names to BaseTrainer subclasses."""

from __future__ import annotations

from collections.abc import Callable
from typing import overload

from forgeml.config import RunConfig
from forgeml.trainers.base import BaseTrainer

_REGISTRY: dict[str, type[BaseTrainer]] = {}
_BUILTINS_LOADED = False


@overload
def register_trainer(name: str, trainer_cls: type[BaseTrainer]) -> type[BaseTrainer]: ...


@overload
def register_trainer(
    name: str, trainer_cls: None = None
) -> Callable[[type[BaseTrainer]], type[BaseTrainer]]: ...


def register_trainer(
    name: str,
    trainer_cls: type[BaseTrainer] | None = None,
) -> type[BaseTrainer] | Callable[[type[BaseTrainer]], type[BaseTrainer]]:
    """Register a trainer adapter class (supports direct call or @register_trainer decorator)."""

    def _decorator(cls: type[BaseTrainer]) -> type[BaseTrainer]:
        if not issubclass(cls, BaseTrainer):
            raise TypeError(f"Trainer '{name}' must subclass BaseTrainer, got {cls!r}.")
        _REGISTRY[name] = cls
        return cls

    if trainer_cls is not None:
        return _decorator(trainer_cls)
    return _decorator


def ensure_builtins_registered() -> None:
    """Import built-in ForgeML adapters once so they register themselves."""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    # Lazy imports avoid pulling heavy optional ML deps (xgboost/torch) at import time
    import forgeml.trainers.qlora_trainer  # noqa: F401
    import forgeml.trainers.xgboost_trainer  # noqa: F401

    _BUILTINS_LOADED = True


def get_trainer(name: str) -> type[BaseTrainer]:
    """Look up a registered trainer class by adapter name."""
    ensure_builtins_registered()
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "<none registered yet>"
        raise KeyError(f"Unknown trainer adapter '{name}'. Registered: {available}")
    return _REGISTRY[name]


def create_trainer(config: RunConfig, **kwargs: object) -> BaseTrainer:
    """Instantiate the registered trainer adapter for a validated RunConfig."""
    trainer_cls = get_trainer(config.adapter)
    return trainer_cls(config, **kwargs)


def list_adapters() -> list[str]:
    """Return sorted list of currently registered adapter names."""
    ensure_builtins_registered()
    return sorted(_REGISTRY)
