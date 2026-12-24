"""Adapter registry mapping YAML adapter names to BaseTrainer subclasses."""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable
from pathlib import Path
from typing import overload

from forgeml.config import RunConfig
from forgeml.trainers.base import BaseTrainer

_REGISTRY: dict[str, type[BaseTrainer]] = {}
_BUILTINS_LOADED = False
_LOADED_PLUGIN_PATHS: set[Path] = set()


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


def load_custom_adapters(plugins_dir: str | Path = "custom_adapters") -> list[str]:
    """Auto-discover and import user-defined BaseTrainer plugins from custom_adapters/*.py."""
    root = Path(plugins_dir)
    loaded: list[str] = []
    if not root.exists() or not root.is_dir():
        return loaded

    for py_file in sorted(root.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        resolved = py_file.resolve()
        if resolved in _LOADED_PLUGIN_PATHS:
            continue
        module_name = f"forgeml_custom_adapter_{py_file.stem}"
        spec = importlib.util.spec_from_file_location(module_name, resolved)
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            _LOADED_PLUGIN_PATHS.add(resolved)
            loaded.append(py_file.stem)
    return loaded


def ensure_builtins_registered() -> None:
    """Import built-in ForgeML adapters and any user custom_adapters/*.py plugins."""
    global _BUILTINS_LOADED
    if not _BUILTINS_LOADED:
        # Lazy imports avoid pulling heavy optional ML deps (xgboost/torch) at import time
        import forgeml.trainers.multimodal_trainer  # noqa: F401
        import forgeml.trainers.qlora_trainer  # noqa: F401
        import forgeml.trainers.ranking_trainer  # noqa: F401
        import forgeml.trainers.stacking_trainer  # noqa: F401
        import forgeml.trainers.tabular_trainer  # noqa: F401
        import forgeml.trainers.unsupervised_trainer  # noqa: F401
        import forgeml.trainers.vision_trainer  # noqa: F401
        import forgeml.trainers.xgboost_trainer  # noqa: F401

        _BUILTINS_LOADED = True
    load_custom_adapters()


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
