"""BaseTrainer interface, DataBundle, seeding, and VRAM tracking (Iteration 3)."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from forgeml.config import RunConfig
from forgeml.data.clean import load_dataframe


@dataclass
class DataBundle:
    """Validated data splits passed from Stage 1 into Stage 2 trainers."""

    splits: dict[str, pd.DataFrame]
    dataset_hash: str = ""
    schema_columns: list[str] = field(default_factory=list)
    processed_dir: Path | None = None

    @property
    def train(self) -> pd.DataFrame:
        return self.splits["train"]

    @property
    def val(self) -> pd.DataFrame | None:
        return self.splits.get("val")

    @property
    def test(self) -> pd.DataFrame | None:
        return self.splits.get("test")


def load_data_bundle(
    processed_paths: dict[str, str | Path],
    dataset_hash: str = "",
) -> DataBundle:
    """Load persisted Stage 1 splits from disk into a DataBundle."""
    splits: dict[str, pd.DataFrame] = {}
    processed_dir: Path | None = None
    for split_name, raw_path in processed_paths.items():
        path = Path(raw_path)
        if processed_dir is None:
            processed_dir = path.parent
        splits[split_name] = load_dataframe(path)

    schema_columns = list(splits["train"].columns) if "train" in splits else []
    return DataBundle(
        splits=splits,
        dataset_hash=dataset_hash,
        schema_columns=schema_columns,
        processed_dir=processed_dir,
    )


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and (when available) PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_device(requested: str = "auto") -> str:
    """Resolve hardware device ('auto' -> 'cuda' when available, else 'cpu')."""
    if requested == "cpu":
        return "cpu"
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
    except ImportError:
        cuda_available = False

    if requested == "cuda":
        return "cuda" if cuda_available else "cpu"
    return "cuda" if cuda_available else "cpu"


class VRAMTracker:
    """Context manager recording peak CUDA VRAM allocation in MB (0.0 on CPU)."""

    def __init__(self) -> None:
        self.peak_vram_mb: float = 0.0
        self._cuda_active: bool = False

    def __enter__(self) -> VRAMTracker:
        try:
            import torch

            if torch.cuda.is_available():
                self._cuda_active = True
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            self._cuda_active = False
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._cuda_active:
            try:
                import torch

                torch.cuda.synchronize()
                peak_bytes = torch.cuda.max_memory_allocated()
                self.peak_vram_mb = round(peak_bytes / (1024 * 1024), 2)
            except Exception:
                self.peak_vram_mb = 0.0


class TrainResult(BaseModel):
    """Standardized result returned by any ForgeML trainer adapter."""

    adapter: str
    model_id: str
    run_id: str
    train_loss: float | None = None
    val_loss: float | None = None
    metrics: dict[str, float] = Field(default_factory=dict)
    cv_metrics: dict[str, float] = Field(default_factory=dict)
    peak_vram_mb: float = 0.0
    training_time_sec: float = 0.0
    device_used: str = "cpu"
    feature_names: list[str] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    loss_history: list[dict[str, float]] = Field(default_factory=list)


class BaseTrainer(ABC):
    """Contract every modality adapter must implement."""

    adapter_name: str

    def __init__(self, config: RunConfig) -> None:
        self.config = config

    @abstractmethod
    def fit(self, data_bundle: DataBundle) -> TrainResult:
        """Train the model on validated data splits."""

    @abstractmethod
    def evaluate(self, data_bundle: DataBundle, split: str = "val") -> dict[str, float]:
        """Evaluate the trained model on a target split and return metrics."""

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> dict[str, Any]:
        """Generate predictions (and optional probabilities) for input records."""

    @abstractmethod
    def export(self, output_dir: Path) -> Path:
        """Export model weights, preprocessor, and metadata to output_dir."""
