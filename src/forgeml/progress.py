"""Thread-safe live pipeline progress tracker for real-time UI streaming."""

from __future__ import annotations

import contextlib
import contextvars
import json
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ACTIVE_TRACKER: contextvars.ContextVar[RunProgress | None] = contextvars.ContextVar(
    "forgeml_active_progress", default=None
)

STAGE_NAMES = {
    1: "Validate & Clean",
    2: "Train Adapter",
    3: "Eval & Gate",
    4: "Bundle & Promote",
}


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _clock_hms() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _sample_cuda_vram_mb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


@dataclass
class StageProgress:
    stage: int
    name: str
    status: str = "pending"  # pending | running | completed | rejected | failed
    message: str = ""
    started_at: float | None = None
    duration_sec: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "duration_sec": round(self.duration_sec, 2) if self.duration_sec is not None else None,
        }


@dataclass
class RunProgress:
    """Mutable, thread-safe live telemetry state for a single ForgeML pipeline execution."""

    job_id: str
    run_id: str
    model_id: str
    adapter: str
    status: str = "queued"  # queued | running | promoted | rejected_by_gate | failed
    current_stage: int = 0
    progress_pct: float = 0.0
    current_step: int = 0
    total_steps: int = 0
    stage_detail: str = "Queued..."
    started_mono: float = field(default_factory=time.monotonic)
    finished_mono: float | None = None
    created_at: str = field(default_factory=_now_iso)
    stages: list[StageProgress] = field(
        default_factory=lambda: [StageProgress(i, STAGE_NAMES[i]) for i in (1, 2, 3, 4)]
    )
    live_loss: list[dict[str, float]] = field(default_factory=list)
    live_metrics: dict[str, Any] = field(default_factory=dict)
    logs: list[dict[str, str]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    saved_path: str | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _version: int = field(default=0, repr=False)
    _on_persist: Callable[[], None] | None = field(default=None, repr=False)
    _fixed_elapsed_sec: float | None = field(default=None, repr=False)

    def _touch(self) -> None:
        self._version += 1

    def log(self, message: str, level: str = "info") -> None:
        with self._lock:
            self.logs.append({"time": _clock_hms(), "level": level, "message": message})
            if len(self.logs) > 250:
                self.logs = self.logs[-250:]
            self._touch()

    def start_stage(self, stage_num: int, message: str) -> None:
        with self._lock:
            self.status = "running"
            self.current_stage = stage_num
            self.stage_detail = message
            st = self.stages[stage_num - 1]
            st.status = "running"
            st.message = message
            st.started_at = time.monotonic()
            # Map stages onto overall progress bar: S1 [0-15], S2 [15-80], S3 [80-92], S4 [92-100]
            base_pct = {1: 5.0, 2: 18.0, 3: 82.0, 4: 93.0}.get(stage_num, 0.0)
            self.progress_pct = max(self.progress_pct, base_pct)
            self.logs.append(
                {"time": _clock_hms(), "level": "info", "message": f"[Stage {stage_num}] {message}"}
            )
            self._touch()

    def finish_stage(self, stage_num: int, message: str, *, status: str = "completed") -> None:
        with self._lock:
            st = self.stages[stage_num - 1]
            st.status = status
            st.message = message
            if st.started_at is not None:
                st.duration_sec = time.monotonic() - st.started_at
            end_pct = {1: 16.0, 2: 80.0, 3: 92.0, 4: 100.0}.get(stage_num, self.progress_pct)
            self.progress_pct = max(self.progress_pct, end_pct)
            self.stage_detail = message
            self.logs.append(
                {"time": _clock_hms(), "level": "ok", "message": f"[Stage {stage_num}] {message}"}
            )
            self._touch()

    def record_step(
        self,
        *,
        step: int,
        total_steps: int | None = None,
        train_loss: float | None = None,
        val_loss: float | None = None,
        detail: str | None = None,
        vram_mb: float | None = None,
    ) -> None:
        with self._lock:
            self.current_step = step
            if total_steps is not None and total_steps > 0:
                self.total_steps = total_steps
            if self.total_steps > 0:
                frac = min(max(step / self.total_steps, 0.0), 1.0)
                # Stage 2 spans 18% -> 80%
                self.progress_pct = max(self.progress_pct, round(18.0 + frac * 62.0, 1))
            if detail:
                self.stage_detail = detail
                self.stages[1].message = detail

            point: dict[str, float] = {"step": float(step)}
            if train_loss is not None:
                point["train_loss"] = round(float(train_loss), 6)
                self.live_metrics["train_loss"] = round(float(train_loss), 6)
            if val_loss is not None:
                point["val_loss"] = round(float(val_loss), 6)
                self.live_metrics["val_loss"] = round(float(val_loss), 6)
            if len(point) > 1:
                self.live_loss.append(point)

            measured_vram = vram_mb if vram_mb is not None else _sample_cuda_vram_mb()
            if measured_vram > 0:
                self.live_metrics["peak_vram_mb"] = max(
                    float(self.live_metrics.get("peak_vram_mb", 0.0)), measured_vram
                )
            self._touch()

    def update_metrics(self, metrics: dict[str, Any]) -> None:
        with self._lock:
            self.live_metrics.update(metrics)
            self._touch()

    def complete(self, result: dict[str, Any]) -> None:
        with self._lock:
            self.result = result
            self.status = str(result.get("status", "completed"))
            self.progress_pct = 100.0
            self.finished_mono = time.monotonic()
            self.stage_detail = f"Finished: {self.status}"
            self.logs.append(
                {
                    "time": _clock_hms(),
                    "level": "ok" if result.get("promoted") else "warn",
                    "message": f"Pipeline finished with status={self.status}",
                }
            )
            self._touch()
        if self._on_persist is not None:
            with contextlib.suppress(Exception):
                self._on_persist()

    def fail(self, error_msg: str) -> None:
        with self._lock:
            self.status = "failed"
            self.error = error_msg
            self.finished_mono = time.monotonic()
            if 1 <= self.current_stage <= 4:
                st = self.stages[self.current_stage - 1]
                st.status = "failed"
                st.message = error_msg
                if st.started_at is not None:
                    st.duration_sec = time.monotonic() - st.started_at
            self.stage_detail = f"Failed: {error_msg}"
            self.logs.append({"time": _clock_hms(), "level": "error", "message": error_msg})
            self._touch()
        if self._on_persist is not None:
            with contextlib.suppress(Exception):
                self._on_persist()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            if self._fixed_elapsed_sec is not None:
                elapsed = self._fixed_elapsed_sec
            else:
                end_mono = (
                    self.finished_mono if self.finished_mono is not None else time.monotonic()
                )
                elapsed = round(max(end_mono - self.started_mono, 0.0), 2)
            eta_sec: float | None = None
            if self.status == "running" and 5.0 < self.progress_pct < 99.0:
                eta_sec = round(elapsed * (100.0 - self.progress_pct) / self.progress_pct, 1)
            return {
                "job_id": self.job_id,
                "run_id": self.run_id,
                "model_id": self.model_id,
                "adapter": self.adapter,
                "status": self.status,
                "current_stage": self.current_stage,
                "progress_pct": round(self.progress_pct, 1),
                "current_step": self.current_step,
                "total_steps": self.total_steps,
                "stage_detail": self.stage_detail,
                "elapsed_sec": elapsed,
                "eta_sec": eta_sec,
                "created_at": self.created_at,
                "saved_path": self.saved_path,
                "stages": [s.to_dict() for s in self.stages],
                "live_loss": list(self.live_loss),
                "live_metrics": dict(self.live_metrics),
                "logs": list(self.logs),
                "result": self.result,
                "error": self.error,
                "version": self._version,
            }

    @classmethod
    def from_snapshot(cls, snap: dict[str, Any]) -> RunProgress:
        """Reconstruct a historical RunProgress entry from a persisted JSON snapshot."""
        status_val = str(snap.get("status", "completed"))
        if status_val in {"running", "queued"}:
            status_val = "interrupted"
        stages = [
            StageProgress(
                stage=int(s.get("stage", idx)),
                name=str(s.get("name", STAGE_NAMES.get(idx, f"Stage {idx}"))),
                status="failed"
                if s.get("status") == "running" and status_val == "interrupted"
                else str(s.get("status", "pending")),
                message=str(s.get("message", "")),
                duration_sec=s.get("duration_sec"),
            )
            for idx, s in enumerate(snap.get("stages") or [], start=1)
        ] or [StageProgress(i, STAGE_NAMES[i]) for i in (1, 2, 3, 4)]

        return cls(
            job_id=str(snap["job_id"]),
            run_id=str(snap.get("run_id", "")),
            model_id=str(snap.get("model_id", "")),
            adapter=str(snap.get("adapter", "")),
            status=status_val,
            current_stage=int(snap.get("current_stage", 0)),
            progress_pct=float(snap.get("progress_pct", 0.0)),
            current_step=int(snap.get("current_step", 0)),
            total_steps=int(snap.get("total_steps", 0)),
            stage_detail=str(snap.get("stage_detail", "")),
            created_at=str(snap.get("created_at", _now_iso())),
            stages=stages,
            live_loss=list(snap.get("live_loss") or []),
            live_metrics=dict(snap.get("live_metrics") or {}),
            logs=list(snap.get("logs") or []),
            result=snap.get("result"),
            error=snap.get("error"),
            saved_path=snap.get("saved_path"),
            _version=int(snap.get("version", 1)),
            _fixed_elapsed_sec=float(snap.get("elapsed_sec", 0.0)),
        )


class RunProgressRegistry:
    """Thread-safe registry of active and persisted pipeline jobs for SSE streaming."""

    def __init__(self, max_jobs: int = 50, history_path: str | Path | None = None) -> None:
        self._jobs: dict[str, RunProgress] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()
        self._max_jobs = max_jobs
        self._history_path = Path(history_path) if history_path is not None else None
        if self._history_path is not None:
            self._load_history()

    def _load_history(self) -> None:
        if self._history_path is None or not self._history_path.exists():
            return
        with contextlib.suppress(Exception):
            raw = json.loads(self._history_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw[: self._max_jobs]:
                    if isinstance(item, dict) and "job_id" in item:
                        prog = RunProgress.from_snapshot(item)
                        self._jobs[prog.job_id] = prog
                        self._order.append(prog.job_id)

    def persist(self) -> None:
        if self._history_path is None:
            return
        with self._lock:
            snaps = [self._jobs[jid].snapshot() for jid in self._order if jid in self._jobs]
        with contextlib.suppress(Exception):
            self._history_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._history_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(snaps, indent=2, default=str), encoding="utf-8")
            tmp.replace(self._history_path)

    def create(self, *, run_id: str, model_id: str, adapter: str) -> RunProgress:
        job_id = uuid.uuid4().hex[:12]
        prog = RunProgress(
            job_id=job_id,
            run_id=run_id,
            model_id=model_id,
            adapter=adapter,
            _on_persist=self.persist if self._history_path is not None else None,
        )
        with self._lock:
            self._jobs[job_id] = prog
            self._order.insert(0, job_id)
            while len(self._order) > self._max_jobs:
                old = self._order.pop()
                self._jobs.pop(old, None)
        self.persist()
        return prog

    def get(self, job_id: str) -> RunProgress | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._jobs[jid].snapshot() for jid in self._order if jid in self._jobs]


def get_active_progress() -> RunProgress | None:
    """Return the RunProgress tracker bound to the current execution context, if any."""
    return _ACTIVE_TRACKER.get()


def set_active_progress(tracker: RunProgress | None) -> contextvars.Token[RunProgress | None]:
    """Bind a RunProgress tracker to the current execution context."""
    return _ACTIVE_TRACKER.set(tracker)


def reset_active_progress(token: contextvars.Token[RunProgress | None]) -> None:
    """Restore previous RunProgress context."""
    _ACTIVE_TRACKER.reset(token)
