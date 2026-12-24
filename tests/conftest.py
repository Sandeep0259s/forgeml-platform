"""Shared pytest configuration ensuring isolated Prefect state per test session."""

from __future__ import annotations

import os
import tempfile

# Isolate Prefect's ephemeral SQLite database away from ~/.prefect during tests
_PREFECT_TMP_HOME = tempfile.mkdtemp(prefix="forgeml-prefect-test-")
os.environ.setdefault("PREFECT_HOME", _PREFECT_TMP_HOME)
os.environ.setdefault(
    "PREFECT_API_DATABASE_CONNECTION_URL",
    f"sqlite+aiosqlite:///{_PREFECT_TMP_HOME}/prefect.db",
)
