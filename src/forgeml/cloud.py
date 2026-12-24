"""Cloud portability settings (`FORGEML_*` env vars) and fsspec bundle sync (v2.4)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class ForgeMLSettings(BaseModel):
    """Runtime settings resolved from `FORGEML_*` environment variables with local defaults."""

    prod_dir: str = "prod"
    tracking_uri: str = "sqlite:///mlflow.db"
    artifacts_dir: str = "artifacts"
    monitoring_dir: str = "artifacts/monitoring"
    raw_data_dir: str = "data/raw"
    runs_config_dir: str = "configs/runs"
    remote_bundle_uri: str | None = None
    api_key: str | None = None
    host: str = "127.0.0.1"
    port: int = 5000


def load_settings() -> ForgeMLSettings:
    """Read ForgeML runtime configuration from `FORGEML_*` environment variables."""
    artifacts = os.getenv("FORGEML_ARTIFACTS_DIR", "artifacts")
    return ForgeMLSettings(
        prod_dir=os.getenv("FORGEML_PROD_DIR", "prod"),
        tracking_uri=os.getenv("FORGEML_TRACKING_URI", "sqlite:///mlflow.db"),
        artifacts_dir=artifacts,
        monitoring_dir=os.getenv("FORGEML_MONITORING_DIR", str(Path(artifacts) / "monitoring")),
        raw_data_dir=os.getenv("FORGEML_RAW_DATA_DIR", "data/raw"),
        runs_config_dir=os.getenv("FORGEML_RUNS_CONFIG_DIR", "configs/runs"),
        remote_bundle_uri=os.getenv("FORGEML_REMOTE_BUNDLE_URI") or None,
        api_key=os.getenv("FORGEML_API_KEY") or None,
        host=os.getenv("FORGEML_HOST", "127.0.0.1"),
        port=int(os.getenv("FORGEML_PORT", "5000")),
    )


def _strip_file_scheme(uri: str) -> Path | None:
    if uri.startswith("file://"):
        return Path(uri[len("file://") :])
    if "://" not in uri:
        return Path(uri)
    return None


def sync_bundle_to_remote(
    *,
    local_prod_dir: str | Path,
    model_id: str,
    remote_uri: str,
) -> dict[str, Any]:
    """Push a promoted `prod/<model_id>/` bundle to S3/GCS/MinIO/Azure (or local mirror)."""
    src = Path(local_prod_dir) / model_id
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"Promoted bundle not found at '{src}'.")

    base_uri = remote_uri.rstrip("/")
    target_uri = f"{base_uri}/{model_id}"
    uploaded: list[str] = []

    local_target = _strip_file_scheme(base_uri)
    if local_target is not None:
        dest = local_target / model_id
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
        for f in sorted(dest.rglob("*")):
            if f.is_file():
                uploaded.append(str(f.relative_to(dest)))
        return {
            "direction": "push",
            "model_id": model_id,
            "source": str(src),
            "target_uri": str(dest),
            "files_synced": len(uploaded),
            "files": uploaded,
        }

    try:
        import fsspec
    except ImportError as exc:
        raise ImportError(
            "fsspec (and protocol driver like s3fs/gcsfs) is required for remote URI sync. "
            "Install via: pip install -e '.[cloud]'"
        ) from exc

    fs, remote_path = fsspec.core.url_to_fs(target_uri)
    fs.makedirs(remote_path, exist_ok=True)
    for local_file in sorted(src.rglob("*")):
        if not local_file.is_file():
            continue
        rel = local_file.relative_to(src).as_posix()
        dest_file = f"{remote_path.rstrip('/')}/{rel}"
        parent = dest_file.rsplit("/", 1)[0]
        fs.makedirs(parent, exist_ok=True)
        fs.put_file(str(local_file), dest_file)
        uploaded.append(rel)

    return {
        "direction": "push",
        "model_id": model_id,
        "source": str(src),
        "target_uri": target_uri,
        "files_synced": len(uploaded),
        "files": uploaded,
    }


def pull_bundle_from_remote(
    *,
    remote_uri: str,
    model_id: str,
    local_prod_dir: str | Path,
) -> dict[str, Any]:
    """Pull a promoted `<model_id>/` bundle from S3/GCS/MinIO/Azure (or local mirror) into prod/."""
    base_uri = remote_uri.rstrip("/")
    source_uri = f"{base_uri}/{model_id}"
    dest = Path(local_prod_dir) / model_id
    staging = Path(local_prod_dir) / f".{model_id}.pull_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    downloaded: list[str] = []
    local_source = _strip_file_scheme(base_uri)
    if local_source is not None:
        src = local_source / model_id
        if not src.exists():
            shutil.rmtree(staging, ignore_errors=True)
            raise FileNotFoundError(f"Remote bundle not found at '{src}'.")
        shutil.rmtree(staging)
        shutil.copytree(src, staging)
        for f in sorted(staging.rglob("*")):
            if f.is_file():
                downloaded.append(str(f.relative_to(staging)))
    else:
        try:
            import fsspec
        except ImportError as exc:
            shutil.rmtree(staging, ignore_errors=True)
            raise ImportError(
                "fsspec (and protocol driver like s3fs/gcsfs) is required for remote URI pull. "
                "Install via: pip install -e '.[cloud]'"
            ) from exc

        fs, remote_path = fsspec.core.url_to_fs(source_uri)
        if not fs.exists(remote_path):
            shutil.rmtree(staging, ignore_errors=True)
            raise FileNotFoundError(f"Remote bundle not found at '{source_uri}'.")
        prefix = remote_path.rstrip("/") + "/"
        for remote_file in sorted(fs.find(remote_path)):
            rel = (
                remote_file[len(prefix) :]
                if remote_file.startswith(prefix)
                else Path(remote_file).name
            )
            out_file = staging / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            fs.get_file(remote_file, str(out_file))
            downloaded.append(rel)

    # Atomic swap into prod/<model_id>
    backup = Path(local_prod_dir) / f".{model_id}.pull_backup"
    if backup.exists():
        shutil.rmtree(backup)
    if dest.exists():
        dest.rename(backup)
    staging.rename(dest)
    if backup.exists():
        shutil.rmtree(backup, ignore_errors=True)

    return {
        "direction": "pull",
        "model_id": model_id,
        "source_uri": source_uri,
        "target": str(dest),
        "files_synced": len(downloaded),
        "files": downloaded,
    }
