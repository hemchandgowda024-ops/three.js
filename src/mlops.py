"""Module 5 (MLOps): Version management, reproducibility hashing, and batch data drift monitoring."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.config import (
    FEATURE_NAMES,
    MLOPS_REGISTRY_PATH,
    MODEL_VERSION,
    MONITORING_LOG_PATH,
    RAW_DATA_PATH,
    TRAIN_DATA_PATH,
)


def compute_file_sha256(path: Path) -> str:
    """Return hex SHA-256 checksum for reproducibility and data provenance."""
    if not path.exists():
        return "missing"
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def log_experiment_run(component_key: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Record reproducible model/experiment provenance into the central MLOps registry JSON."""
    MLOPS_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    registry: dict[str, Any] = {}
    if MLOPS_REGISTRY_PATH.exists():
        with open(MLOPS_REGISTRY_PATH, "r", encoding="utf-8") as f:
            registry = json.load(f)

    registry["environment"] = {
        "model_version": MODEL_VERSION,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
        "raw_data_sha256_16": compute_file_sha256(RAW_DATA_PATH),
        "train_split_sha256_16": compute_file_sha256(TRAIN_DATA_PATH),
    }

    components = registry.setdefault("components", {})
    components[component_key] = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": MODEL_VERSION,
        **metadata,
    }

    with open(MLOPS_REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    return registry


def compute_batch_drift(df_batch: pd.DataFrame, schema_summary: dict[str, Any]) -> dict[str, Any]:
    """Monitor batch inputs against training baselines using standardized mean z-shift and range checks."""
    stats = schema_summary.get("train_feature_stats", {})
    per_feature = []
    max_abs_z = 0.0

    for feat in FEATURE_NAMES:
        if feat not in df_batch.columns or feat not in stats:
            continue
        series = pd.to_numeric(df_batch[feat], errors="coerce").dropna()
        t_stat = stats[feat]
        t_mean = t_stat["mean"]
        t_std = t_stat["std"] or 1.0
        t_min = t_stat["min"]
        t_max = t_stat["max"]

        if series.empty:
            per_feature.append({
                "feature": feat,
                "batch_missing_pct": 100.0,
                "mean_z_shift": None,
                "out_of_train_range_pct": 0.0,
                "drift_status": "All Missing",
            })
            continue

        b_mean = float(series.mean())
        z_shift = float((b_mean - t_mean) / t_std)
        max_abs_z = max(max_abs_z, abs(z_shift))
        out_pct = float(((series < t_min) | (series > t_max)).mean() * 100.0)
        miss_pct = float((1.0 - len(series) / max(len(df_batch), 1)) * 100.0)

        status = "Drift Alert" if abs(z_shift) >= 1.0 or out_pct >= 10.0 else ("Moderate Shift" if abs(z_shift) >= 0.5 else "Stable")
        per_feature.append({
            "feature": feat,
            "batch_mean": round(b_mean, 3),
            "train_mean": round(t_mean, 3),
            "mean_z_shift": round(z_shift, 3),
            "batch_missing_pct": round(miss_pct, 1),
            "out_of_train_range_pct": round(out_pct, 1),
            "drift_status": status,
        })

    overall = "Drift Alert" if max_abs_z >= 1.0 else ("Moderate Shift" if max_abs_z >= 0.5 else "Stable")
    return {
        "overall_status": overall,
        "max_abs_z_shift": round(max_abs_z, 3),
        "features": per_feature,
    }


def append_monitoring_event(event: dict[str, Any]) -> None:
    """Append lightweight inference telemetry record (counts/flags only; never logs raw PII)."""
    MONITORING_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": MODEL_VERSION,
        **event,
    }
    with open(MONITORING_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
