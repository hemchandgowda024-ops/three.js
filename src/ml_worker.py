"""Persistent JSON-lines ML inference worker bridging Python joblib pipelines to Node.js."""

from __future__ import annotations

import json
import math
import sys
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    DATA_TYPES_CATALOG,
    DISCLAIMER_TEXT,
    FEATURE_NAMES,
    FEATURE_SPECS,
    PLOTS_DIR,
    TEST_DATA_PATH,
)
from src.inference import (
    JalRakshakBundle,
    analyze_batch_drift,
    get_demo_presets,
    load_bundle,
    log_screening_telemetry,
    predict_batch,
    predict_sample,
)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NaN/Inf/numpy scalars into strict RFC 8259 JSON values."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def handle_command(bundle: JalRakshakBundle, cmd: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a single JSON command to the pre-loaded M1-M3 pipelines."""
    if cmd == "metadata":
        plot_files = sorted(p.name for p in PLOTS_DIR.glob("*.png")) if PLOTS_DIR.exists() else []
        return {
            "disclaimer": DISCLAIMER_TEXT,
            "feature_names": FEATURE_NAMES,
            "feature_specs": FEATURE_SPECS,
            "data_types": DATA_TYPES_CATALOG,
            "presets": get_demo_presets(bundle),
            "schema_summary": bundle.schema_summary,
            "member1_metrics": bundle.member1_metrics,
            "member2_metrics": bundle.member2_metrics,
            "member3_metrics": bundle.member3_metrics,
            "mlops_registry": bundle.mlops_registry,
            "plots": plot_files,
        }

    if cmd == "predict_sample":
        sample = payload.get("sample", {})
        result = predict_sample(bundle, sample)
        if payload.get("record_telemetry", False) and result.get("valid"):
            log_screening_telemetry(
                "react_node_single",
                {
                    "triage_level": result["triage"]["level"],
                    "is_anomaly": result["anomaly"]["is_anomaly"],
                },
            )
        return result

    if cmd == "predict_batch" or cmd == "predict_holdout":
        if cmd == "predict_holdout":
            limit = max(1, min(200, int(payload.get("limit", 25))))
            df_in = pd.read_csv(TEST_DATA_PATH).head(limit)
            source = "react_node_holdout"
        else:
            rows = payload.get("rows", [])
            if not isinstance(rows, list) or len(rows) == 0:
                raise ValueError("Batch payload requires a non-empty list of sample rows.")
            df_in = pd.DataFrame(rows)
            missing_cols = [c for c in FEATURE_NAMES if c not in df_in.columns]
            if missing_cols:
                raise ValueError(f"Missing required feature columns: {missing_cols}")
            source = "react_node_batch_csv"

        results_df = predict_batch(bundle, df_in)
        drift_report = analyze_batch_drift(bundle, df_in)
        summary = {
            "samples_screened": int(len(results_df)),
            "priority_retest_count": int((results_df["triage_level"] == "Priority Lab Re-Test").sum()),
            "confirmatory_review_count": int((results_df["triage_level"] == "Confirmatory Lab Review").sum()),
            "routine_clear_count": int((results_df["triage_level"] == "Routine Screening Clear").sum()),
            "validation_failures": int((results_df["status"] == "INVALID").sum()),
        }
        if payload.get("record_telemetry", False):
            log_screening_telemetry(source, {**summary, "drift_status": drift_report["overall_status"]})

        return {
            "summary": summary,
            "drift_report": drift_report,
            "results": results_df.to_dict(orient="records"),
        }

    raise ValueError(f"Unknown ML worker command: {cmd!r}")


def main() -> None:
    """Load artifacts once and serve newline-delimited JSON RPC requests from stdin."""
    bundle = load_bundle()
    sys.stdout.write(json.dumps({"ready": True, "version": bundle.mlops_registry.get("environment", {}).get("model_version", "1.1.0")}) + "\n")
    sys.stdout.flush()

    while True:
        line = sys.stdin.readline()
        if not line:
            break
        raw = line.strip()
        if not raw:
            continue
        req_id = None
        try:
            msg = json.loads(raw)
            req_id = msg.get("id")
            cmd = msg.get("cmd", "")
            payload = msg.get("payload") or {}
            data = handle_command(bundle, cmd, payload)
            resp = {"id": req_id, "ok": True, "data": _sanitize_json(data)}
        except Exception as exc:
            resp = {"id": req_id, "ok": False, "error": str(exc)}
        sys.stdout.write(json.dumps(resp, allow_nan=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
