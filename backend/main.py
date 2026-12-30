"""FastAPI server for JalRakshak AI — Water Intelligence Command Centre.

Serves REST endpoints for dataset summary, filtered records, regression prediction,
potability classification, anomaly detection, cluster assignment, combined analysis with
Explainable AI and rule-based lab priority, What-If simulations, batch CSV screening,
SQLite analysis history, printable report payloads, MLOps registry, and built React UI assets.
"""

from __future__ import annotations

import io
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.database import delete_history_item, get_history_item, init_db, list_history
from backend.ml_service import JalRakshakService
from backend.schemas import AnalyzeRequest, BatchRowsRequest, RegressionSurfaceRequest, SampleInput, WhatIfRequest
from src.config import CLEANED_DATA_PATH, DISCLAIMER_TEXT, FEATURE_NAMES, FEATURE_SPECS, MONITORING_LOG_PATH, PLOTS_DIR, PROJECT_ROOT

service = JalRakshakService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    service.load_all()
    yield


app = FastAPI(
    title="JalRakshak AI — Water Intelligence Command Centre API",
    description="Modular ML backend serving pre-trained water-quality regression, classification, anomaly, and clustering pipelines.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if PLOTS_DIR.exists():
    app.mount("/plots", StaticFiles(directory=str(PLOTS_DIR)), name="plots")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "backend": "python-fastapi",
        "model_version": service.model_version,
        "components": service.availability,
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.get("/api/dataset/summary")
def dataset_summary() -> dict[str, Any]:
    return service.get_dataset_intelligence()


@app.get("/api/dataset/records")
def dataset_records(
    potability: str = Query(default="all"),
    missing_only: bool = Query(default=False),
    sort_by: str = Query(default="sample_id"),
    sort_dir: str = Query(default="asc"),
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    return service.filter_dataset_records(
        potability=potability,
        missing_only=missing_only,
        sort_by=sort_by,
        sort_dir=sort_dir,
        limit=limit,
        offset=offset,
    )


@app.get("/api/dataset/download-cleaned")
def download_cleaned_dataset() -> Response:
    if not CLEANED_DATA_PATH.exists():
        raise HTTPException(status_code=404, detail="Cleaned reference dataset not found.")
    return FileResponse(
        path=str(CLEANED_DATA_PATH),
        filename="jalrakshak_cleaned_reference.csv",
        media_type="text/csv",
    )


@app.get("/api/presets")
def get_presets() -> dict[str, Any]:
    return {
        "presets": service.get_presets(),
        "feature_names": FEATURE_NAMES,
        "feature_specs": FEATURE_SPECS,
        "reference_dna": service.reference_dna,
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.post("/api/predict/regression")
def predict_regression(sample: SampleInput) -> JSONResponse:
    out = service.predict_regression_only(sample.model_dump())
    if out.get("available") and not out.get("valid", True):
        return JSONResponse(status_code=422, content=out)
    return JSONResponse(status_code=200, content=out)


@app.post("/api/predict/potability")
def predict_potability(sample: SampleInput) -> JSONResponse:
    out = service.predict_potability_only(sample.model_dump())
    if out.get("available") and not out.get("valid", True):
        return JSONResponse(status_code=422, content=out)
    return JSONResponse(status_code=200, content=out)


@app.post("/api/predict/anomaly")
def predict_anomaly(sample: SampleInput) -> JSONResponse:
    out = service.predict_anomaly_only(sample.model_dump())
    if out.get("available") and not out.get("valid", True):
        return JSONResponse(status_code=422, content=out)
    return JSONResponse(status_code=200, content=out)


@app.post("/api/predict/cluster")
def predict_cluster(sample: SampleInput) -> JSONResponse:
    out = service.predict_cluster_only(sample.model_dump())
    if out.get("available") and not out.get("valid", True):
        return JSONResponse(status_code=422, content=out)
    return JSONResponse(status_code=200, content=out)


@app.post("/api/predict/analyze")
def predict_analyze(req: AnalyzeRequest) -> JSONResponse:
    out = service.analyze_sample(
        req.sample.model_dump(),
        save_to_history=req.save_to_history,
        source_tag=req.source_tag,
    )
    if not out.get("valid", False):
        return JSONResponse(status_code=422, content=out)
    return JSONResponse(status_code=200, content=out)


@app.post("/api/predict/what-if")
def predict_what_if(req: WhatIfRequest) -> JSONResponse:
    out = service.run_what_if(
        baseline=req.baseline.model_dump(),
        modified=req.modified.model_dump(),
        sweep_feature=req.sweep_feature or "ph",
    )
    if not out.get("valid", False):
        return JSONResponse(status_code=422, content=out)
    return JSONResponse(status_code=200, content=out)


@app.post("/api/predict/consensus")
def predict_consensus(sample: SampleInput) -> JSONResponse:
    out = service.predict_consensus(sample.model_dump())
    if not out.get("valid", False):
        return JSONResponse(status_code=422, content=out)
    return JSONResponse(status_code=200, content=out)


@app.post("/api/dataset/similarity")
def dataset_similarity(sample: SampleInput, top_k: int = Query(default=6, ge=1, le=20)) -> JSONResponse:
    out = service.compute_similarity_neighbors(sample.model_dump(), top_k=top_k)
    if not out.get("valid", False):
        return JSONResponse(status_code=422, content=out)
    return JSONResponse(status_code=200, content=out)


@app.get("/api/ml/concept-learning")
def concept_learning() -> dict[str, Any]:
    return service.get_concept_learning()


@app.get("/api/syllabus")
def syllabus_coverage() -> dict[str, Any]:
    return {"items": service.get_syllabus_coverage(), "disclaimer": DISCLAIMER_TEXT}


@app.post("/api/predict/regression-surface")
def predict_regression_surface(req: RegressionSurfaceRequest) -> dict[str, Any]:
    return service.compute_regression_surface(
        feature_x=req.feature_x,
        feature_y=req.feature_y,
        baseline=req.baseline.model_dump() if req.baseline else None,
        grid_size=req.grid_size,
    )


@app.get("/api/ml/anomaly-3d")
def ml_anomaly_3d() -> dict[str, Any]:
    return service.get_anomaly_3d_space()


@app.get("/api/ml/clustering-3d")
def ml_clustering_3d(eps: float = Query(default=1.8, ge=0.5, le=4.0)) -> dict[str, Any]:
    return service.get_clustering_3d_space(eps=eps)


@app.post("/api/ml/project-pca")
def ml_project_pca(sample: SampleInput) -> JSONResponse:
    out = service.project_sample_to_pca(sample.model_dump())
    if not out.get("valid", False):
        return JSONResponse(status_code=422, content=out)
    return JSONResponse(status_code=200, content=out)


@app.get("/api/ml/apriori")
def ml_apriori_network(
    min_support: float = Query(default=0.03, ge=0.015, le=0.30),
    min_confidence: float = Query(default=0.50, ge=0.25, le=0.95),
    min_lift: float = Query(default=1.01, ge=0.80, le=3.0),
) -> dict[str, Any]:
    return service.get_apriori_network(
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
    )


@app.post("/api/mlops/retrain")
def trigger_retrain() -> dict[str, Any]:
    from src.prepare_data import prepare_shared_data
    from src.member1_train import evaluate_regression
    from src.member2_train import train_and_evaluate as train_m2
    from src.member3_train import train_and_evaluate as train_m3

    prep = prepare_shared_data()
    m1 = evaluate_regression()
    m2 = train_m2()
    m3 = train_m3()
    service.load_all()
    return {
        "status": "retrained",
        "model_version": service.model_version,
        "train_rows": prep["train_rows"],
        "member1_model": m1["selected_model"],
        "member2_model": m2["selected_classifier"],
        "member3_model": m3["selected_algorithm"],
    }


@app.post("/api/batch")
async def batch_analyze(request: Request) -> JSONResponse:
    content_type = request.headers.get("content-type", "").lower()
    df_in: pd.DataFrame
    try:
        if "application/json" in content_type:
            body = await request.json()
            if isinstance(body, dict) and isinstance(body.get("csv_text"), str):
                df_in = pd.read_csv(io.StringIO(body["csv_text"]))
            elif isinstance(body, dict) and isinstance(body.get("rows"), list):
                df_in = pd.DataFrame(body["rows"])
            else:
                raise HTTPException(status_code=400, detail="Provide JSON with 'csv_text' or 'rows'.")
        else:
            raw_text = (await request.body()).decode("utf-8-sig")
            if not raw_text.strip():
                raise HTTPException(status_code=400, detail="Empty CSV payload.")
            df_in = pd.read_csv(io.StringIO(raw_text))

        out = service.screen_batch_df(df_in, source="batch_csv")
        return JSONResponse(status_code=200, content=out)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/batch/rows")
def batch_analyze_rows(req: BatchRowsRequest) -> dict[str, Any]:
    if not req.rows:
        raise HTTPException(status_code=400, detail="rows must be non-empty.")
    try:
        return service.screen_batch_df(pd.DataFrame(req.rows), source="batch_json_rows")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/batch/holdout")
def batch_holdout(limit: int = Query(default=25, ge=1, le=200)) -> dict[str, Any]:
    if service.test_df.empty:
        raise HTTPException(status_code=404, detail="Holdout dataset split not found.")
    return service.screen_batch_df(service.test_df.head(limit), source="unseen_holdout")


@app.get("/api/evaluations")
def evaluations() -> dict[str, Any]:
    monitoring_events = []
    if MONITORING_LOG_PATH.exists():
        lines = MONITORING_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
        for ln in lines[-25:]:
            try:
                monitoring_events.append(json.loads(ln))
            except json.JSONDecodeError:
                continue

    return {
        "model_version": service.model_version,
        "components": service.availability,
        "member1": service.member1_metrics,
        "member2": service.member2_metrics,
        "member3": service.member3_metrics,
        "mlops_registry": service.mlops_registry,
        "monitoring_events": list(reversed(monitoring_events)),
        "plots": sorted(p.name for p in PLOTS_DIR.glob("*.png")) if PLOTS_DIR.exists() else [],
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.get("/api/history")
def get_history(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
    return {
        "items": list_history(limit=limit),
        "timestamp_note": "Timestamps record local SQLite analysis execution time (not physical sensor capture time).",
    }


@app.get("/api/history/{sample_uid}")
def get_single_history(sample_uid: str) -> dict[str, Any]:
    item = get_history_item(sample_uid)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Sample {sample_uid} not found in SQLite history.")
    return item


@app.delete("/api/history/{sample_uid}")
def remove_history(sample_uid: str) -> dict[str, Any]:
    deleted = delete_history_item(sample_uid)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Sample {sample_uid} not found.")
    return {"deleted": True, "sample_uid": sample_uid}


@app.get("/api/report/{sample_uid}")
def get_report(sample_uid: str) -> dict[str, Any]:
    item = get_history_item(sample_uid)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Report for {sample_uid} not found.")
    return {
        "report_title": "JalRakshak AI — Water Quality Screening Report",
        "sample_uid": item["sample_uid"],
        "analyzed_at_utc": item["created_at_utc"],
        "source_tag": item["source_tag"],
        "model_version": item.get("model_version", service.model_version),
        "inputs": item["cleaned_input"],
        "regression": item["regression"],
        "classification": item["classification"],
        "anomaly": item["anomaly"],
        "clustering": item["clustering"],
        "explainable_ai": item["explainable_ai"],
        "laboratory_priority": item["laboratory_priority"],
        "limitations_and_disclaimer": DISCLAIMER_TEXT,
    }


# Serve built React production bundle cleanly when present
DIST_DIR = PROJECT_ROOT / "frontend" / "dist"
if DIST_DIR.exists():
    assets_dir = DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

    @app.get("/{full_path:path}")
    def serve_react_spa(full_path: str) -> Response:
        if full_path.startswith("api/") or full_path.startswith("plots/"):
            raise HTTPException(status_code=404, detail="Endpoint not found.")
        candidate = DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(DIST_DIR / "index.html"))
