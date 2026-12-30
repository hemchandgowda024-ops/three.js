"""Comprehensive FastAPI, SQLite history, XAI, What-If, and graceful artifact tests."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import delete_history_item
from backend.main import app, service
from backend.ml_service import JalRakshakService


def test_fastapi_health_and_dataset_intelligence():
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["backend"] == "python-fastapi"
        assert all(comp["available"] for comp in h["components"].values())

        r_sum = client.get("/api/dataset/summary")
        assert r_sum.status_code == 200
        s = r_sum.json()
        assert s["shape"]["rows"] == 3276
        assert s["potable_count"] == 1278
        assert s["non_potable_count"] == 1998
        assert len(s["boxplots"]) == 9
        assert len(s["histograms"]["ph"]) == 12

        r_rec = client.get("/api/dataset/records?potability=1&limit=5")
        assert r_rec.status_code == 200
        assert len(r_rec.json()["rows"]) == 5


def test_fastapi_individual_endpoints_and_validation():
    with TestClient(app) as client:
        presets = client.get("/api/presets").json()["presets"]
        sample_key = next(k for k in presets if "#285" in k)
        sample = presets[sample_key]

        assert client.post("/api/predict/regression", json=sample).status_code == 200
        assert client.post("/api/predict/potability", json=sample).status_code == 200
        assert client.post("/api/predict/anomaly", json=sample).status_code == 200
        assert client.post("/api/predict/cluster", json=sample).status_code == 200

        bad = {**sample, "ph": -5.0}
        r_bad = client.post("/api/predict/analyze", json={"sample": bad, "save_to_history": False})
        assert r_bad.status_code == 422
        assert r_bad.json()["valid"] is False


def test_fastapi_analyze_xai_sqlite_history_and_report_roundtrip():
    with TestClient(app) as client:
        presets = client.get("/api/presets").json()["presets"]
        sample = presets["Representative Median Baseline"]

        r = client.post("/api/predict/analyze", json={"sample": sample, "save_to_history": True, "source_tag": "pytest"})
        assert r.status_code == 200
        body = r.json()
        uid = body["sample_uid"]
        assert body["valid"] is True
        assert len(body["explainable_ai"]["local_contributions"]) == 9
        assert body["laboratory_priority"]["level"] in {
            "High review priority",
            "Further review recommended",
            "Routine review",
        }

        r_hist = client.get("/api/history")
        assert any(item["sample_uid"] == uid for item in r_hist.json()["items"])

        r_rep = client.get(f"/api/report/{uid}")
        assert r_rep.status_code == 200
        assert "not official drinking-water certification" in r_rep.json()["limitations_and_disclaimer"].lower()

        # Clean up test record from SQLite
        assert client.delete(f"/api/history/{uid}").status_code == 200
        delete_history_item(uid)


def test_fastapi_what_if_and_batch_and_evaluations():
    with TestClient(app) as client:
        presets = client.get("/api/presets").json()["presets"]
        base = presets["Representative Median Baseline"]
        mod = {**base, "ph": 3.0, "Solids": 55000.0}

        r_wi = client.post("/api/predict/what-if", json={"baseline": base, "modified": mod, "sweep_feature": "ph"})
        assert r_wi.status_code == 200
        wi = r_wi.json()
        assert wi["valid"] is True
        assert len(wi["sensitivity_curve"]) == 15

        r_hold = client.get("/api/batch/holdout?limit=10")
        assert r_hold.status_code == 200
        assert r_hold.json()["summary"]["total_processed"] == 10

        r_eval = client.get("/api/evaluations")
        assert r_eval.status_code == 200
        assert "DecisionTreeRegressor" in {m["model"] for m in r_eval.json()["member1"]["comparison"]}

        r_surf = client.post("/api/predict/regression-surface", json={"feature_x": "Hardness", "feature_y": "Solids", "grid_size": 10})
        assert r_surf.status_code == 200
        assert len(r_surf.json()["z_matrix"]) == 10

        r_a3d = client.get("/api/ml/anomaly-3d")
        assert r_a3d.status_code == 200
        assert r_a3d.json()["total_points"] == 656

        r_c3d = client.get("/api/ml/clustering-3d?eps=1.8")
        assert r_c3d.status_code == 200
        assert len(r_c3d.json()["centroids"]) >= 2

        r_ap = client.get("/api/ml/apriori?min_support=0.03&min_confidence=0.5&min_lift=1.01")
        assert r_ap.status_code == 200
        assert len(r_ap.json()["rules"]) > 0

        r_pca = client.post("/api/ml/project-pca", json=base)
        assert r_pca.status_code == 200
        assert "anomaly_pca" in r_pca.json() and "clustering_pca" in r_pca.json()


def test_graceful_missing_artifact_handling():
    broken = JalRakshakService()
    broken.load_all()
    broken.regressor = None
    broken.availability["regression"] = {"available": False, "message": "Simulated missing regressor"}
    out = broken.predict_regression_only({"Hardness": 200, "Solids": 20000, "Chloramines": 7, "Sulfate": 330, "Conductivity": 400})
    assert out["available"] is False
    assert "Simulated missing regressor" in out["message"]
