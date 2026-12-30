# JalRakshak AI — Next-Generation 3D Water Intelligence Platform

> **Mandatory Notice:** JalRakshak AI is a machine learning-based water-quality screening prototype. Its predictions are not official drinking-water certification. Laboratory testing and applicable regulatory standards are required to establish water safety.

**"Intelligence in Every Drop."**

Built for a social-impact ML hackathon (UN **SDG 6: Clean Water and Sanitation**) and aligned with VVCE Semester V Machine Learning (**BCIML503 CO1–CO5**). Combines an Apple Vision Pro-inspired liquid glassmorphism UI, real-time Three.js / React Three Fiber 3D scientific visualizations, GLSL shaders, and a Python FastAPI + scikit-learn ML backend.

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
cd frontend && npm install --legacy-peer-deps && npm run build && cd ..
```
*(On Windows PowerShell with script execution disabled, use `npm.cmd` instead of `npm`.)*

### 2. Reproduce All Trained Models (Optional — Pre-Trained Artifacts Included)
```bash
python -m src.prepare_data
python -m src.member1_train
python -m src.member2_train
python -m src.member3_train
```

### 3. Run Automated Verification Suite
```bash
python -m pytest -v tests/test_jalrakshak.py tests/test_fastapi_backend.py
```

### 4. Launch Full-Stack Application (FastAPI + React)
```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Open **`http://localhost:8000`** in your browser *(or run Vite dev mode via `npm.cmd run dev` on port `5173` proxying to `:8000`)*.

---

## Next-Generation 3D Features

- **Cinematic 3D Landing Experience**: Photorealistic transparent IOR 1.333 water droplet (`MeshPhysicalMaterial` with transmission, refraction & procedural `<Environment>`), GLSL water ripples, volumetric underwater light rays, floating molecular particles, cursor parallax, and skip-intro / quick-entry controls.
- **Interactive 3D Water Digital Twin**: Central refractive droplet surrounded by 9 interactive holographic parameter nodes connected by animated light trails. Clicking/hovering any node displays actual measurement, unit, dataset average, percentile, description, and local XAI contribution. Clearly marked as a statistical visualization.
- **3D Water DNA Fingerprint**: Layered translucent 3D holographic radar comparing the current sample against Dataset Median, Potable Profile, Non-Potable Profile, and Assigned Cluster Centroid, with a 2D Recharts toggle.
- **Asymmetric 3D Bento Command Centre**: Live animated counters, dataset & ML summary cards, and a central miniature Water Digital Twin.
- **Split-Screen Water Sample Analyzer**: 9 parameter sliders + inputs on the left; live 3D Digital Twin with a sweeping GLSL scanning animation during inference, XAI attributions, and rule-based laboratory review priority on the right.
- **3D Regression Laboratory**: Interactive 3D predicted pH surface (`RandomForestRegressor`) over two selected features (remaining 6 held at training medians) with actual holdout residual stems.
- **3D Classification Arena**: Interactive 3D performance bars across all 8 classifiers switching live between ROC-AUC, Accuracy, Precision, Recall, and Macro F1-Score, paired with confusion matrix, false-potable count, non-potable recall, and animated ROC curves.
- **3D Anomaly Radar**: Rotating holographic 3D PCA feature-space radar (`InstancedMesh`) coloring typical samples in cyan and Isolation Forest anomalies in red, with click-to-inspect telemetry.
- **3D Water Profile Clustering**: Interactive 3D PCA projection supporting K-Means clusters + centroids, DBSCAN clusters + noise points, cluster visibility toggles, and smooth camera preset transitions.
- **3D Association Rule Knowledge Graph**: Interactive 3D Apriori network sized by item frequency, edge thickness = support, color = lift, opacity = confidence, with Support/Confidence/Lift filters and non-causation notice.
- **3D Dual-Droplet What-If Simulation**: Side-by-side Original vs. Hypothetically Modified 3D droplets with live backend delta recalculation and 1D sensitivity sweep.
- **3D MLOps Control Centre & Three Operating Modes**: Interactive 7-stage lifecycle visualization (`Dataset → Preprocessing → Training → Evaluation → Registry → Deployment → Monitoring`) plus Intelligence, Research, and fullscreen Presentation modes, with lazy loading, adaptive DPR, `InstancedMesh`, reduced-motion support, and 2D fallbacks.

---

## Architecture & Project Layout

```text
jalrakshak/
├── frontend/                           # React 19 + Vite + R3F + Drei + Postprocessing + Tailwind + Framer Motion
├── backend/                            # Python FastAPI server, SQLite sample history DB, XAI & Priority rules
│   ├── main.py                         # REST endpoints (/api/dataset/*, /api/predict/*, /api/ml/*, /api/batch*, /api/report/*)
│   ├── ml_service.py                   # Singleton model loader (no retraining), 3D PCA/surface projections & What-If
│   ├── explainer.py                    # Water DNA normalization, local SHAP sensitivity & Priority rules
│   ├── database.py                     # Local SQLite persistence (`data/jalrakshak_history.db`)
│   └── schemas.py                      # Pydantic v2 input/output contracts
├── src/                                # Modular data prep, Member 1-3 training scripts, inference & MLOps registry
├── models/ & artifacts/                # Saved .joblib pipelines, metrics JSONs, plots & MLOps provenance registry
├── notebooks/ & mem1..3*.ipynb         # Individual Member 1-4 executable Jupyter notebooks & standalone scripts
├── data/                               # Raw CSV (`3,276 x 10`), canonical stratified 80/20 splits & SQLite DB
└── tests/                              # End-to-end Python, FastAPI, SQLite, XAI, Drift & UI tests
```
