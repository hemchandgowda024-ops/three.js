export type SamplePayload = Record<string, number | string | null>;

async function apiJson<T = any>(url: string, options: RequestInit = {}): Promise<{ ok: boolean; status: number; data: T }> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json();
  return { ok: res.ok, status: res.status, data };
}

export async function getHealth() {
  const { ok, data } = await apiJson("/api/health");
  if (!ok) throw new Error(data.detail || "Backend health check failed");
  return data;
}

export async function getDatasetSummary() {
  const { ok, data } = await apiJson("/api/dataset/summary");
  if (!ok) throw new Error(data.detail || "Failed to load dataset intelligence");
  return data;
}

export async function getDatasetRecords(params: Record<string, string | number | boolean> = {}) {
  const cleanParams: Record<string, string> = {};
  Object.entries(params).forEach(([k, v]) => {
    cleanParams[k] = String(v);
  });
  const qs = new URLSearchParams(cleanParams).toString();
  const { ok, data } = await apiJson(`/api/dataset/records?${qs}`);
  if (!ok) throw new Error(data.detail || "Failed to fetch dataset records");
  return data;
}

export async function getPresetsAndSpecs() {
  const { ok, data } = await apiJson("/api/presets");
  if (!ok) throw new Error(data.detail || "Failed to load feature specs & presets");
  return data;
}

export async function getEvaluations() {
  const { ok, data } = await apiJson("/api/evaluations");
  if (!ok) throw new Error(data.detail || "Failed to load evaluations");
  return data;
}

export async function analyzeWaterSample(
  sample: SamplePayload,
  { saveToHistory = true, sourceTag = "water_sample_analyzer" }: { saveToHistory?: boolean; sourceTag?: string } = {}
) {
  const { status, data } = await apiJson("/api/predict/analyze", {
    method: "POST",
    body: JSON.stringify({ sample, save_to_history: saveToHistory, source_tag: sourceTag }),
  });
  if (status >= 500) throw new Error(data.detail || "Analysis server error");
  return data;
}

export async function predictRegressionOnly(sample: SamplePayload) {
  const { status, data } = await apiJson("/api/predict/regression", {
    method: "POST",
    body: JSON.stringify(sample),
  });
  if (status >= 500) throw new Error(data.detail || "Regression endpoint error");
  return data;
}

export async function predictConsensus(sample: SamplePayload) {
  const { status, data } = await apiJson("/api/predict/consensus", {
    method: "POST",
    body: JSON.stringify(sample),
  });
  if (status >= 500) throw new Error(data.detail || "Consensus endpoint error");
  return data;
}

export async function computeSimilarityNeighbors(sample: SamplePayload, topK = 6) {
  const { status, data } = await apiJson(`/api/dataset/similarity?top_k=${topK}`, {
    method: "POST",
    body: JSON.stringify(sample),
  });
  if (status >= 500) throw new Error(data.detail || "Similarity endpoint error");
  return data;
}

export async function getConceptLearning() {
  const { ok, data } = await apiJson("/api/ml/concept-learning");
  if (!ok) throw new Error(data.detail || "Concept learning endpoint failed");
  return data;
}

export async function getSyllabusCoverage() {
  const { ok, data } = await apiJson("/api/syllabus");
  if (!ok) throw new Error(data.detail || "Syllabus coverage endpoint failed");
  return data;
}

export async function triggerMlopsRetrain() {
  const { ok, data } = await apiJson("/api/mlops/retrain", { method: "POST" });
  if (!ok) throw new Error(data.detail || "MLOps retrain endpoint failed");
  return data;
}

export async function runWhatIfSimulation(baseline: SamplePayload, modified: SamplePayload, sweepFeature = "ph") {
  const { status, data } = await apiJson("/api/predict/what-if", {
    method: "POST",
    body: JSON.stringify({ baseline, modified, sweep_feature: sweepFeature }),
  });
  if (status >= 500) throw new Error(data.detail || "What-if simulation error");
  return data;
}

export async function runBatchCsvText(csvText: string) {
  const { ok, data } = await apiJson("/api/batch", {
    method: "POST",
    body: JSON.stringify({ csv_text: csvText }),
  });
  if (!ok) throw new Error(data.detail || "Batch CSV screening failed");
  return data;
}

export async function runHoldoutBatch(limit = 25) {
  const { ok, data } = await apiJson(`/api/batch/holdout?limit=${limit}`);
  if (!ok) throw new Error(data.detail || "Holdout batch failed");
  return data;
}

export async function getHistory(limit = 50) {
  const { ok, data } = await apiJson(`/api/history?limit=${limit}`);
  if (!ok) throw new Error(data.detail || "Failed to fetch sample history");
  return data;
}

export async function getReport(sampleUid: string) {
  const { ok, data } = await apiJson(`/api/report/${encodeURIComponent(sampleUid)}`);
  if (!ok) throw new Error(data.detail || "Failed to load report");
  return data;
}

export async function deleteHistory(sampleUid: string) {
  const { ok, data } = await apiJson(`/api/history/${encodeURIComponent(sampleUid)}`, {
    method: "DELETE",
  });
  if (!ok) throw new Error(data.detail || "Failed to delete history item");
  return data;
}

export async function getRegressionSurface(
  featureX: string,
  featureY: string,
  baseline: SamplePayload | null = null,
  gridSize = 16
) {
  const { ok, data } = await apiJson("/api/predict/regression-surface", {
    method: "POST",
    body: JSON.stringify({
      feature_x: featureX,
      feature_y: featureY,
      baseline,
      grid_size: gridSize,
    }),
  });
  if (!ok) throw new Error(data.detail || "Failed to compute 3D regression surface");
  return data;
}

export async function getAnomaly3D() {
  const { ok, data } = await apiJson("/api/ml/anomaly-3d");
  if (!ok) throw new Error(data.detail || "Failed to load 3D anomaly PCA space");
  return data;
}

export async function getClustering3D(eps = 1.8) {
  const { ok, data } = await apiJson(`/api/ml/clustering-3d?eps=${eps}`);
  if (!ok) throw new Error(data.detail || "Failed to load 3D clustering PCA space");
  return data;
}

export async function projectSampleToPca(sample: SamplePayload) {
  const { status, data } = await apiJson("/api/ml/project-pca", {
    method: "POST",
    body: JSON.stringify(sample),
  });
  if (status >= 500) throw new Error(data.detail || "PCA projection error");
  return data;
}

export async function getAprioriNetwork(minSupport = 0.03, minConfidence = 0.5, minLift = 1.01) {
  const { ok, data } = await apiJson(
    `/api/ml/apriori?min_support=${minSupport}&min_confidence=${minConfidence}&min_lift=${minLift}`
  );
  if (!ok) throw new Error(data.detail || "Failed to mine Apriori rules");
  return data;
}
