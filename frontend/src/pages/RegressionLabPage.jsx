import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { getRegressionSurface, predictRegressionOnly } from "../api.js";
import { GlassCard, MandatoryDisclaimer } from "../components/UiPrimitives.jsx";
import { RegressionSurface3D } from "../visualizations/MlLabScenes3D.tsx";

export default function RegressionLabPage({
  evaluations,
  presetsMeta,
  reducedMotion = false,
  force2D = false,
}) {
  const m1 = evaluations?.member1 || {};
  const specs = presetsMeta?.feature_specs || {};
  const inputFeats = m1.input_features || [];

  const [featureX, setFeatureX] = useState(inputFeats[0] || "Hardness");
  const [featureY, setFeatureY] = useState(inputFeats[1] || "Solids");
  const [surface, setSurface] = useState(null);
  const [surfaceLoading, setSurfaceLoading] = useState(false);

  const [inputs, setInputs] = useState(() => {
    const obj = {};
    inputFeats.forEach((f) => {
      obj[f] = String(specs[f]?.default ?? "");
    });
    return obj;
  });
  const [predOut, setPredOut] = useState(null);

  useEffect(() => {
    if (!featureX || !featureY || featureX === featureY) return;
    setSurfaceLoading(true);
    getRegressionSurface(featureX, featureY, null, 16)
      .then(setSurface)
      .catch(() => {})
      .finally(() => setSurfaceLoading(false));
  }, [featureX, featureY]);

  async function handlePredictPh(e) {
    e.preventDefault();
    const sample = { ph: null };
    inputFeats.forEach((f) => {
      const s = (inputs[f] ?? "").trim();
      sample[f] = s === "" ? null : Number(s);
    });
    const out = await predictRegressionOnly(sample);
    setPredOut(out);
  }

  const permData = Object.entries(m1.test_permutation_importance || {}).map(([feature, importance]) => ({
    feature,
    importance: Number(importance.toFixed(4)),
  }));

  const scatterFallback = (
    <div className="h-[340px] p-3">
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart>
          <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
          <XAxis dataKey="actual" name="Actual pH" type="number" domain={[0, 14]} tick={{ fontSize: 10 }} />
          <YAxis dataKey="predicted" name="Predicted pH" type="number" domain={[4, 10]} tick={{ fontSize: 10 }} />
          <Tooltip cursor={{ strokeDasharray: "3 3" }} />
          <Scatter name="Test Samples" data={m1.test_scatter_points || []} fill="#00E5FF" fillOpacity={0.75} />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  );

  return (
    <div className="space-y-6">
      <MandatoryDisclaimer text={presetsMeta?.disclaimer} />

      {/* 3D Interactive Regression Surface */}
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h2 className="text-xl font-bold">3D Regression Laboratory — Surface &amp; Residual Explorer</h2>
            <p className="text-xs opacity-75">
              Interactive 3D predicted pH surface from <code>{m1.selected_model}</code> across two selected independent features;
              remaining 6 features are held at documented training medians.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <label className="flex items-center gap-1.5">
              <span className="opacity-75">X Axis:</span>
              <select
                value={featureX}
                onChange={(e) => {
                  const v = e.target.value;
                  setFeatureX(v);
                  if (v === featureY) setFeatureY(inputFeats.find((f) => f !== v) || "Solids");
                }}
                className="themed-input rounded-lg px-2.5 py-1.5 font-semibold"
              >
                {inputFeats.map((f) => (
                  <option key={f} value={f}>{f}</option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-1.5">
              <span className="opacity-75">Y Axis:</span>
              <select
                value={featureY}
                onChange={(e) => {
                  const v = e.target.value;
                  setFeatureY(v);
                  if (v === featureX) setFeatureX(inputFeats.find((f) => f !== v) || "Hardness");
                }}
                className="themed-input rounded-lg px-2.5 py-1.5 font-semibold"
              >
                {inputFeats.map((f) => (
                  <option key={f} value={f}>{f}</option>
                ))}
              </select>
            </label>
          </div>
        </div>

        {surfaceLoading && !surface ? (
          <div className="h-[380px] flex items-center justify-center text-xs opacity-75">
            Evaluating loaded {m1.selected_model} across 16x16 grid...
          </div>
        ) : (
          <RegressionSurface3D
            surface={surface}
            reducedMotion={reducedMotion}
            force2D={force2D}
            fallback2D={scatterFallback}
          />
        )}

        {surface?.fixed_reference_values && (
          <div className="mt-3 flex flex-wrap gap-2 text-[11px] font-mono opacity-80">
            <span className="font-sans font-semibold text-[#38BDF8]">Held Reference Medians:</span>
            {Object.entries(surface.fixed_reference_values).map(([k, v]) => (
              <span key={k} className="rounded bg-slate-900/50 border border-slate-700/40 px-2 py-0.5">
                {k}={v}
              </span>
            ))}
          </div>
        )}
      </GlassCard>

      {/* Model Comparison Table (MAE, MSE, RMSE, R2) */}
      <GlassCard>
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div>
            <h3 className="text-lg font-bold">Regression Model Benchmark (Unseen Holdout &amp; 5-Fold CV)</h3>
            <p className="text-xs opacity-75">
              Target: <code>{m1.target_feature || "ph"}</code> • Train non-null: {m1.train_non_null_rows} • Test non-null: {m1.test_non_null_rows}
            </p>
          </div>
          <span className="rounded-full bg-cyan-500/15 border border-cyan-500/40 px-3 py-1 text-xs font-bold text-[#00E5FF]">
            Champion: {m1.selected_model}
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-500/20 opacity-75">
                <th className="py-2 text-left">Model</th>
                <th className="py-2 text-left">CV MAE</th>
                <th className="py-2 text-left">CV RMSE</th>
                <th className="py-2 text-left">CV R²</th>
                <th className="py-2 text-left">Test MAE</th>
                <th className="py-2 text-left">Test MSE</th>
                <th className="py-2 text-left">Test RMSE</th>
                <th className="py-2 text-left">Test R²</th>
              </tr>
            </thead>
            <tbody>
              {(m1.comparison || []).map((r) => (
                <tr key={r.model} className={`border-b border-slate-500/10 ${r.model === m1.selected_model ? "bg-cyan-500/10 font-semibold" : ""}`}>
                  <td className="py-2">{r.model}</td>
                  <td className="py-2 font-mono">{r.cv_mae?.toFixed(4)}</td>
                  <td className="py-2 font-mono">{r.cv_rmse?.toFixed(4)}</td>
                  <td className="py-2 font-mono">{r.cv_r2?.toFixed(4)}</td>
                  <td className="py-2 font-mono">{r.test_mae?.toFixed(4)}</td>
                  <td className="py-2 font-mono">{r.test_mse?.toFixed(4)}</td>
                  <td className="py-2 font-mono">{r.test_rmse?.toFixed(4)}</td>
                  <td className="py-2 font-mono">{r.test_r2?.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="mt-4 rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-200">
          <strong>Honest Model Performance Note:</strong> {m1.interpretation_note}
        </div>
      </GlassCard>

      {/* 2D Diagnostic Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <GlassCard>
          <h3 className="font-bold text-sm mb-2">Actual vs Predicted pH (Unseen Holdout)</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart>
                <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                <XAxis dataKey="actual" name="Actual pH" type="number" domain={[0, 14]} tick={{ fontSize: 10 }} />
                <YAxis dataKey="predicted" name="Predicted pH" type="number" domain={[4, 10]} tick={{ fontSize: 10 }} />
                <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                <Scatter name="Test Samples" data={m1.test_scatter_points || []} fill="#00E5FF" fillOpacity={0.75} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <h3 className="font-bold text-sm mb-2">Residual Error Distribution (Test Set)</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={m1.residual_histogram || []}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                <XAxis dataKey="mid" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="count" name="Sample Count" fill="#00E5A0" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>

        <GlassCard>
          <h3 className="font-bold text-sm mb-2">Permutation Feature Importance (RMSE Delta)</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={permData} layout="vertical">
                <CartesianGrid strokeDasharray="3 3" opacity={0.15} />
                <XAxis type="number" tick={{ fontSize: 10 }} />
                <YAxis type="category" dataKey="feature" width={98} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="importance" name="RMSE Importance" fill="#FFB020" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </GlassCard>
      </div>

      {/* Standalone pH Prediction Form */}
      <GlassCard>
        <h3 className="text-lg font-bold mb-1">Interactive pH Prediction Form (8 Inputs)</h3>
        <p className="text-xs opacity-75 mb-4">Runs <code>POST /api/predict/regression</code> using Member 1 saved pipeline.</p>
        <form onSubmit={handlePredictPh} className="space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {inputFeats.map((f) => (
              <div key={f}>
                <label className="block text-xs font-semibold mb-1">{f}</label>
                <input
                  type="text"
                  value={inputs[f] ?? ""}
                  onChange={(e) => setInputs((p) => ({ ...p, [f]: e.target.value }))}
                  className="themed-input w-full rounded-lg px-2.5 py-1.5 text-sm font-mono"
                />
              </div>
            ))}
          </div>
          <button
            type="submit"
            className="rounded-xl bg-[#00E5FF] text-[#030712] px-5 py-2 text-xs font-bold hover:brightness-110 cursor-pointer"
          >
            Predict pH Estimate
          </button>
        </form>

        {predOut && (
          <div className="mt-4 rounded-xl border border-cyan-500/35 bg-cyan-500/10 p-4 text-sm">
            {predOut.valid ? (
              <div>
                <strong>Estimated pH:</strong> <span className="font-mono text-xl text-[#00E5FF]">{predOut.predicted_value.toFixed(3)}</span>{" "}
                <span className="text-xs opacity-75">(Model: {predOut.model_name})</span>
              </div>
            ) : (
              <div className="text-red-400">Errors: {(predOut.errors || []).join(", ")}</div>
            )}
          </div>
        )}
      </GlassCard>
    </div>
  );
}
