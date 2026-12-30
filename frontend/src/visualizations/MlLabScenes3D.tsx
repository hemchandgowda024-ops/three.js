import React, { useEffect, useMemo, useRef, useState } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { Float, Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { SpatialCanvas, SpritePillLabel, createTeardropGeometry, createWaterRippleMaterial } from "./ThreeCore.tsx";

/* ============================================================================
 * 1. 3D Regression Laboratory Surface & Residual Points (Section 9)
 * ============================================================================ */
function RegressionSurfaceInner({
  surface,
  reducedMotion,
  onSelectPoint,
}: {
  surface: any;
  reducedMotion: boolean;
  onSelectPoint?: (pt: any) => void;
}) {
  const xs: number[] = surface?.x_values || [];
  const ys: number[] = surface?.y_values || [];
  const zMat: number[][] = surface?.z_matrix || [];
  const testPts: any[] = surface?.test_points || [];

  const { geom, xRange, yRange, zCenter } = useMemo(() => {
    const nx = xs.length;
    const ny = ys.length;
    if (nx < 2 || ny < 2 || !zMat.length) {
      return {
        geom: new THREE.BufferGeometry(),
        xRange: [0, 1],
        yRange: [0, 1],
        zCenter: 7.0,
      };
    }
    const xMin = xs[0];
    const xMax = xs[nx - 1];
    const yMin = ys[0];
    const yMax = ys[ny - 1];
    const zMin = Number(surface.z_min ?? 6.0);
    const zMax = Number(surface.z_max ?? 8.0);
    const zSpan = Math.max(0.2, zMax - zMin);
    const zMid = (zMin + zMax) * 0.5;

    const positions: number[] = [];
    const colors: number[] = [];
    const indices: number[] = [];

    const cLow = new THREE.Color("#071B2E");
    const cMid = new THREE.Color("#00E5FF");
    const cHigh = new THREE.Color("#00E5A0");
    const tmpColor = new THREE.Color();

    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const xNorm = ((xs[i] - xMin) / Math.max(1e-6, xMax - xMin) - 0.5) * 4.4;
        const yNorm = ((ys[j] - yMin) / Math.max(1e-6, yMax - yMin) - 0.5) * 4.4;
        const zVal = zMat[i][j];
        const zHeight = ((zVal - zMid) / Math.max(1.5, zSpan)) * 1.6;
        positions.push(xNorm, zHeight, yNorm);

        const t = Math.max(0, Math.min(1, (zVal - zMin) / zSpan));
        if (t < 0.5) {
          tmpColor.lerpColors(cLow, cMid, t * 2);
        } else {
          tmpColor.lerpColors(cMid, cHigh, (t - 0.5) * 2);
        }
        colors.push(tmpColor.r, tmpColor.g, tmpColor.b);
      }
    }

    for (let i = 0; i < nx - 1; i++) {
      for (let j = 0; j < ny - 1; j++) {
        const a = i * ny + j;
        const b = (i + 1) * ny + j;
        const c = (i + 1) * ny + (j + 1);
        const d = i * ny + (j + 1);
        indices.push(a, b, d, b, c, d);
      }
    }

    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
    g.setIndex(indices);
    g.computeVertexNormals();

    return { geom: g, xRange: [xMin, xMax], yRange: [yMin, yMax], zCenter: zMid };
  }, [xs, ys, zMat, surface]);

  useEffect(() => {
    return () => geom.dispose();
  }, [geom]);

  const mappedPts = useMemo(() => {
    const [xMin, xMax] = xRange;
    const [yMin, yMax] = yRange;
    return testPts.slice(0, 120).map((pt) => {
      const px = ((pt.x - xMin) / Math.max(1e-6, xMax - xMin) - 0.5) * 4.4;
      const pz = ((pt.y - yMin) / Math.max(1e-6, yMax - yMin) - 0.5) * 4.4;
      const pyActual = Math.max(-1.6, Math.min(1.8, (pt.actual_ph - zCenter) * 0.35));
      const pyPred = Math.max(-1.6, Math.min(1.8, (pt.predicted_ph - zCenter) * 0.35));
      return { ...pt, px, pz, pyActual, pyPred };
    });
  }, [testPts, xRange, yRange, zCenter]);

  return (
    <>
      <ambientLight intensity={0.6} />
      <directionalLight position={[5, 8, 5]} intensity={1.8} color="#E0F7FF" />
      <pointLight position={[0, 2.5, 0]} intensity={1.2} color="#00E5FF" />

      <gridHelper args={[5.2, 12, "#1E293B", "#0F172A"]} position={[0, -1.65, 0]} />

      {/* Predicted pH Surface */}
      <mesh geometry={geom}>
        <meshStandardMaterial vertexColors side={THREE.DoubleSide} transparent opacity={0.78} roughness={0.28} metalness={0.15} />
      </mesh>
      <mesh geometry={geom}>
        <meshBasicMaterial color="#38BDF8" wireframe transparent opacity={0.22} />
      </mesh>

      {/* Actual Test Samples + Residual Stems */}
      {mappedPts.map((pt) => {
        const err = Math.abs(pt.residual);
        const col = err > 2.2 ? "#FF4757" : err > 1.2 ? "#FFB020" : "#00E5A0";
        return (
          <group key={pt.sample_id}>
            <Line
              points={[
                [pt.px, pt.pyPred, pt.pz],
                [pt.px, pt.pyActual, pt.pz],
              ]}
              color={col}
              lineWidth={1}
              transparent
              opacity={0.45}
            />
            <mesh
              position={[pt.px, pt.pyActual, pt.pz]}
              onClick={(e) => {
                e.stopPropagation();
                onSelectPoint?.(pt);
              }}
              onPointerOver={(e) => {
                e.stopPropagation();
                onSelectPoint?.(pt);
              }}
            >
              <sphereGeometry args={[0.048, 10, 10]} />
              <meshStandardMaterial color={col} emissive={col} emissiveIntensity={0.65} />
            </mesh>
          </group>
        );
      })}

      {/* Axis Labels */}
      <SpritePillLabel position={[2.45, -1.55, 0]} text={`X: ${surface?.feature_x || ""}`} accentColor="#00E5FF" scale={0.9} />
      <SpritePillLabel position={[0, -1.55, 2.45]} text={`Y: ${surface?.feature_y || ""}`} accentColor="#38BDF8" scale={0.9} />
      <SpritePillLabel position={[-2.1, 1.4, -2.1]} text="Z: Predicted & Actual pH" accentColor="#00E5A0" scale={0.9} />

      <OrbitControls enablePan={false} minDistance={4.2} maxDistance={11} autoRotate={!reducedMotion} autoRotateSpeed={0.35} />
    </>
  );
}

export function RegressionSurface3D({
  surface,
  reducedMotion = false,
  force2D = false,
  fallback2D,
}: {
  surface: any;
  reducedMotion?: boolean;
  force2D?: boolean;
  fallback2D: React.ReactNode;
}) {
  const [selectedPt, setSelectedPt] = useState<any>(null);

  return (
    <div className="relative w-full h-[380px] rounded-2xl overflow-hidden border border-sky-500/20 bg-[#030712]/65">
      <SpatialCanvas fallback={fallback2D} cameraPosition={[4.6, 3.3, 4.8]} fov={42} reducedMotion={reducedMotion} force2D={force2D} enableBloom={false}>
        <RegressionSurfaceInner surface={surface} reducedMotion={reducedMotion} onSelectPoint={setSelectedPt} />
      </SpatialCanvas>

      <div className="pointer-events-none absolute top-3 left-3 right-3 flex flex-wrap justify-between gap-2 text-[11px]">
        <div className="rounded-xl border border-cyan-500/30 bg-[#071B2E]/90 backdrop-blur-xl px-3 py-1.5 text-slate-200">
          {selectedPt ? (
            <span className="font-mono">
              Sample <strong className="text-[#00E5FF]">#{selectedPt.sample_id}</strong> • Actual pH:{" "}
              <strong>{selectedPt.actual_ph}</strong> • Pred: <strong>{selectedPt.predicted_ph}</strong> • Residual:{" "}
              <strong className={Math.abs(selectedPt.residual) > 2 ? "text-[#FF4757]" : "text-[#00E5A0]"}>
                {selectedPt.residual >= 0 ? "+" : ""}
                {selectedPt.residual}
              </strong>
            </span>
          ) : (
            <span>
              3D Surface: <strong>{surface?.model_name}</strong> predicted pH ({surface?.z_min}–{surface?.z_max}) • Remaining 6 features held at training medians
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * 2. 3D Classification Arena Bars (Section 10)
 * ============================================================================ */
function AnimatedBar({
  x,
  index,
  height,
  color,
  isSelected,
  label,
  valueText,
  onSelect,
}: {
  x: number;
  index: number;
  height: number;
  color: string;
  isSelected: boolean;
  label: string;
  valueText: string;
  onSelect: () => void;
}) {
  const meshRef = useRef<THREE.Mesh>(null);
  const currentH = useRef(0.15);
  const safeH = Math.max(0.25, height);

  useFrame((_, delta) => {
    currentH.current += (safeH - currentH.current) * Math.min(1, delta * 6);
    if (meshRef.current) {
      meshRef.current.scale.y = currentH.current;
      meshRef.current.position.y = currentH.current * 0.5 - 1.1;
    }
  });

  const labelZ = index % 2 === 0 ? 0.55 : 1.05;

  return (
    <group position={[x, 0, 0]}>
      <mesh
        ref={meshRef}
        onClick={(e) => {
          e.stopPropagation();
          onSelect();
        }}
        onPointerOver={() => {
          document.body.style.cursor = "pointer";
        }}
        onPointerOut={() => {
          document.body.style.cursor = "auto";
        }}
      >
        <boxGeometry args={[0.56, 1, 0.56]} />
        <meshPhysicalMaterial
          color={color}
          emissive={color}
          emissiveIntensity={isSelected ? 0.55 : 0.2}
          roughness={0.18}
          metalness={0.25}
          transparent
          opacity={isSelected ? 0.96 : 0.82}
        />
      </mesh>
      <SpritePillLabel
        position={[0, safeH - 0.82, 0]}
        text={valueText}
        accentColor={color}
        scale={0.85}
        onClick={onSelect}
      />
      <SpritePillLabel
        position={[0, -1.32, labelZ]}
        text={label}
        accentColor={isSelected ? "#00E5FF" : "#38BDF8"}
        bgColor={isSelected ? "#00E5FF" : "rgba(7, 27, 46, 0.92)"}
        textColor={isSelected ? "#030712" : "#F8FAFC"}
        scale={0.86}
        onClick={onSelect}
      />
    </group>
  );
}

export function ClassificationArena3D({
  models,
  metricKey,
  selectedModel,
  onSelectModel,
  reducedMotion = false,
  force2D = false,
  fallback2D,
}: {
  models: any[];
  metricKey: string;
  selectedModel: string;
  onSelectModel?: (m: string) => void;
  reducedMotion?: boolean;
  force2D?: boolean;
  fallback2D: React.ReactNode;
}) {
  const shortNames: Record<string, string> = {
    LogisticRegression: "LogReg",
    DecisionTreePruned: "DecTree",
    GaussianNB: "NaiveBayes",
    KNeighborsClassifier: "KNN",
    BaggingClassifier: "Bagging",
    RandomForestClassifier: "RandForest",
    AdaBoostClassifier: "AdaBoost",
    HistGradientBoostingClassifier: "HistGB",
  };

  return (
    <div className="relative w-full h-[360px] rounded-2xl overflow-hidden border border-sky-500/20 bg-[#030712]/65">
      <SpatialCanvas fallback={fallback2D} cameraPosition={[0, 1.85, 6.8]} fov={42} reducedMotion={reducedMotion} force2D={force2D} enableBloom={false}>
        <ambientLight intensity={0.6} />
        <directionalLight position={[4, 7, 5]} intensity={1.9} color="#E0F7FF" />
        <pointLight position={[0, 2, 2]} intensity={1.5} color="#00E5FF" />

        <gridHelper args={[9, 14, "#1E293B", "#0F172A"]} position={[0, -1.1, 0]} />

        {models.map((m, i) => {
          const val = Number(m[metricKey] ?? 0);
          const normH = Math.max(0.32, Math.min(2.6, val * 3.2));
          const x = (i - (models.length - 1) / 2) * 1.02;
          const isChampion = m.model === selectedModel;
          const color = isChampion ? "#00E5A0" : val >= 0.62 ? "#00E5FF" : val >= 0.55 ? "#38BDF8" : "#8B5CF6";
          return (
            <AnimatedBar
              key={m.model}
              x={x}
              index={i}
              height={normH}
              color={color}
              isSelected={isChampion}
              label={shortNames[m.model] || m.model}
              valueText={val.toFixed(3)}
              onSelect={() => onSelectModel?.(m.model)}
            />
          );
        })}

        <OrbitControls enablePan={false} minDistance={4.5} maxDistance={11} />
      </SpatialCanvas>
    </div>
  );
}

/* ============================================================================
 * 3. 3D Holographic Anomaly Radar (Section 11 — InstancedMesh PCA Space)
 * ============================================================================ */
function AnomalyRadarInner({
  points,
  selectedId,
  projectedUserSample,
  onSelectSample,
  reducedMotion,
}: {
  points: any[];
  selectedId: number | null;
  projectedUserSample: { pc1: number; pc2: number; pc3: number; is_anomaly?: boolean } | null;
  onSelectSample: (pt: any) => void;
  reducedMotion: boolean;
}) {
  const normalRef = useRef<THREE.InstancedMesh>(null);
  const anomRef = useRef<THREE.InstancedMesh>(null);
  const sweepRef = useRef<THREE.Mesh>(null);

  const { normalPts, anomPts } = useMemo(() => {
    const norm: any[] = [];
    const anom: any[] = [];
    points.forEach((p) => {
      if (p.is_anomaly) anom.push(p);
      else norm.push(p);
    });
    return { normalPts: norm, anomPts: anom };
  }, [points]);

  useEffect(() => {
    const dummy = new THREE.Object3D();
    if (normalRef.current) {
      normalPts.forEach((p, i) => {
        dummy.position.set(p.pc1 * 0.9, p.pc3 * 0.7, p.pc2 * 0.9);
        const s = p.sample_id === selectedId ? 1.9 : 1.0;
        dummy.scale.setScalar(s);
        dummy.updateMatrix();
        normalRef.current!.setMatrixAt(i, dummy.matrix);
      });
      normalRef.current.instanceMatrix.needsUpdate = true;
    }
    if (anomRef.current) {
      anomPts.forEach((p, i) => {
        dummy.position.set(p.pc1 * 0.9, p.pc3 * 0.7, p.pc2 * 0.9);
        const s = p.sample_id === selectedId ? 2.1 : 1.35;
        dummy.scale.setScalar(s);
        dummy.updateMatrix();
        anomRef.current!.setMatrixAt(i, dummy.matrix);
      });
      anomRef.current.instanceMatrix.needsUpdate = true;
    }
  }, [normalPts, anomPts, selectedId]);

  useFrame((_, delta) => {
    if (!reducedMotion && sweepRef.current) {
      sweepRef.current.rotation.z -= delta * 0.65;
    }
  });

  const selectedPt = useMemo(() => points.find((p) => p.sample_id === selectedId), [points, selectedId]);
  const beaconPos: [number, number, number] | null = selectedPt
    ? [selectedPt.pc1 * 0.9, selectedPt.pc3 * 0.7, selectedPt.pc2 * 0.9]
    : projectedUserSample
    ? [projectedUserSample.pc1 * 0.9, projectedUserSample.pc3 * 0.7, projectedUserSample.pc2 * 0.9]
    : null;

  return (
    <>
      <ambientLight intensity={0.55} />
      <pointLight position={[0, 3, 0]} intensity={1.8} color="#00E5FF" />

      {/* Holographic radar rings */}
      {[1.2, 2.4, 3.6, 4.8].map((r, idx) => (
        <mesh key={idx} rotation={[-Math.PI / 2, 0, 0]} position={[0, -1.6, 0]}>
          <ringGeometry args={[r - 0.02, r, 72]} />
          <meshBasicMaterial color="#00E5FF" transparent opacity={idx === 3 ? 0.45 : 0.2} side={THREE.DoubleSide} />
        </mesh>
      ))}
      <mesh ref={sweepRef} rotation={[-Math.PI / 2, 0, 0]} position={[0, -1.58, 0]}>
        <circleGeometry args={[4.8, 48, 0, Math.PI / 4]} />
        <meshBasicMaterial color="#00E5FF" transparent opacity={0.14} side={THREE.DoubleSide} />
      </mesh>

      {/* Typical samples (Cyan) */}
      <instancedMesh
        ref={normalRef}
        args={[undefined, undefined, Math.max(1, normalPts.length)]}
        onClick={(e) => {
          e.stopPropagation();
          if (e.instanceId !== undefined && normalPts[e.instanceId]) {
            onSelectSample(normalPts[e.instanceId]);
          }
        }}
      >
        <sphereGeometry args={[0.055, 10, 10]} />
        <meshStandardMaterial color="#00E5FF" emissive="#00E5FF" emissiveIntensity={0.45} transparent opacity={0.78} />
      </instancedMesh>

      {/* Detected Anomalies (Alert Red) */}
      <instancedMesh
        ref={anomRef}
        args={[undefined, undefined, Math.max(1, anomPts.length)]}
        onClick={(e) => {
          e.stopPropagation();
          if (e.instanceId !== undefined && anomPts[e.instanceId]) {
            onSelectSample(anomPts[e.instanceId]);
          }
        }}
      >
        <sphereGeometry args={[0.075, 12, 12]} />
        <meshStandardMaterial color="#FF4757" emissive="#FF4757" emissiveIntensity={1.1} />
      </instancedMesh>

      {/* Highlighted selected sample beacon */}
      {beaconPos && (
        <group position={beaconPos}>
          <mesh>
            <sphereGeometry args={[0.14, 16, 16]} />
            <meshBasicMaterial color="#FFB020" wireframe />
          </mesh>
          <Line
            points={[
              [0, -beaconPos[1] - 1.6, 0],
              [0, 0, 0],
            ]}
            color="#FFB020"
            lineWidth={1.5}
          />
        </group>
      )}

      <OrbitControls enablePan={false} minDistance={3.5} maxDistance={13} autoRotate={!reducedMotion} autoRotateSpeed={0.25} />
    </>
  );
}

export function AnomalyRadar3D({
  points,
  selectedId,
  projectedUserSample = null,
  onSelectSample,
  reducedMotion = false,
  force2D = false,
  fallback2D,
}: {
  points: any[];
  selectedId: number | null;
  projectedUserSample?: any;
  onSelectSample: (pt: any) => void;
  reducedMotion?: boolean;
  force2D?: boolean;
  fallback2D: React.ReactNode;
}) {
  return (
    <div className="relative w-full h-[420px] rounded-2xl overflow-hidden border border-sky-500/20 bg-[#030712]/70">
      <SpatialCanvas fallback={fallback2D} cameraPosition={[0, 3.8, 7.6]} fov={42} reducedMotion={reducedMotion} force2D={force2D} enableBloom={!reducedMotion}>
        <AnomalyRadarInner
          points={points}
          selectedId={selectedId}
          projectedUserSample={projectedUserSample}
          onSelectSample={onSelectSample}
          reducedMotion={reducedMotion}
        />
      </SpatialCanvas>

      <div className="pointer-events-none absolute bottom-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <span className="rounded-lg bg-[#030712]/85 border border-cyan-500/30 px-2.5 py-1 text-slate-300">
          Statistical Feature Space (PCA 3D) — Not a geographical map
        </span>
        <div className="flex items-center gap-3 rounded-lg bg-[#030712]/85 border border-slate-600/30 px-2.5 py-1">
          <span className="flex items-center gap-1 text-[#00E5FF]">● Typical Sample</span>
          <span className="flex items-center gap-1 text-[#FF4757]">● IsolationForest Anomaly</span>
          <span className="flex items-center gap-1 text-[#FFB020]">◉ Selected</span>
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * 4. 3D Water Profile Clustering (Section 12 — K-Means, DBSCAN, Centroids)
 * ============================================================================ */
const CLUSTER_PALETTE = ["#00E5FF", "#00E5A0", "#8B5CF6", "#FFB020", "#38BDF8", "#EC4899"];

function CameraTransitionRig({ targetPos }: { targetPos: [number, number, number] | null }) {
  const { camera } = useThree();
  const vec = useMemo(() => new THREE.Vector3(), []);
  useFrame((_, delta) => {
    if (!targetPos) return;
    vec.set(targetPos[0], targetPos[1], targetPos[2]);
    if (camera.position.distanceTo(vec) > 0.08) {
      camera.position.lerp(vec, Math.min(1, delta * 3.5));
      camera.lookAt(0, 0, 0);
    }
  });
  return null;
}

function ClusteringSpaceInner({
  points,
  centroids,
  algorithm,
  visibleClusters,
  selectedSamplePca,
  onSelectPoint,
  cameraPreset,
  reducedMotion,
}: {
  points: any[];
  centroids: any[];
  algorithm: "kmeans" | "dbscan";
  visibleClusters: Record<number, boolean>;
  selectedSamplePca: { pc1: number; pc2: number; pc3: number } | null;
  onSelectPoint: (pt: any) => void;
  cameraPreset: [number, number, number] | null;
  reducedMotion: boolean;
}) {
  const meshRef = useRef<THREE.InstancedMesh>(null);

  const filteredPts = useMemo(() => {
    return points.filter((p) => {
      const cid = algorithm === "kmeans" ? p.kmeans_cluster : p.dbscan_cluster;
      return visibleClusters[cid] !== false;
    });
  }, [points, algorithm, visibleClusters]);

  useEffect(() => {
    if (!meshRef.current) return;
    const dummy = new THREE.Object3D();
    const col = new THREE.Color();
    filteredPts.forEach((p, i) => {
      const cid = algorithm === "kmeans" ? p.kmeans_cluster : p.dbscan_cluster;
      dummy.position.set(p.pc1 * 0.9, p.pc3 * 0.85, p.pc2 * 0.9);
      dummy.scale.setScalar(cid === -1 ? 0.75 : 1.0);
      dummy.updateMatrix();
      meshRef.current!.setMatrixAt(i, dummy.matrix);

      if (cid === -1) col.set("#FF4757");
      else col.set(CLUSTER_PALETTE[cid % CLUSTER_PALETTE.length]);
      meshRef.current!.setColorAt(i, col);
    });
    meshRef.current.instanceMatrix.needsUpdate = true;
    if (meshRef.current.instanceColor) meshRef.current.instanceColor.needsUpdate = true;
  }, [filteredPts, algorithm]);

  return (
    <>
      <ambientLight intensity={0.65} />
      <directionalLight position={[5, 6, 4]} intensity={1.6} color="#E0F7FF" />
      <CameraTransitionRig targetPos={cameraPreset} />

      <gridHelper args={[9, 14, "#1E293B", "#0F172A"]} position={[0, -2.0, 0]} />

      <instancedMesh
        ref={meshRef}
        args={[undefined, undefined, Math.max(1, filteredPts.length)]}
        onClick={(e) => {
          e.stopPropagation();
          if (e.instanceId !== undefined && filteredPts[e.instanceId]) {
            onSelectPoint(filteredPts[e.instanceId]);
          }
        }}
      >
        <sphereGeometry args={[0.058, 10, 10]} />
        <meshStandardMaterial roughness={0.25} metalness={0.1} />
      </instancedMesh>

      {/* K-Means Cluster Centroids */}
      {algorithm === "kmeans" &&
        centroids.map((c) => {
          if (visibleClusters[c.cluster_id] === false) return null;
          const col = CLUSTER_PALETTE[c.cluster_id % CLUSTER_PALETTE.length];
          return (
            <group key={c.cluster_id} position={[c.pc1 * 0.9, c.pc3 * 0.85, c.pc2 * 0.9]}>
              <mesh>
                <octahedronGeometry args={[0.2, 0]} />
                <meshStandardMaterial color={col} emissive={col} emissiveIntensity={1.2} wireframe />
              </mesh>
              <SpritePillLabel
                position={[0, 0.36, 0]}
                text={`Centroid ${c.cluster_id}`}
                accentColor={col}
                scale={0.85}
              />
            </group>
          );
        })}

      {/* Current User Sample Position */}
      {selectedSamplePca && (
        <group position={[selectedSamplePca.pc1 * 0.9, selectedSamplePca.pc3 * 0.85, selectedSamplePca.pc2 * 0.9]}>
          <mesh>
            <sphereGeometry args={[0.14, 16, 16]} />
            <meshStandardMaterial color="#FFFFFF" emissive="#FFB020" emissiveIntensity={1.4} />
          </mesh>
          <SpritePillLabel
            position={[0, 0.32, 0]}
            text="Selected Sample"
            accentColor="#FFB020"
            bgColor="#FFB020"
            textColor="#030712"
            scale={0.85}
          />
        </group>
      )}

      <OrbitControls enablePan={false} minDistance={3.5} maxDistance={14} autoRotate={!reducedMotion && !cameraPreset} autoRotateSpeed={0.22} />
    </>
  );
}

export function ClusteringSpace3D({
  points,
  centroids,
  algorithm,
  visibleClusters,
  selectedSamplePca = null,
  onSelectPoint,
  cameraPreset = null,
  reducedMotion = false,
  force2D = false,
  fallback2D,
}: {
  points: any[];
  centroids: any[];
  algorithm: "kmeans" | "dbscan";
  visibleClusters: Record<number, boolean>;
  selectedSamplePca?: any;
  onSelectPoint: (pt: any) => void;
  cameraPreset?: [number, number, number] | null;
  reducedMotion?: boolean;
  force2D?: boolean;
  fallback2D: React.ReactNode;
}) {
  return (
    <div className="relative w-full h-[430px] rounded-2xl overflow-hidden border border-sky-500/20 bg-[#030712]/70">
      <SpatialCanvas fallback={fallback2D} cameraPosition={[4.8, 3.4, 5.4]} fov={42} reducedMotion={reducedMotion} force2D={force2D} enableBloom={false}>
        <ClusteringSpaceInner
          points={points}
          centroids={centroids}
          algorithm={algorithm}
          visibleClusters={visibleClusters}
          selectedSamplePca={selectedSamplePca}
          onSelectPoint={onSelectPoint}
          cameraPreset={cameraPreset}
          reducedMotion={reducedMotion}
        />
      </SpatialCanvas>
    </div>
  );
}

/* ============================================================================
 * 5. 3D Association Rule Knowledge Graph (Section 13)
 * ============================================================================ */
function AssociationGraphInner({
  rules,
  itemSupports,
  selectedRuleIdx,
  onSelectRule,
  reducedMotion,
}: {
  rules: any[];
  itemSupports: Record<string, number>;
  selectedRuleIdx: number | null;
  onSelectRule: (idx: number) => void;
  reducedMotion: boolean;
}) {
  const groupRef = useRef<THREE.Group>(null);

  const { nodes, edges } = useMemo(() => {
    const labelSet = new Set<string>();
    rules.slice(0, 32).forEach((r) => {
      labelSet.add(r.antecedent);
      labelSet.add(r.consequent);
    });
    const labels = Array.from(labelSet);
    const posMap: Record<string, THREE.Vector3> = {};
    const golden = Math.PI * (3 - Math.sqrt(5));
    labels.forEach((lbl, i) => {
      const y = labels.length > 1 ? 1 - (i / (labels.length - 1)) * 2 : 0;
      const radiusAtY = Math.sqrt(Math.max(0, 1 - y * y));
      const theta = golden * i;
      const R = lbl.startsWith("Potability") ? 0.65 : 2.75;
      posMap[lbl] = new THREE.Vector3(Math.cos(theta) * radiusAtY * R, y * 1.9, Math.sin(theta) * radiusAtY * R);
    });

    const nodeObjs = labels.map((lbl) => {
      const parts = lbl.split(" & ");
      const sup = parts.length === 1 ? itemSupports[lbl] ?? 0.25 : Math.min(...parts.map((p) => itemSupports[p] ?? 0.12));
      return {
        label: lbl,
        pos: posMap[lbl],
        size: 0.11 + Math.min(0.18, sup * 0.38),
        isTarget: lbl.includes("Potability=1") ? "potable" : lbl.includes("Potability=0") ? "nonpot" : "feature",
      };
    });

    const edgeObjs = rules.slice(0, 32).map((r, idx) => {
      const p1 = posMap[r.antecedent];
      const p2 = posMap[r.consequent];
      const mid = p1.clone().lerp(p2, 0.5);
      mid.y += 0.22;
      const curve = new THREE.QuadraticBezierCurve3(p1, mid, p2);
      const thickness = 0.008 + Math.min(0.032, (r.support || 0.04) * 0.24);
      const geom = new THREE.TubeGeometry(curve, 16, thickness, 6, false);
      const color = r.lift >= 1.2 ? "#00E5A0" : r.lift >= 1.08 ? "#00E5FF" : "#8B5CF6";
      const opacity = Math.max(0.25, Math.min(0.95, r.confidence || 0.6));
      return { idx, rule: r, geom, color, opacity };
    });

    return { nodes: nodeObjs, edges: edgeObjs };
  }, [rules, itemSupports]);

  useEffect(() => {
    return () => {
      edges.forEach((e) => e.geom.dispose());
    };
  }, [edges]);

  useFrame((_, delta) => {
    if (!reducedMotion && groupRef.current) {
      groupRef.current.rotation.y += delta * 0.08;
    }
  });

  return (
    <>
      <ambientLight intensity={0.65} />
      <pointLight position={[2, 4, 3]} intensity={1.8} color="#00E5FF" />

      <group ref={groupRef}>
        {edges.map((e) => {
          const active = selectedRuleIdx === e.idx;
          return (
            <mesh
              key={e.idx}
              geometry={e.geom}
              onClick={(ev) => {
                ev.stopPropagation();
                onSelectRule(e.idx);
              }}
              onPointerOver={() => {
                document.body.style.cursor = "pointer";
              }}
              onPointerOut={() => {
                document.body.style.cursor = "auto";
              }}
            >
              <meshBasicMaterial
                color={active ? "#FFB020" : e.color}
                transparent
                opacity={active ? 1.0 : e.opacity}
              />
            </mesh>
          );
        })}

        {nodes.map((n, idx) => {
          const col = n.isTarget === "potable" ? "#00E5A0" : n.isTarget === "nonpot" ? "#FF4757" : "#38BDF8";
          const activeRule = selectedRuleIdx !== null ? rules[selectedRuleIdx] : null;
          const isInActiveRule = activeRule && (activeRule.antecedent === n.label || activeRule.consequent === n.label);
          const showLabel = n.isTarget !== "feature" || isInActiveRule || idx < 9;
          return (
            <group key={n.label} position={n.pos}>
              <mesh>
                <sphereGeometry args={[isInActiveRule ? n.size * 1.35 : n.size, 18, 18]} />
                <meshStandardMaterial color={col} emissive={col} emissiveIntensity={isInActiveRule ? 1.25 : 0.75} roughness={0.2} />
              </mesh>
              {showLabel && (
                <SpritePillLabel
                  position={[0, n.size + 0.22, 0]}
                  text={n.label}
                  accentColor={isInActiveRule ? "#FFB020" : col}
                  scale={isInActiveRule ? 0.92 : 0.72}
                />
              )}
            </group>
          );
        })}
      </group>

      <OrbitControls enablePan={false} minDistance={3.8} maxDistance={11} />
    </>
  );
}

export function AssociationGraph3D({
  rules,
  itemSupports,
  selectedRuleIdx,
  onSelectRule,
  reducedMotion = false,
  force2D = false,
  fallback2D,
}: {
  rules: any[];
  itemSupports: Record<string, number>;
  selectedRuleIdx: number | null;
  onSelectRule: (idx: number) => void;
  reducedMotion?: boolean;
  force2D?: boolean;
  fallback2D: React.ReactNode;
}) {
  return (
    <div className="relative w-full h-[430px] rounded-2xl overflow-hidden border border-sky-500/20 bg-[#030712]/70">
      <SpatialCanvas fallback={fallback2D} cameraPosition={[0, 1.5, 6.8]} fov={42} reducedMotion={reducedMotion} force2D={force2D} enableBloom={false}>
        <AssociationGraphInner
          rules={rules}
          itemSupports={itemSupports}
          selectedRuleIdx={selectedRuleIdx}
          onSelectRule={onSelectRule}
          reducedMotion={reducedMotion}
        />
      </SpatialCanvas>
      <div className="pointer-events-none absolute bottom-3 left-3 right-3 flex flex-wrap justify-between gap-2 text-[10.5px] text-slate-300">
        <span className="rounded-lg bg-[#030712]/85 border border-slate-600/35 px-2.5 py-1">
          Node size = Frequency • Thickness = Support • Color = Lift • Opacity = Confidence
        </span>
        <span className="rounded-lg bg-[#030712]/85 border border-amber-500/35 px-2.5 py-1 text-amber-300">
          Click any edge to inspect rule • Association ≠ Causation
        </span>
      </div>
    </div>
  );
}

/* ============================================================================
 * 6. 3D Dual Droplet What-If Comparison (Section 14)
 * ============================================================================ */
function DualDropletInner({
  leftColor,
  rightColor,
  reducedMotion,
}: {
  leftColor: string;
  rightColor: string;
  reducedMotion: boolean;
}) {
  const dropGeom = useMemo(() => createTeardropGeometry(0.9, 48), []);
  const rippleL = useMemo(() => createWaterRippleMaterial(leftColor), []);
  const rippleR = useMemo(() => createWaterRippleMaterial(rightColor), []);
  const pulseRef = useRef<THREE.Mesh>(null);
  const arcCurve = useMemo(
    () => new THREE.QuadraticBezierCurve3(new THREE.Vector3(-1.45, 0.1, 0), new THREE.Vector3(0, 0.95, 0), new THREE.Vector3(1.45, 0.1, 0)),
    []
  );
  const arcGeom = useMemo(() => new THREE.TubeGeometry(arcCurve, 28, 0.015, 8, false), [arcCurve]);

  useEffect(() => {
    return () => {
      dropGeom.dispose();
      rippleL.dispose();
      rippleR.dispose();
      arcGeom.dispose();
    };
  }, [dropGeom, rippleL, rippleR, arcGeom]);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    rippleL.uniforms.uColor.value.set(leftColor);
    rippleR.uniforms.uColor.value.set(rightColor);
    rippleL.uniforms.uTime.value = reducedMotion ? 0 : t;
    rippleR.uniforms.uTime.value = reducedMotion ? 0 : t;
    if (!reducedMotion && pulseRef.current) {
      pulseRef.current.position.copy(arcCurve.getPointAt((t * 0.5) % 1));
    }
  });

  return (
    <>
      <ambientLight intensity={0.5} />
      <directionalLight position={[4, 7, 5]} intensity={2.1} color="#E0F7FF" />
      <pointLight position={[-1.6, 0.4, 1]} intensity={1.8} color={leftColor} />
      <pointLight position={[1.6, 0.4, 1]} intensity={1.8} color={rightColor} />

      <Float speed={reducedMotion ? 0 : 1.4} floatIntensity={0.2}>
        <mesh position={[-1.55, 0.15, 0]} geometry={dropGeom}>
          <meshPhysicalMaterial
            color={leftColor}
            emissive={leftColor}
            emissiveIntensity={0.14}
            transmission={0.9}
            ior={1.333}
            thickness={1.3}
            roughness={0.05}
            transparent
          />
        </mesh>
      </Float>
      <mesh position={[-1.55, -1.45, 0]} rotation={[-Math.PI / 2, 0, 0]} material={rippleL}>
        <planeGeometry args={[2.5, 2.5]} />
      </mesh>

      <Float speed={reducedMotion ? 0 : 1.4} floatIntensity={0.2}>
        <mesh position={[1.55, 0.15, 0]} geometry={dropGeom}>
          <meshPhysicalMaterial
            color={rightColor}
            emissive={rightColor}
            emissiveIntensity={0.18}
            transmission={0.9}
            ior={1.333}
            thickness={1.3}
            roughness={0.05}
            transparent
          />
        </mesh>
      </Float>
      <mesh position={[1.55, -1.45, 0]} rotation={[-Math.PI / 2, 0, 0]} material={rippleR}>
        <planeGeometry args={[2.5, 2.5]} />
      </mesh>

      <mesh geometry={arcGeom}>
        <meshBasicMaterial color="#00E5FF" transparent opacity={0.55} />
      </mesh>
      <mesh ref={pulseRef}>
        <sphereGeometry args={[0.055, 12, 12]} />
        <meshBasicMaterial color="#00E5FF" />
      </mesh>

      <OrbitControls enablePan={false} enableZoom={false} />
    </>
  );
}

export function DualDropletWhatIf3D({
  leftColor,
  rightColor,
  leftLabel,
  rightLabel,
  reducedMotion = false,
  force2D = false,
  fallback2D,
}: {
  leftColor: string;
  rightColor: string;
  leftLabel: string;
  rightLabel: string;
  reducedMotion?: boolean;
  force2D?: boolean;
  fallback2D: React.ReactNode;
}) {
  return (
    <div className="relative w-full h-[300px] rounded-2xl overflow-hidden border border-sky-500/20 bg-[#030712]/65">
      <SpatialCanvas fallback={fallback2D} cameraPosition={[0, 0.7, 5.1]} fov={42} reducedMotion={reducedMotion} force2D={force2D} enableBloom={false}>
        <DualDropletInner leftColor={leftColor} rightColor={rightColor} reducedMotion={reducedMotion} />
      </SpatialCanvas>
      <div className="pointer-events-none absolute bottom-3 left-4 right-4 flex justify-between text-xs font-mono">
        <span className="px-2.5 py-1 rounded-lg bg-[#030712]/80 border border-slate-600/40" style={{ color: leftColor }}>
          Original: {leftLabel}
        </span>
        <span className="px-2.5 py-1 rounded-lg bg-[#030712]/80 border border-cyan-500/40" style={{ color: rightColor }}>
          Modified: {rightLabel}
        </span>
      </div>
    </div>
  );
}

/* ============================================================================
 * 7. 3D MLOps Lifecycle Control Centre (Section 15)
 * ============================================================================ */
function MlopsLifecycleInner({
  stages,
  activeStage,
  onSelectStage,
  reducedMotion,
}: {
  stages: { name: string }[];
  activeStage: number;
  onSelectStage: (idx: number) => void;
  reducedMotion: boolean;
}) {
  const pulseRef = useRef<THREE.Mesh>(null);
  const nodePositions = useMemo(
    () =>
      stages.map((_, i) => {
        const t = i / Math.max(1, stages.length - 1);
        const x = (t - 0.5) * 7.6;
        const y = Math.sin(t * Math.PI) * 1.15 - 0.25;
        const z = (i % 2 === 0 ? 0.35 : -0.35);
        return new THREE.Vector3(x, y, z);
      }),
    [stages]
  );

  const curve = useMemo(() => new THREE.CatmullRomCurve3(nodePositions), [nodePositions]);
  const tubeGeom = useMemo(() => new THREE.TubeGeometry(curve, 64, 0.022, 8, false), [curve]);

  useEffect(() => () => tubeGeom.dispose(), [tubeGeom]);

  useFrame(({ clock }) => {
    if (!reducedMotion && pulseRef.current) {
      pulseRef.current.position.copy(curve.getPointAt((clock.getElapsedTime() * 0.18) % 1));
    }
  });

  return (
    <>
      <ambientLight intensity={0.6} />
      <directionalLight position={[4, 6, 5]} intensity={1.8} color="#E0F7FF" />
      <pointLight position={[0, 1.5, 2]} intensity={1.4} color="#00E5FF" />

      <mesh geometry={tubeGeom}>
        <meshBasicMaterial color="#38BDF8" transparent opacity={0.45} />
      </mesh>
      <mesh ref={pulseRef}>
        <sphereGeometry args={[0.075, 12, 12]} />
        <meshBasicMaterial color="#00E5A0" />
      </mesh>

      {stages.map((st, idx) => {
        const active = idx === activeStage;
        const pos = nodePositions[idx];
        const col = active ? "#00E5A0" : "#00E5FF";
        return (
          <group key={st.name} position={pos}>
            <mesh
              onClick={(e) => {
                e.stopPropagation();
                onSelectStage(idx);
              }}
              onPointerOver={() => {
                document.body.style.cursor = "pointer";
              }}
              onPointerOut={() => {
                document.body.style.cursor = "auto";
              }}
            >
              <icosahedronGeometry args={[active ? 0.28 : 0.2, 1]} />
              <meshStandardMaterial color={col} emissive={col} emissiveIntensity={active ? 1.1 : 0.45} roughness={0.2} metalness={0.3} />
            </mesh>
            <SpritePillLabel
              position={[0, active ? -0.48 : -0.4, 0]}
              text={`${idx + 1}. ${st.name}`}
              accentColor={active ? "#00E5A0" : "#38BDF8"}
              bgColor={active ? "#00E5A0" : "rgba(3, 7, 18, 0.88)"}
              textColor={active ? "#030712" : "#F8FAFC"}
              scale={active ? 0.96 : 0.84}
              onClick={() => onSelectStage(idx)}
            />
          </group>
        );
      })}

      <OrbitControls enablePan={false} enableZoom={false} />
    </>
  );
}

export function MlopsLifecycle3D({
  stages,
  activeStage,
  onSelectStage,
  reducedMotion = false,
  force2D = false,
  fallback2D,
}: {
  stages: { name: string }[];
  activeStage: number;
  onSelectStage: (idx: number) => void;
  reducedMotion?: boolean;
  force2D?: boolean;
  fallback2D: React.ReactNode;
}) {
  return (
    <div className="relative w-full h-[250px] rounded-2xl overflow-hidden border border-sky-500/20 bg-[#030712]/65">
      <SpatialCanvas fallback={fallback2D} cameraPosition={[0, 1.35, 7.2]} fov={42} reducedMotion={reducedMotion} force2D={force2D} enableBloom={false}>
        <MlopsLifecycleInner stages={stages} activeStage={activeStage} onSelectStage={onSelectStage} reducedMotion={reducedMotion} />
      </SpatialCanvas>
    </div>
  );
}
