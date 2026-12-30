import React, { useEffect, useMemo, useRef, useState } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import { Float, OrbitControls, Sparkles } from "@react-three/drei";
import * as THREE from "three";
import {
  SpatialCanvas,
  SpritePillLabel,
  createLightRayMaterial,
  createScanRingMaterial,
  createTeardropGeometry,
  createWaterRippleMaterial,
  useLowPowerDevice,
} from "./ThreeCore.tsx";

export interface TwinNodeTelemetry {
  feature: string;
  label: string;
  shortLabel: string;
  value: number | null;
  unit: string;
  datasetMean: number;
  datasetMedian: number;
  percentile: number;
  zScore: number;
  isTail: boolean;
  description: string;
  modelContribution: number | null;
}

const SHORT_LABELS: Record<string, string> = {
  ph: "pH",
  Hardness: "Hardness",
  Solids: "Solids",
  Chloramines: "Chloramines",
  Sulfate: "Sulfate",
  Conductivity: "Conductivity",
  Organic_carbon: "Org. Carbon",
  Trihalomethanes: "THMs",
  Turbidity: "Turbidity",
};

export function formatMetricValue(val: number | null | undefined, feature: string): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "Imputed";
  if (feature === "Solids") return Math.round(val).toLocaleString();
  if (feature === "Conductivity" || feature === "Sulfate" || feature === "Hardness") return val.toFixed(1);
  return val.toFixed(2);
}

export function formatOrdinal(n: number): string {
  const v = Math.round(n);
  const mod100 = v % 100;
  if (mod100 >= 11 && mod100 <= 13) return `${v}th`;
  switch (v % 10) {
    case 1:
      return `${v}st`;
    case 2:
      return `${v}nd`;
    case 3:
      return `${v}rd`;
    default:
      return `${v}th`;
  }
}

export function resolveScreeningColor(
  priorityLevel?: string | null,
  isAnomaly?: boolean | null,
  hasResult = false
): string {
  if (!hasResult) return "#00E5FF"; // Neutral / unclassified
  if (isAnomaly || priorityLevel === "High review priority") return "#FF4757"; // Anomaly / High-priority
  if (priorityLevel === "Further review recommended") return "#FFB020"; // Additional review
  if (priorityLevel === "Routine review") return "#00E5A0"; // No anomaly detected
  return "#00E5FF";
}

function EnergyTrail({
  start,
  end,
  color,
  highlighted,
  reducedMotion,
}: {
  start: THREE.Vector3;
  end: THREE.Vector3;
  color: string;
  highlighted: boolean;
  reducedMotion: boolean;
}) {
  const pulseRef = useRef<THREE.Mesh>(null);
  const { curve, tubeGeom } = useMemo(() => {
    const mid = start.clone().lerp(end, 0.5);
    mid.y += 0.28;
    const c = new THREE.QuadraticBezierCurve3(start, mid, end);
    const g = new THREE.TubeGeometry(c, 22, highlighted ? 0.016 : 0.009, 8, false);
    return { curve: c, tubeGeom: g };
  }, [start, end, highlighted]);

  useEffect(() => {
    return () => tubeGeom.dispose();
  }, [tubeGeom]);

  useFrame(({ clock }) => {
    if (reducedMotion || !pulseRef.current) return;
    const t = (clock.getElapsedTime() * (highlighted ? 0.85 : 0.45)) % 1;
    const pos = curve.getPointAt(t);
    pulseRef.current.position.copy(pos);
  });

  return (
    <group>
      <mesh geometry={tubeGeom}>
        <meshBasicMaterial
          color={color}
          transparent
          opacity={highlighted ? 0.85 : 0.28}
        />
      </mesh>
      <mesh ref={pulseRef}>
        <sphereGeometry args={[highlighted ? 0.045 : 0.026, 10, 10]} />
        <meshBasicMaterial color={color} />
      </mesh>
    </group>
  );
}

function HeroCameraRig({
  enabled,
  reducedMotion,
}: {
  enabled: boolean;
  reducedMotion: boolean;
}) {
  const { camera } = useThree();
  const pointer = useRef({ x: 0, y: 0 });

  useEffect(() => {
    if (!enabled) return;
    const onMove = (e: PointerEvent) => {
      pointer.current.x = (e.clientX / window.innerWidth - 0.5) * 2;
      pointer.current.y = (e.clientY / window.innerHeight - 0.5) * 2;
    };
    window.addEventListener("pointermove", onMove, { passive: true });
    return () => window.removeEventListener("pointermove", onMove);
  }, [enabled]);

  useFrame(({ clock }) => {
    if (!enabled || reducedMotion) return;
    const t = clock.getElapsedTime();
    const targetX = Math.sin(t * 0.16) * 0.55 + pointer.current.x * 0.55;
    const targetY = 0.55 + Math.cos(t * 0.22) * 0.18 - pointer.current.y * 0.35;
    camera.position.x += (targetX - camera.position.x) * 0.04;
    camera.position.y += (targetY - camera.position.y) * 0.04;
    camera.lookAt(0, 0, 0);
  });

  return null;
}

function DigitalTwinScene({
  accentHex,
  nodes,
  selectedFeature,
  hoveredFeature,
  onSelectFeature,
  onHoverFeature,
  scanning,
  reducedMotion,
  mode,
  showLabels,
}: {
  accentHex: string;
  nodes: TwinNodeTelemetry[];
  selectedFeature: string | null;
  hoveredFeature: string | null;
  onSelectFeature?: (f: string) => void;
  onHoverFeature?: (f: string | null) => void;
  scanning: boolean;
  reducedMotion: boolean;
  mode: "full" | "mini" | "hero";
  showLabels: boolean;
}) {
  const lowPower = useLowPowerDevice();
  const dropRef = useRef<THREE.Mesh>(null);
  const matRef = useRef<THREE.MeshPhysicalMaterial>(null);
  const coreLightRef = useRef<THREE.PointLight>(null);
  const orbitGroupRef = useRef<THREE.Group>(null);
  const scanRingRef = useRef<THREE.Mesh>(null);
  const targetColor = useMemo(() => new THREE.Color(accentHex), [accentHex]);
  const liveColor = useRef(new THREE.Color(accentHex));

  const dropScale = mode === "hero" ? 1.18 : mode === "mini" ? 0.92 : 0.96;
  const dropGeom = useMemo(() => createTeardropGeometry(dropScale, lowPower ? 40 : 64), [dropScale, lowPower]);
  const rippleMat = useMemo(() => createWaterRippleMaterial(accentHex), []); // color synced via uniform
  const rayMat = useMemo(() => createLightRayMaterial("#38BDF8"), []);
  const scanMat = useMemo(() => createScanRingMaterial("#00E5FF"), []);

  useEffect(() => {
    return () => {
      dropGeom.dispose();
      rippleMat.dispose();
      rayMat.dispose();
      scanMat.dispose();
    };
  }, [dropGeom, rippleMat, rayMat, scanMat]);

  const nodePositions = useMemo(() => {
    const count = Math.max(nodes.length, 9);
    const radius = mode === "mini" ? 1.85 : 2.2;
    return nodes.map((_, idx) => {
      const angle = (idx / count) * Math.PI * 2 - Math.PI / 2;
      const tiltY = Math.sin(angle * 2) * 0.44 + (idx % 2 === 0 ? 0.16 : -0.16);
      return new THREE.Vector3(Math.cos(angle) * radius, tiltY, Math.sin(angle) * radius);
    });
  }, [nodes, mode]);

  const centerVec = useMemo(() => new THREE.Vector3(0, -0.1, 0), []);

  useFrame(({ clock }, delta) => {
    const t = clock.getElapsedTime();
    liveColor.current.lerp(targetColor, Math.min(1, delta * 3.5));

    if (matRef.current) {
      matRef.current.color.copy(liveColor.current);
      matRef.current.emissive.copy(liveColor.current);
      matRef.current.attenuationColor.copy(liveColor.current);
    }
    if (coreLightRef.current) {
      coreLightRef.current.color.copy(liveColor.current);
    }
    rippleMat.uniforms.uColor.value.copy(liveColor.current);
    rippleMat.uniforms.uTime.value = reducedMotion ? 0 : t;
    rayMat.uniforms.uTime.value = reducedMotion ? 0 : t;
    scanMat.uniforms.uTime.value = t;
    scanMat.uniforms.uActive.value += ((scanning ? 1.0 : 0.0) - scanMat.uniforms.uActive.value) * 0.14;

    if (reducedMotion) return;

    if (dropRef.current) {
      dropRef.current.rotation.y += delta * (scanning ? 1.2 : 0.24);
      const pulse = 1 + Math.sin(t * (scanning ? 6.5 : 1.7)) * (scanning ? 0.045 : 0.02);
      dropRef.current.scale.setScalar(pulse);
    }
    if (orbitGroupRef.current && mode !== "full") {
      orbitGroupRef.current.rotation.y += delta * 0.12;
    }
    if (scanRingRef.current) {
      scanRingRef.current.position.y = scanning ? Math.sin(t * 3.4) * 1.25 : -10;
      scanRingRef.current.rotation.z += delta * 2.2;
    }
  });

  const sparkleCount = lowPower ? 24 : mode === "hero" ? 65 : 42;

  return (
    <>
      <ambientLight intensity={0.48} />
      <directionalLight position={[4, 7, 5]} intensity={2.2} color="#E0F7FF" />
      <directionalLight position={[-5, -2, -4]} intensity={1.15} color="#8B5CF6" />
      <pointLight ref={coreLightRef} position={[0, 0, 0.5]} intensity={2.6} distance={7} color={accentHex} />

      <HeroCameraRig enabled={mode === "hero"} reducedMotion={reducedMotion} />

      {/* Underwater volumetric light rays for Hero & Full scenes */}
      {mode === "hero" && (
        <group position={[0, 1.4, -2.5]} rotation={[0.15, 0, -0.22]}>
          <mesh material={rayMat}>
            <planeGeometry args={[7.5, 7.5]} />
          </mesh>
          <mesh material={rayMat} position={[1.4, 0, 0.6]} rotation={[0, 0.35, 0.2]}>
            <planeGeometry args={[6.0, 7.0]} />
          </mesh>
        </group>
      )}

      {/* Animated GLSL water ripple floor */}
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -1.75, 0]} material={rippleMat}>
        <planeGeometry args={[mode === "hero" ? 9.5 : 7.0, mode === "hero" ? 9.5 : 7.0]} />
      </mesh>

      <Float speed={reducedMotion ? 0 : 1.35} rotationIntensity={0.14} floatIntensity={0.22}>
        {/* Photorealistic refractive water droplet */}
        <mesh ref={dropRef} geometry={dropGeom} castShadow receiveShadow>
          <meshPhysicalMaterial
            ref={matRef}
            color={accentHex}
            emissive={accentHex}
            emissiveIntensity={0.14}
            transmission={0.92}
            opacity={1}
            transparent
            roughness={0.04}
            metalness={0.02}
            ior={1.333}
            thickness={1.45}
            attenuationColor={accentHex}
            attenuationDistance={1.9}
            clearcoat={1.0}
            clearcoatRoughness={0.04}
            iridescence={0.55}
            iridescenceIOR={1.33}
          />
        </mesh>

        {/* Inner luminescent core */}
        <mesh position={[0, -0.2, 0]}>
          <sphereGeometry args={[0.32 * dropScale, 28, 28]} />
          <meshBasicMaterial color={accentHex} transparent opacity={0.26} />
        </mesh>

        {/* Sweeping holographic scanner ring during inference */}
        <mesh ref={scanRingRef} rotation={[Math.PI / 2, 0, 0]} material={scanMat}>
          <torusGeometry args={[1.48 * dropScale, 0.032, 16, 72]} />
        </mesh>

        {/* Structural holographic orbital guides */}
        <mesh rotation={[Math.PI / 2.25, 0.15, 0]}>
          <torusGeometry args={[mode === "mini" ? 1.95 : 2.55, 0.01, 12, 96]} />
          <meshBasicMaterial color="#38BDF8" transparent opacity={0.22} />
        </mesh>
        <mesh rotation={[-Math.PI / 3.1, -0.35, 0.15]}>
          <torusGeometry args={[mode === "mini" ? 1.65 : 2.1, 0.008, 12, 96]} />
          <meshBasicMaterial color="#8B5CF6" transparent opacity={0.18} />
        </mesh>

        {/* 9 Interactive Holographic Parameter Nodes & Light Trails */}
        {mode === "full" && nodes.length > 0 && (
          <group ref={orbitGroupRef}>
            {nodes.map((node, idx) => {
              const pos = nodePositions[idx];
              const isSel = selectedFeature === node.feature;
              const isHov = hoveredFeature === node.feature;
              const nodeColor = node.isTail
                ? "#FF4757"
                : Math.abs(node.zScore) >= 1.3
                ? "#FFB020"
                : isSel || isHov
                ? "#00E5FF"
                : "#38BDF8";

              return (
                <group key={node.feature}>
                  <EnergyTrail
                    start={pos}
                    end={centerVec}
                    color={nodeColor}
                    highlighted={isSel || isHov || node.isTail}
                    reducedMotion={reducedMotion}
                  />
                  <mesh
                    position={pos}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectFeature?.(node.feature);
                    }}
                    onPointerOver={(e) => {
                      e.stopPropagation();
                      document.body.style.cursor = "pointer";
                      onHoverFeature?.(node.feature);
                    }}
                    onPointerOut={() => {
                      document.body.style.cursor = "auto";
                      onHoverFeature?.(null);
                    }}
                  >
                    <sphereGeometry args={[isSel || isHov ? 0.19 : 0.135, 22, 22]} />
                    <meshStandardMaterial
                      color={nodeColor}
                      emissive={nodeColor}
                      emissiveIntensity={isSel || isHov ? 1.35 : 0.7}
                      roughness={0.18}
                      metalness={0.25}
                    />
                  </mesh>

                  {(isSel || isHov) && (
                    <mesh position={pos} rotation={[Math.PI / 2, 0, 0]}>
                      <ringGeometry args={[0.22, 0.27, 32]} />
                      <meshBasicMaterial color={nodeColor} side={THREE.DoubleSide} transparent opacity={0.85} />
                    </mesh>
                  )}

                  {showLabels && (
                    <SpritePillLabel
                      position={[pos.x, pos.y + 0.32, pos.z]}
                      text={`${node.shortLabel}: ${formatMetricValue(node.value, node.feature)}`}
                      accentColor={isSel || isHov ? "#00E5FF" : nodeColor}
                      bgColor={isSel || isHov ? "rgba(7, 27, 46, 0.96)" : "rgba(3, 7, 18, 0.85)"}
                      scale={isSel || isHov ? 1.05 : 0.88}
                      onClick={() => onSelectFeature?.(node.feature)}
                    />
                  )}
                </group>
              );
            })}
          </group>
        )}

        {/* Hero floating molecular spheres */}
        {mode === "hero" && (
          <group>
            {[0, 1, 2, 3, 4, 5, 6, 7, 8].map((i) => {
              const ang = (i / 9) * Math.PI * 2;
              const r = 2.25 + (i % 3) * 0.35;
              const y = Math.sin(ang * 2) * 0.75;
              return (
                <mesh key={i} position={[Math.cos(ang) * r, y, Math.sin(ang) * r]}>
                  <sphereGeometry args={[0.075, 16, 16]} />
                  <meshStandardMaterial
                    color={i % 3 === 0 ? "#00E5FF" : i % 3 === 1 ? "#00E5A0" : "#8B5CF6"}
                    emissive={i % 2 === 0 ? "#00E5FF" : "#8B5CF6"}
                    emissiveIntensity={0.85}
                  />
                </mesh>
              );
            })}
          </group>
        )}

        {!reducedMotion && (
          <Sparkles count={sparkleCount} scale={mode === "hero" ? 6.2 : 5.2} size={2.1} speed={0.35} opacity={0.55} color={accentHex} />
        )}
      </Float>

      {mode !== "hero" && (
        <OrbitControls
          enablePan={false}
          enableZoom={mode === "full"}
          minDistance={3.6}
          maxDistance={9.5}
          autoRotate={!reducedMotion && mode === "mini"}
          autoRotateSpeed={0.9}
        />
      )}
    </>
  );
}

export function SvgDigitalTwinFallback({
  accentHex = "#00E5FF",
  nodes = [],
  selectedFeature,
  onSelectFeature,
  label,
  sublabel,
  heightClass = "h-80",
}: {
  accentHex?: string;
  nodes?: TwinNodeTelemetry[];
  selectedFeature?: string | null;
  onSelectFeature?: (f: string) => void;
  label?: string;
  sublabel?: string;
  heightClass?: string;
}) {
  return (
    <div className={`relative flex items-center justify-center overflow-hidden rounded-2xl ${heightClass}`}>
      <div className="water-ripple-1 absolute w-48 h-48 rounded-full border-2" style={{ borderColor: accentHex }} />
      <div className="water-ripple-2 absolute w-48 h-48 rounded-full border-2" style={{ borderColor: accentHex }} />
      <svg viewBox="0 0 360 300" className="w-full h-full max-w-md relative z-10">
        <defs>
          <radialGradient id="twinFallbackDrop" cx="38%" cy="32%" r="65%">
            <stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.9" />
            <stop offset="35%" stopColor={accentHex} stopOpacity="0.88" />
            <stop offset="100%" stopColor="#071B2E" stopOpacity="0.95" />
          </radialGradient>
        </defs>

        {nodes.map((n, idx) => {
          const ang = (idx / Math.max(nodes.length, 1)) * Math.PI * 2 - Math.PI / 2;
          const nx = 180 + Math.cos(ang) * 118;
          const ny = 150 + Math.sin(ang) * 108;
          const active = selectedFeature === n.feature;
          const col = n.isTail ? "#FF4757" : active ? "#00E5FF" : "#38BDF8";
          return (
            <g
              key={n.feature}
              style={{ cursor: "pointer" }}
              onClick={() => onSelectFeature?.(n.feature)}
            >
              <line x1="180" y1="150" x2={nx} y2={ny} stroke={col} strokeOpacity={active ? 0.9 : 0.35} strokeWidth={active ? 2 : 1} />
              <circle cx={nx} cy={ny} r={active ? 10 : 7} fill={col} stroke="#F8FAFC" strokeWidth={active ? 1.5 : 0.6} />
              <text x={nx} y={ny + 20} textAnchor="middle" fill="#E2E8F0" fontSize="9" fontFamily="JetBrains Mono">
                {n.shortLabel}: {formatMetricValue(n.value, n.feature)}
              </text>
            </g>
          );
        })}

        <path
          d="M180 86C180 86 144 128 144 156a36 36 0 0 0 72 0C216 128 180 86 180 86z"
          fill="url(#twinFallbackDrop)"
          stroke={accentHex}
          strokeWidth="2.5"
        />
        {label && (
          <text x="180" y="154" textAnchor="middle" fill="#F8FAFC" fontSize="14" fontWeight="700" fontFamily="Space Grotesk">
            {label}
          </text>
        )}
        {sublabel && (
          <text x="180" y="170" textAnchor="middle" fill="#E2E8F0" fontSize="8.5" fontFamily="JetBrains Mono">
            {sublabel}
          </text>
        )}
      </svg>
    </div>
  );
}

export function buildTwinTelemetryNodes(
  featureNames: string[],
  specs: Record<string, any>,
  statsMap: Record<string, any>,
  sampleValues: Record<string, any>,
  waterDna: any[] = [],
  localContribs: any[] = [],
  descriptions: Record<string, string> = {}
): TwinNodeTelemetry[] {
  return featureNames.map((feat) => {
    const spec = specs[feat] || {};
    const st = statsMap[feat] || { min: 0, max: 100, mean: 50, median: 50, std: 1 };
    const dna = waterDna.find((d) => d.feature === feat);
    const xai = localContribs.find((c) => c.feature === feat);
    const rawStr = sampleValues?.[feat];
    const parsed = rawStr === "" || rawStr === null || rawStr === undefined ? null : Number(rawStr);
    const val = parsed !== null && !Number.isNaN(parsed) ? parsed : dna?.raw_value ?? null;
    const effective = val ?? st.median ?? 0;
    const z = dna?.z_score ?? (effective - (st.mean || 0)) / (st.std || 1);
    const pct =
      dna?.normalized_0_100 ??
      Math.max(0, Math.min(100, ((effective - (st.min || 0)) / Math.max((st.max || 1) - (st.min || 0), 1e-6)) * 100));

    return {
      feature: feat,
      label: spec.label || feat,
      shortLabel: SHORT_LABELS[feat] || feat,
      value: val,
      unit: spec.unit || "",
      datasetMean: Number(st.mean ?? st.median ?? 0),
      datasetMedian: Number(st.median ?? 0),
      percentile: Math.round(pct),
      zScore: Number(z),
      isTail: dna?.is_tail_deviation ?? Math.abs(z) >= 2.0,
      description: descriptions[feat] || `${spec.label || feat} water quality indicator.`,
      modelContribution: xai ? Number(xai.local_prob_contribution) : null,
    };
  });
}

export default function WaterDigitalTwin3D({
  accentHex = "#00E5FF",
  nodes = [],
  selectedFeature = null,
  onSelectFeature,
  scanning = false,
  reducedMotion = false,
  force2D = false,
  mode = "full",
  showLabels = true,
  label,
  sublabel,
  heightClass = "h-[430px]",
}: {
  accentHex?: string;
  nodes?: TwinNodeTelemetry[];
  selectedFeature?: string | null;
  onSelectFeature?: (f: string) => void;
  scanning?: boolean;
  reducedMotion?: boolean;
  force2D?: boolean;
  mode?: "full" | "mini" | "hero";
  showLabels?: boolean;
  label?: string;
  sublabel?: string;
  heightClass?: string;
}) {
  const [hoveredFeature, setHoveredFeature] = useState<string | null>(null);

  const fallback = (
    <SvgDigitalTwinFallback
      accentHex={accentHex}
      nodes={nodes}
      selectedFeature={selectedFeature}
      onSelectFeature={onSelectFeature}
      label={label}
      sublabel={sublabel}
      heightClass={heightClass}
    />
  );

  return (
    <div className={`relative w-full overflow-hidden rounded-2xl ${heightClass}`}>
      <SpatialCanvas
        fallback={fallback}
        cameraPosition={mode === "hero" ? [0, 0.45, 4.9] : mode === "mini" ? [0, 0.9, 5.2] : [0, 1.55, 6.8]}
        fov={42}
        reducedMotion={reducedMotion}
        force2D={force2D}
        enableBloom={mode !== "mini"}
      >
        <DigitalTwinScene
          accentHex={accentHex}
          nodes={nodes}
          selectedFeature={selectedFeature}
          hoveredFeature={hoveredFeature}
          onSelectFeature={onSelectFeature}
          onHoverFeature={setHoveredFeature}
          scanning={scanning}
          reducedMotion={reducedMotion}
          mode={mode}
          showLabels={showLabels}
        />
      </SpatialCanvas>

      {(label || sublabel) && (
        <div className="pointer-events-none absolute inset-x-0 bottom-2.5 text-center px-3">
          {label && (
            <div className="font-mono text-sm font-bold tracking-wide" style={{ color: accentHex }}>
              {label}
            </div>
          )}
          {sublabel && <div className="text-[11px] text-slate-300/90">{sublabel}</div>}
        </div>
      )}
    </div>
  );
}
