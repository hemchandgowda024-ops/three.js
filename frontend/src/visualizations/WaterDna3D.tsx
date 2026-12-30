import React, { useEffect, useMemo, useRef, useState } from "react";
import { useFrame } from "@react-three/fiber";
import { Line, OrbitControls } from "@react-three/drei";
import * as THREE from "three";
import { SpatialCanvas, SpritePillLabel } from "./ThreeCore.tsx";

export interface DnaLayer {
  key: string;
  label: string;
  color: string;
  elevation: number;
  opacity: number;
  values: Record<string, number>; // 0..100 normalized
}

function RadarLayerMesh({
  layer,
  features,
  maxRadius,
  hoveredAxis,
  onHoverAxis,
}: {
  layer: DnaLayer;
  features: string[];
  maxRadius: number;
  hoveredAxis: number | null;
  onHoverAxis: (idx: number | null) => void;
}) {
  const n = features.length;
  const { geom, linePoints, vertices } = useMemo(() => {
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i < n; i++) {
      const feat = features[i];
      const val = Math.max(4, Math.min(100, Number(layer.values[feat] ?? 50)));
      const r = (val / 100) * maxRadius;
      const ang = (i / n) * Math.PI * 2 - Math.PI / 2;
      pts.push(new THREE.Vector3(Math.cos(ang) * r, layer.elevation, Math.sin(ang) * r));
    }

    const positions: number[] = [];
    const center = new THREE.Vector3(0, layer.elevation, 0);
    for (let i = 0; i < n; i++) {
      const p1 = pts[i];
      const p2 = pts[(i + 1) % n];
      positions.push(center.x, center.y, center.z, p1.x, p1.y, p1.z, p2.x, p2.y, p2.z);
    }

    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
    g.computeVertexNormals();

    const loopPts = [...pts, pts[0]].map((v) => [v.x, v.y, v.z] as [number, number, number]);
    return { geom: g, linePoints: loopPts, vertices: pts };
  }, [layer, features, maxRadius, n]);

  useEffect(() => {
    return () => geom.dispose();
  }, [geom]);

  return (
    <group>
      <mesh geometry={geom}>
        <meshBasicMaterial
          color={layer.color}
          transparent
          opacity={layer.opacity}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      <Line points={linePoints} color={layer.color} lineWidth={layer.key === "Current" ? 2.4 : 1.4} transparent opacity={0.92} />
      {vertices.map((v, idx) => (
        <mesh
          key={`${layer.key}-${idx}`}
          position={v}
          onPointerOver={(e) => {
            e.stopPropagation();
            onHoverAxis(idx);
          }}
          onPointerOut={() => onHoverAxis(null)}
        >
          <sphereGeometry args={[hoveredAxis === idx ? 0.085 : 0.052, 12, 12]} />
          <meshStandardMaterial color={layer.color} emissive={layer.color} emissiveIntensity={0.9} />
        </mesh>
      ))}
    </group>
  );
}

function WaterDnaScene({
  features,
  layers,
  reducedMotion,
  hoveredAxis,
  onHoverAxis,
}: {
  features: string[];
  layers: DnaLayer[];
  reducedMotion: boolean;
  hoveredAxis: number | null;
  onHoverAxis: (idx: number | null) => void;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const maxRadius = 2.45;
  const n = features.length;

  useFrame((_, delta) => {
    if (!reducedMotion && groupRef.current) {
      groupRef.current.rotation.y += delta * 0.09;
    }
  });

  const ringRadii = [0.25, 0.5, 0.75, 1.0].map((s) => s * maxRadius);

  return (
    <>
      <ambientLight intensity={0.65} />
      <directionalLight position={[4, 6, 5]} intensity={1.8} color="#E0F7FF" />
      <pointLight position={[0, 1.5, 0]} intensity={1.4} color="#00E5FF" />

      <group ref={groupRef}>
        {/* Concentric holographic radar grid rings */}
        {ringRadii.map((r, i) => (
          <mesh key={i} rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.05, 0]}>
            <ringGeometry args={[r - 0.012, r, 72]} />
            <meshBasicMaterial color="#38BDF8" transparent opacity={i === 3 ? 0.42 : 0.2} side={THREE.DoubleSide} />
          </mesh>
        ))}

        {/* 9 Radial axis beams & labels */}
        {features.map((feat, idx) => {
          const ang = (idx / n) * Math.PI * 2 - Math.PI / 2;
          const x = Math.cos(ang) * maxRadius;
          const z = Math.sin(ang) * maxRadius;
          const lx = Math.cos(ang) * (maxRadius + 0.42);
          const lz = Math.sin(ang) * (maxRadius + 0.42);
          const active = hoveredAxis === idx;
          return (
            <group key={feat}>
              <Line
                points={[
                  [0, -0.05, 0],
                  [x, -0.05, z],
                ]}
                color={active ? "#00E5FF" : "#38BDF8"}
                lineWidth={active ? 2 : 1}
                transparent
                opacity={active ? 0.9 : 0.35}
              />
              <SpritePillLabel
                position={[lx, 0.1, lz]}
                text={feat === "Organic_carbon" ? "Org_C" : feat === "Trihalomethanes" ? "THMs" : feat}
                accentColor={active ? "#00E5FF" : "#38BDF8"}
                bgColor={active ? "rgba(7, 27, 46, 0.96)" : "rgba(3, 7, 18, 0.84)"}
                scale={active ? 1.0 : 0.84}
                onClick={() => onHoverAxis(idx)}
              />
            </group>
          );
        })}

        {/* Vertical axis spine */}
        <Line
          points={[
            [0, -0.2, 0],
            [0, 0.9, 0],
          ]}
          color="#00E5FF"
          lineWidth={1.2}
          transparent
          opacity={0.45}
        />

        {/* Layered translucent 3D radar surfaces */}
        {layers.map((layer) => (
          <RadarLayerMesh
            key={layer.key}
            layer={layer}
            features={features}
            maxRadius={maxRadius}
            hoveredAxis={hoveredAxis}
            onHoverAxis={onHoverAxis}
          />
        ))}
      </group>

      <OrbitControls enablePan={false} minDistance={4.2} maxDistance={10} />
    </>
  );
}

export default function WaterDna3D({
  features,
  layers,
  reducedMotion = false,
  force2D = false,
  fallback2D,
}: {
  features: string[];
  layers: DnaLayer[];
  reducedMotion?: boolean;
  force2D?: boolean;
  fallback2D: React.ReactNode;
}) {
  const [hoveredAxis, setHoveredAxis] = useState<number | null>(null);
  const hoveredFeat = hoveredAxis !== null ? features[hoveredAxis] : null;

  return (
    <div className="relative w-full h-[420px] rounded-2xl overflow-hidden border border-sky-500/20 bg-[#030712]/60">
      <SpatialCanvas
        fallback={fallback2D}
        cameraPosition={[0, 3.85, 6.0]}
        fov={42}
        reducedMotion={reducedMotion}
        force2D={force2D}
        enableBloom={false}
      >
        <WaterDnaScene
          features={features}
          layers={layers}
          reducedMotion={reducedMotion}
          hoveredAxis={hoveredAxis}
          onHoverAxis={setHoveredAxis}
        />
      </SpatialCanvas>

      {/* Live Holographic Tooltip Bar */}
      <div className="pointer-events-none absolute top-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2">
        <div className="rounded-xl border border-cyan-500/30 bg-[#071B2E]/85 backdrop-blur-xl px-3 py-1.5 text-[11px] text-slate-200">
          {hoveredFeat ? (
            <div className="flex flex-wrap items-center gap-3">
              <span className="font-bold text-[#00E5FF]">{hoveredFeat}</span>
              {layers.map((l) => (
                <span key={l.key} className="font-mono">
                  <span style={{ color: l.color }}>{l.label}:</span>{" "}
                  {Number(l.values[hoveredFeat] ?? 50).toFixed(1)}/100
                </span>
              ))}
            </div>
          ) : (
            <span>Drag to orbit 3D Holographic DNA • Hover any axis or vertex to inspect layer percentiles</span>
          )}
        </div>
      </div>
    </div>
  );
}
