import React, { Component, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame } from "@react-three/fiber";
import { Float, OrbitControls, Sparkles } from "@react-three/drei";
import * as THREE from "three";

interface ErrorBoundaryState {
  hasError: boolean;
}

class CanvasErrorBoundary extends Component<{ fallback: React.ReactNode; children: React.ReactNode }, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false };
  static getDerivedStateFromError(): ErrorBoundaryState {
    return { hasError: true };
  }
  componentDidCatch() {
    // Graceful WebGL fallback handled visually
  }
  render() {
    if (this.state.hasError) return this.props.fallback;
    return this.props.children;
  }
}

function detectWebGLSupport(): boolean {
  if (typeof window === "undefined") return false;
  try {
    const canvas = document.createElement("canvas");
    return !!(window.WebGLRenderingContext && (canvas.getContext("webgl2") || canvas.getContext("webgl")));
  } catch {
    return false;
  }
}

function createTeardropGeometry(): THREE.LatheGeometry {
  const points: THREE.Vector2[] = [];
  const steps = 40;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps; // 0 (bottom tip? no 0=bottom round, 1=top point)
    const theta = t * Math.PI;
    // Smooth botanical/water-drop parametric profile: rounded bottom, tapered top
    const radius = Math.sin(theta) * Math.pow(Math.sin(theta / 2), 0.72) * 1.18;
    const y = -Math.cos(theta) * 1.38 - (1 - Math.cos(theta)) * 0.08 + 0.15;
    points.push(new THREE.Vector2(Math.max(0.0001, radius), y));
  }
  return new THREE.LatheGeometry(points, 64);
}

interface DropletMeshProps {
  accentHex: string;
  reducedMotion: boolean;
  pulseSpeed: number;
}

function DropletScene({ accentHex, reducedMotion, pulseSpeed }: DropletMeshProps) {
  const dropRef = useRef<THREE.Mesh>(null);
  const ring1Ref = useRef<THREE.Mesh>(null);
  const ring2Ref = useRef<THREE.Mesh>(null);
  const nodesRef = useRef<THREE.Group>(null);

  const dropGeom = useMemo(() => createTeardropGeometry(), []);

  useEffect(() => {
    return () => {
      dropGeom.dispose();
    };
  }, [dropGeom]);

  useFrame((state, delta) => {
    if (reducedMotion) return;
    const t = state.clock.getElapsedTime();
    if (dropRef.current) {
      dropRef.current.rotation.y += delta * 0.25;
      const scale = 1 + Math.sin(t * pulseSpeed) * 0.025;
      dropRef.current.scale.set(scale, scale, scale);
    }
    if (ring1Ref.current) {
      ring1Ref.current.rotation.z += delta * 0.35;
    }
    if (ring2Ref.current) {
      ring2Ref.current.rotation.x -= delta * 0.28;
    }
    if (nodesRef.current) {
      nodesRef.current.rotation.y -= delta * 0.18;
    }
  });

  const colorObj = useMemo(() => new THREE.Color(accentHex), [accentHex]);

  return (
    <>
      <ambientLight intensity={0.65} />
      <directionalLight position={[4, 6, 5]} intensity={2.2} color="#E0F7FF" />
      <directionalLight position={[-4, -3, -4]} intensity={1.1} color="#8B5CF6" />
      <pointLight position={[0, -0.2, 0.4]} intensity={2.4} distance={5} color={colorObj} />

      <Float speed={reducedMotion ? 0 : 1.6} rotationIntensity={0.25} floatIntensity={0.35}>
        <mesh ref={dropRef} geometry={dropGeom} castShadow receiveShadow>
          <meshPhysicalMaterial
            color={accentHex}
            emissive={accentHex}
            emissiveIntensity={0.18}
            transmission={0.88}
            opacity={0.95}
            transparent
            roughness={0.06}
            metalness={0.05}
            ior={1.333}
            thickness={1.35}
            clearcoat={1.0}
            clearcoatRoughness={0.06}
            iridescence={0.45}
            iridescenceIOR={1.3}
          />
        </mesh>

        {/* Inner holographic core glow */}
        <mesh position={[0, -0.2, 0]}>
          <sphereGeometry args={[0.38, 32, 32]} />
          <meshBasicMaterial color={accentHex} transparent opacity={0.28} />
        </mesh>

        {/* Orbital holographic rings */}
        <mesh ref={ring1Ref} rotation={[Math.PI / 2.6, 0.3, 0]}>
          <torusGeometry args={[1.65, 0.015, 16, 100]} />
          <meshBasicMaterial color={accentHex} transparent opacity={0.45} />
        </mesh>
        <mesh ref={ring2Ref} rotation={[-Math.PI / 3.2, -0.5, 0.2]}>
          <torusGeometry args={[1.95, 0.01, 16, 100]} />
          <meshBasicMaterial color="#8B5CF6" transparent opacity={0.35} />
        </mesh>

        {/* Floating molecular lattice nodes */}
        <group ref={nodesRef}>
          {[0, 1, 2, 3, 4, 5].map((i) => {
            const ang = (i / 6) * Math.PI * 2;
            const r = 1.78 + (i % 2) * 0.22;
            const y = Math.sin(ang * 2) * 0.55;
            return (
              <mesh key={i} position={[Math.cos(ang) * r, y, Math.sin(ang) * r]}>
                <sphereGeometry args={[0.065, 16, 16]} />
                <meshStandardMaterial
                  color={i % 2 === 0 ? accentHex : "#38BDF8"}
                  emissive={accentHex}
                  emissiveIntensity={0.8}
                />
              </mesh>
            );
          })}
        </group>

        {!reducedMotion && <Sparkles count={40} scale={4.2} size={2.2} speed={0.4} opacity={0.55} color={accentHex} />}
      </Float>

      <OrbitControls enableZoom={false} enablePan={false} autoRotate={false} />
    </>
  );
}

export function SvgDropletFallback({
  accentHex = "#00E5FF",
  label,
  sublabel,
  heightClass = "h-72",
}: {
  accentHex?: string;
  label?: string;
  sublabel?: string;
  heightClass?: string;
}) {
  return (
    <div className={`relative flex items-center justify-center ${heightClass}`}>
      <div className="water-ripple-1 absolute w-48 h-48 rounded-full border-2" style={{ borderColor: accentHex }} />
      <div className="water-ripple-2 absolute w-48 h-48 rounded-full border-2" style={{ borderColor: accentHex }} />
      <div className="water-ripple-3 absolute w-48 h-48 rounded-full border-2" style={{ borderColor: accentHex }} />
      <svg viewBox="0 0 140 165" className="w-44 h-48 relative z-10 drop-shadow-2xl">
        <defs>
          <radialGradient id="glassDropGrad" cx="38%" cy="32%" r="65%">
            <stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.9" />
            <stop offset="35%" stopColor={accentHex} stopOpacity="0.88" />
            <stop offset="100%" stopColor="#071B2E" stopOpacity="0.95" />
          </radialGradient>
        </defs>
        <path
          d="M70 10C70 10 20 68 20 105a50 50 0 0 0 100 0C120 68 70 10 70 10z"
          fill="url(#glassDropGrad)"
          stroke={accentHex}
          strokeWidth="2.5"
        />
        <path d="M44 96a22 22 0 0 0 12 22" fill="none" stroke="#FFFFFF" strokeOpacity="0.45" strokeWidth="3" strokeLinecap="round" />
        {label && (
          <text x="70" y="102" textAnchor="middle" fill="#F8FAFC" fontSize="18" fontWeight="700" fontFamily="Space Grotesk">
            {label}
          </text>
        )}
        {sublabel && (
          <text x="70" y="121" textAnchor="middle" fill="#E2E8F0" fontSize="10" fontFamily="JetBrains Mono">
            {sublabel}
          </text>
        )}
      </svg>
    </div>
  );
}

export default function WaterDropletVisualizer({
  accentHex = "#00E5FF",
  reducedMotion = false,
  force2D = false,
  pulseSpeed = 1.6,
  label,
  sublabel,
  heightClass = "h-72",
}: {
  accentHex?: string;
  reducedMotion?: boolean;
  force2D?: boolean;
  pulseSpeed?: number;
  label?: string;
  sublabel?: string;
  heightClass?: string;
}) {
  const [webglOk, setWebglOk] = useState(false);

  useEffect(() => {
    setWebglOk(!force2D && detectWebGLSupport());
  }, [force2D]);

  const fallback = <SvgDropletFallback accentHex={accentHex} label={label} sublabel={sublabel} heightClass={heightClass} />;

  if (!webglOk) return fallback;

  return (
    <div className={`relative w-full ${heightClass}`}>
      <CanvasErrorBoundary fallback={fallback}>
        <Suspense fallback={fallback}>
          <Canvas camera={{ position: [0, 0.2, 4.4], fov: 42 }} dpr={[1, 1.8]}>
            <DropletScene accentHex={accentHex} reducedMotion={reducedMotion} pulseSpeed={pulseSpeed} />
          </Canvas>
        </Suspense>
      </CanvasErrorBoundary>
      {(label || sublabel) && (
        <div className="pointer-events-none absolute inset-x-0 bottom-2 text-center">
          {label && (
            <div className="font-mono text-sm font-bold" style={{ color: accentHex }}>
              {label}
            </div>
          )}
          {sublabel && <div className="text-[11px] text-slate-300">{sublabel}</div>}
        </div>
      )}
    </div>
  );
}
