import React, { Component, Suspense, useEffect, useMemo, useState } from "react";
import { Canvas } from "@react-three/fiber";
import { Environment, Lightformer } from "@react-three/drei";
import { Bloom, EffectComposer } from "@react-three/postprocessing";
import * as THREE from "three";

interface ErrorBoundaryState {
  hasError: boolean;
}

export class CanvasErrorBoundary extends Component<
  { fallback: React.ReactNode; children: React.ReactNode },
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = { hasError: false };
  static getDerivedStateFromError(): ErrorBoundaryState {
    return { hasError: true };
  }
  componentDidCatch() {
    // Graceful WebGL/postprocessing fallback handled visually
  }
  render() {
    if (this.state.hasError) return this.props.fallback;
    return this.props.children;
  }
}

export function detectWebGLSupport(): boolean {
  if (typeof window === "undefined") return false;
  try {
    const canvas = document.createElement("canvas");
    return !!(
      window.WebGLRenderingContext &&
      (canvas.getContext("webgl2") || canvas.getContext("webgl"))
    );
  } catch {
    return false;
  }
}

export function useLowPowerDevice(): boolean {
  return useMemo(() => {
    if (typeof navigator === "undefined") return false;
    const cores = navigator.hardwareConcurrency || 4;
    const mem = (navigator as any).deviceMemory || 8;
    return cores <= 4 || mem <= 4;
  }, []);
}

export function usePageVisibility(): boolean {
  const [visible, setVisible] = useState(() =>
    typeof document === "undefined" ? true : document.visibilityState === "visible"
  );
  useEffect(() => {
    const handler = () => setVisible(document.visibilityState === "visible");
    document.addEventListener("visibilitychange", handler);
    return () => document.removeEventListener("visibilitychange", handler);
  }, []);
  return visible;
}

export function SpatialCanvas({
  children,
  fallback,
  cameraPosition = [0, 1.2, 6.2],
  fov = 42,
  reducedMotion = false,
  force2D = false,
  enableBloom = true,
  className = "w-full h-full",
}: {
  children: React.ReactNode;
  fallback: React.ReactNode;
  cameraPosition?: [number, number, number];
  fov?: number;
  reducedMotion?: boolean;
  force2D?: boolean;
  enableBloom?: boolean;
  className?: string;
}) {
  const [webglOk, setWebglOk] = useState(false);
  const lowPower = useLowPowerDevice();
  const pageVisible = usePageVisibility();

  useEffect(() => {
    setWebglOk(!force2D && detectWebGLSupport());
  }, [force2D]);

  if (!webglOk) return <>{fallback}</>;

  const dprRange: [number, number] = lowPower ? [1, 1.25] : [1, 1.65];

  return (
    <CanvasErrorBoundary fallback={fallback}>
      <Suspense fallback={fallback}>
        <div className={className}>
          <Canvas
            camera={{ position: cameraPosition, fov }}
            dpr={dprRange}
            frameloop={pageVisible ? "always" : "never"}
            gl={{
              antialias: !lowPower,
              alpha: true,
              powerPreference: "high-performance",
              toneMapping: THREE.ACESFilmicToneMapping,
              toneMappingExposure: 1.08,
            }}
          >
            {/* Procedural studio reflection environment for liquid glass transmission/refraction */}
            <Environment resolution={128} frames={1}>
              <Lightformer
                form="rect"
                intensity={2.4}
                color="#E0F7FF"
                position={[4, 5, 4]}
                scale={[6, 3, 1]}
                target={[0, 0, 0]}
              />
              <Lightformer
                form="ring"
                intensity={1.6}
                color="#00E5FF"
                position={[-5, 2, -3]}
                scale={4}
                target={[0, 0, 0]}
              />
              <Lightformer
                form="rect"
                intensity={1.2}
                color="#8B5CF6"
                position={[0, -5, 2]}
                scale={[8, 2, 1]}
                target={[0, 0, 0]}
              />
            </Environment>

            {children}

            {enableBloom && !lowPower && !reducedMotion && (
              <EffectComposer multisampling={0}>
                <Bloom
                  intensity={0.32}
                  luminanceThreshold={0.78}
                  luminanceSmoothing={0.25}
                  mipmapBlur
                />
              </EffectComposer>
            )}
          </Canvas>
        </div>
      </Suspense>
    </CanvasErrorBoundary>
  );
}

/* ============================================================================
 * Custom GLSL Shaders (Water Ripples, Underwater Light Rays, Scan Ring, Trails)
 * ============================================================================ */

export function createWaterRippleMaterial(colorHex = "#00E5FF"): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color(colorHex) },
      uOpacity: { value: 0.45 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uColor;
      uniform float uOpacity;
      varying vec2 vUv;
      void main() {
        vec2 p = (vUv - 0.5) * 2.0;
        float dist = length(p);
        if (dist > 1.0) discard;
        float wave = sin(dist * 22.0 - uTime * 2.6) * 0.5 + 0.5;
        float ring = smoothstep(0.62, 0.98, wave) * (1.0 - smoothstep(0.15, 1.0, dist));
        float grid = (smoothstep(0.96, 1.0, abs(sin(p.x * 16.0))) + smoothstep(0.96, 1.0, abs(sin(p.y * 16.0)))) * 0.14 * (1.0 - dist);
        float alpha = (ring * 0.72 + grid) * uOpacity;
        gl_FragColor = vec4(uColor, alpha);
      }
    `,
  });
}

export function createLightRayMaterial(colorHex = "#38BDF8"): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color(colorHex) },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uColor;
      varying vec2 vUv;
      void main() {
        float beam = sin(vUv.x * 12.0 + uTime * 0.65) * 0.5 + 0.5;
        float edgeFade = sin(vUv.x * 3.14159265);
        float verticalFade = smoothstep(0.0, 0.25, vUv.y) * (1.0 - smoothstep(0.45, 1.0, vUv.y));
        float alpha = beam * edgeFade * verticalFade * 0.13;
        gl_FragColor = vec4(uColor, alpha);
      }
    `,
  });
}

export function createScanRingMaterial(colorHex = "#00E5FF"): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    uniforms: {
      uTime: { value: 0 },
      uColor: { value: new THREE.Color(colorHex) },
      uActive: { value: 0.0 },
    },
    vertexShader: /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform float uTime;
      uniform vec3 uColor;
      uniform float uActive;
      varying vec2 vUv;
      void main() {
        float pulse = sin(vUv.x * 6.28318 * 3.0 - uTime * 6.0) * 0.5 + 0.5;
        float alpha = (0.25 + 0.75 * pulse) * uActive;
        gl_FragColor = vec4(uColor, alpha);
      }
    `,
  });
}

export function SpritePillLabel({
  text,
  position,
  accentColor = "#00E5FF",
  bgColor = "rgba(3, 7, 18, 0.88)",
  textColor = "#F8FAFC",
  scale = 1.0,
  onClick,
}: {
  text: string;
  position: [number, number, number];
  accentColor?: string;
  bgColor?: string;
  textColor?: string;
  scale?: number;
  onClick?: () => void;
}) {
  const { texture, aspect } = useMemo(() => {
    if (typeof document === "undefined") return { texture: null, aspect: 3 };
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    if (!ctx) return { texture: null, aspect: 3 };

    const fontSize = 26;
    ctx.font = `600 ${fontSize}px "JetBrains Mono", "Inter", monospace`;
    const metrics = ctx.measureText(text);
    const padX = 24;
    const width = Math.max(96, Math.ceil(metrics.width + padX * 2));
    const height = 52;
    canvas.width = width;
    canvas.height = height;

    // Rounded glass pill background
    const r = 14;
    ctx.beginPath();
    ctx.moveTo(r, 2);
    ctx.lineTo(width - r, 2);
    ctx.quadraticCurveTo(width - 2, 2, width - 2, r);
    ctx.lineTo(width - 2, height - r);
    ctx.quadraticCurveTo(width - 2, height - 2, width - r, height - 2);
    ctx.lineTo(r, height - 2);
    ctx.quadraticCurveTo(2, height - 2, 2, height - r);
    ctx.lineTo(2, r);
    ctx.quadraticCurveTo(2, 2, r, 2);
    ctx.closePath();

    ctx.fillStyle = bgColor;
    ctx.fill();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = accentColor;
    ctx.stroke();

    ctx.font = `600 ${fontSize}px "JetBrains Mono", "Inter", monospace`;
    ctx.fillStyle = textColor;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, width / 2, height / 2 + 1);

    const tex = new THREE.CanvasTexture(canvas);
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.needsUpdate = true;
    return { texture: tex, aspect: width / height };
  }, [text, accentColor, bgColor, textColor]);

  useEffect(() => {
    return () => {
      texture?.dispose();
    };
  }, [texture]);

  if (!texture) return null;
  const h = 0.28 * scale;
  const w = h * aspect;

  return (
    <sprite
      position={position}
      scale={[w, h, 1]}
      onClick={
        onClick
          ? (e) => {
              e.stopPropagation();
              onClick();
            }
          : undefined
      }
      onPointerOver={
        onClick
          ? () => {
              document.body.style.cursor = "pointer";
            }
          : undefined
      }
      onPointerOut={
        onClick
          ? () => {
              document.body.style.cursor = "auto";
            }
          : undefined
      }
    >
      <spriteMaterial map={texture} transparent depthTest={false} depthWrite={false} />
    </sprite>
  );
}

export function createTeardropGeometry(scale = 1.0, detail = 64): THREE.LatheGeometry {
  const points: THREE.Vector2[] = [];
  const steps = 44;
  for (let i = 0; i <= steps; i++) {
    const t = i / steps;
    const theta = t * Math.PI;
    const radius = Math.sin(theta) * Math.pow(Math.sin(theta / 2), 0.72) * 1.15 * scale;
    const y = (-Math.cos(theta) * 1.38 - (1 - Math.cos(theta)) * 0.08 + 0.15) * scale;
    points.push(new THREE.Vector2(Math.max(0.0001, radius), y));
  }
  return new THREE.LatheGeometry(points, detail);
}
