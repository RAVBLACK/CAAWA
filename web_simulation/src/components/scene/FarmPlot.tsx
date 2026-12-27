import { useMemo, useRef, useState } from 'react';
import { useFrame } from '@react-three/fiber';
import { Text } from '@react-three/drei';
import * as THREE from 'three';
import type { CropType, PlotState } from '../../types/simulation';

interface FarmPlotProps {
  plot: PlotState;
  isSelected: boolean;
  onSelect: (plotId: string) => void;
}

function soilColor(moisturePct: number): string {
  if (moisturePct >= 70) return '#3b2414'; // dark wet soil
  if (moisturePct >= 45) return '#6e4729'; // medium brown
  return '#a87c4f'; // dry brown
}

function cropBaseColor(stress: number, crop: CropType): string {
  if (stress >= 0.55) return '#c28f32'; // severe dry yellow-brown
  if (stress >= 0.25) return crop === 'wheat' ? '#c9b436' : '#96b336';
  switch (crop) {
    case 'wheat':
      return '#6fb33b';
    case 'maize':
      return '#2f8f46';
    case 'rice':
      return '#52c45a';
    case 'cotton':
      return '#3b7a4f';
    case 'soybean':
      return '#4d9c48';
  }
}

function stressBorderColor(stress: number): string {
  if (stress >= 0.55) return '#ef4444';
  if (stress >= 0.25) return '#f59e0b';
  return '#22c55e';
}

export function FarmPlot({ plot, isSelected, onSelect }: FarmPlotProps) {
  const [hovered, setHovered] = useState(false);
  const beaconRef = useRef<THREE.Mesh>(null);
  const irrGlowRef = useRef<THREE.Mesh>(null);

  // At least 3 distinct visual growth stages driven strictly by backend growthStage
  const stageLevel =
    plot.growthStage === 'initial'
      ? 0 // early
      : plot.growthStage === 'development'
        ? 1 // developing
        : 2; // mature (mid_season / late_season)

  const stageHeight = stageLevel === 0 ? 0.42 : stageLevel === 1 ? 0.74 : 1.0;

  const cropSpots = useMemo(() => {
    const pts: [number, number][] = [];
    const step = plot.crop === 'rice' ? 0.72 : 0.93;
    for (let dx = -1.42; dx <= 1.43; dx += step) {
      for (let dz = -1.42; dz <= 1.43; dz += step) {
        pts.push([dx, dz]);
      }
    }
    return pts;
  }, [plot.crop]);

  const lowConfidence = plot.sensorDropout || plot.sensorConfidence < 0.45;
  const sColor = soilColor(plot.soilMoisture);
  const cColor = cropBaseColor(plot.cropStress, plot.crop);
  const bColor = stressBorderColor(plot.cropStress);

  useFrame((state) => {
    if (beaconRef.current) {
      beaconRef.current.position.y = 2.15 + Math.sin(state.clock.elapsedTime * 4 + plot.index) * 0.14;
    }
    if (irrGlowRef.current) {
      const mat = irrGlowRef.current.material as THREE.MeshStandardMaterial;
      mat.opacity = 0.28 + Math.sin(state.clock.elapsedTime * 6 + plot.index) * 0.14;
    }
  });

  return (
    <group
      position={[plot.worldX, 0, plot.worldZ]}
      onClick={(e) => {
        e.stopPropagation();
        onSelect(plot.plotId);
      }}
      onPointerOver={(e) => {
        e.stopPropagation();
        setHovered(true);
        document.body.style.cursor = 'pointer';
      }}
      onPointerOut={() => {
        setHovered(false);
        document.body.style.cursor = 'auto';
      }}
    >
      {/* Plot outer frame (stress indicator border) */}
      <mesh position={[0, 0.12, 0]} castShadow receiveShadow>
        <boxGeometry args={[4.8, 0.24, 4.8]} />
        <meshStandardMaterial
          color={isSelected ? '#38bdf8' : hovered ? '#e2e8f0' : bColor}
          emissive={isSelected ? '#0284c7' : plot.isIrrigating ? '#0369a1' : '#000000'}
          emissiveIntensity={isSelected ? 0.55 : plot.isIrrigating ? 0.22 : 0}
          roughness={0.72}
        />
      </mesh>

      {/* Center soil bed (moisture visual) */}
      <mesh position={[0, 0.18, 0]} receiveShadow>
        <boxGeometry args={[4.15, 0.22, 4.15]} />
        <meshStandardMaterial
          color={plot.crop === 'rice' && plot.soilMoisture >= 55 ? '#4a6b5d' : sColor}
          roughness={plot.soilMoisture >= 70 ? 0.35 : 0.92}
        />
      </mesh>

      {/* Active irrigation water sheen overlay */}
      {plot.isIrrigating && (
        <mesh ref={irrGlowRef} position={[0, 0.31, 0]}>
          <boxGeometry args={[4.05, 0.04, 4.05]} />
          <meshStandardMaterial
            color="#38bdf8"
            emissive="#0ea5e9"
            emissiveIntensity={0.65}
            transparent
            opacity={0.35}
          />
        </mesh>
      )}

      {/* Priority indicator bar along front edge */}
      <mesh position={[-1.9 + plot.irrigationPriority * 1.9, 0.34, 2.25]}>
        <boxGeometry args={[Math.max(0.1, plot.irrigationPriority * 3.8), 0.12, 0.18]} />
        <meshStandardMaterial
          color={plot.isIrrigating ? '#38bdf8' : '#cbd5e1'}
          emissive={plot.isIrrigating ? '#0284c7' : '#000000'}
          emissiveIntensity={plot.isIrrigating ? 0.6 : 0}
        />
      </mesh>

      {/* 5 distinct procedural voxel crops */}
      {cropSpots.map(([dx, dz], idx) => {
        const stressScale = plot.cropStress > 0.6 ? 0.78 : 1.0;

        if (plot.crop === 'maize') {
          const h = 1.65 * stageHeight * stressScale;
          return (
            <group key={idx} position={[dx, 0.28, dz]}>
              <mesh position={[0, h * 0.5, 0]} castShadow>
                <boxGeometry args={[0.28, h, 0.28]} />
                <meshStandardMaterial color={cColor} roughness={0.85} />
              </mesh>
              {stageLevel >= 1 && (
                <mesh position={[0.16, h * 0.62, 0]}>
                  <boxGeometry args={[0.16, 0.34, 0.16]} />
                  <meshStandardMaterial color={plot.cropStress > 0.5 ? '#d97706' : '#facc15'} />
                </mesh>
              )}
              {stageLevel >= 2 && (
                <mesh position={[0, h + 0.14, 0]}>
                  <boxGeometry args={[0.14, 0.26, 0.14]} />
                  <meshStandardMaterial color="#eab308" />
                </mesh>
              )}
            </group>
          );
        }

        if (plot.crop === 'wheat') {
          const h = 1.05 * stageHeight * stressScale;
          return (
            <group key={idx} position={[dx, 0.28, dz]}>
              <mesh position={[0, h * 0.5, 0]} castShadow>
                <boxGeometry args={[0.32, h, 0.32]} />
                <meshStandardMaterial color={stageLevel === 2 ? '#d4a72c' : cColor} roughness={0.85} />
              </mesh>
              {stageLevel === 2 && (
                <mesh position={[0, h + 0.08, 0]}>
                  <boxGeometry args={[0.24, 0.22, 0.24]} />
                  <meshStandardMaterial color="#f5d04c" />
                </mesh>
              )}
            </group>
          );
        }

        if (plot.crop === 'rice') {
          const h = 0.72 * stageHeight * stressScale;
          return (
            <group key={idx} position={[dx, 0.28, dz]}>
              <mesh position={[0, h * 0.5, 0]} castShadow>
                <boxGeometry args={[0.26, h, 0.26]} />
                <meshStandardMaterial color={cColor} roughness={0.8} />
              </mesh>
              {stageLevel === 2 && (
                <mesh position={[0.06, h + 0.04, 0]}>
                  <boxGeometry args={[0.2, 0.1, 0.14]} />
                  <meshStandardMaterial color="#bef264" />
                </mesh>
              )}
            </group>
          );
        }

        if (plot.crop === 'cotton') {
          const h = 0.95 * stageHeight * stressScale;
          return (
            <group key={idx} position={[dx, 0.28, dz]}>
              <mesh position={[0, h * 0.45, 0]} castShadow>
                <boxGeometry args={[0.42, h * 0.9, 0.42]} />
                <meshStandardMaterial color={cColor} roughness={0.9} />
              </mesh>
              {stageLevel === 2 && (
                <>
                  <mesh position={[0.14, h * 0.78, 0.12]}>
                    <boxGeometry args={[0.18, 0.18, 0.18]} />
                    <meshStandardMaterial color="#f8fafc" />
                  </mesh>
                  <mesh position={[-0.14, h * 0.68, -0.1]}>
                    <boxGeometry args={[0.16, 0.16, 0.16]} />
                    <meshStandardMaterial color="#f1f5f9" />
                  </mesh>
                </>
              )}
            </group>
          );
        }

        // Soybean: medium leafy shrub + visible pods when developing/mature
        const h = 0.85 * stageHeight * stressScale;
        return (
          <group key={idx} position={[dx, 0.28, dz]}>
            <mesh position={[0, h * 0.45, 0]} castShadow>
              <boxGeometry args={[0.46, h * 0.82, 0.46]} />
              <meshStandardMaterial color={cColor} roughness={0.88} />
            </mesh>
            {stageLevel >= 1 && (
              <mesh position={[0.18, h * 0.36, 0.15]}>
                <boxGeometry args={[0.12, 0.22, 0.12]} />
                <meshStandardMaterial color={stageLevel === 2 ? '#a16207' : '#84cc16'} />
              </mesh>
            )}
          </group>
        );
      })}

      {/* Low sensor confidence / dropout warning beacon */}
      {lowConfidence && (
        <mesh ref={beaconRef} position={[1.9, 2.2, -1.9]}>
          <octahedronGeometry args={[0.3, 0]} />
          <meshStandardMaterial
            color={plot.sensorDropout ? '#ef4444' : '#f59e0b'}
            emissive={plot.sensorDropout ? '#dc2626' : '#d97706'}
            emissiveIntensity={1.1}
          />
        </mesh>
      )}

      {/* Plot ID + crop label */}
      <Text
        position={[0, 0.55, 2.58]}
        fontSize={0.34}
        color={isSelected ? '#38bdf8' : '#f8fafc'}
        anchorX="center"
        anchorY="middle"
        outlineWidth={0.03}
        outlineColor="#0f172a"
      >
        {`${plot.plotId} · ${plot.crop.toUpperCase()}`}
      </Text>
    </group>
  );
}
