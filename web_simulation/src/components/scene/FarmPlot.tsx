import { useMemo, useRef, useState } from 'react';
import { useFrame } from '@react-three/fiber';
import { Text } from '@react-three/drei';
import * as THREE from 'three';
import type { PlotState } from '../../types/simulation';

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

function cropColor(stress: number, crop: 'wheat' | 'maize'): string {
  if (stress >= 0.55) return '#c28f32'; // severe dry yellow-brown
  if (stress >= 0.25) return crop === 'wheat' ? '#b8ba36' : '#96b336'; // moderate yellow-green
  return crop === 'wheat' ? '#6fb33b' : '#2f8f46'; // lush healthy green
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

  const stageHeight =
    plot.growthStage === 'mid_season'
      ? 1.0
      : plot.growthStage === 'development'
        ? 0.72
        : plot.growthStage === 'late_season'
          ? 0.88
          : 0.42;

  const cropSpots = useMemo(() => {
    const pts: [number, number][] = [];
    for (let dx = -1.4; dx <= 1.41; dx += 0.93) {
      for (let dz = -1.4; dz <= 1.41; dz += 0.93) {
        pts.push([dx, dz]);
      }
    }
    return pts;
  }, []);

  const lowConfidence = plot.sensorDropout || plot.sensorConfidence < 0.45;
  const sColor = soilColor(plot.soilMoisture);
  const cColor = cropColor(plot.cropStress, plot.crop);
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
          emissiveIntensity={isSelected ? 0.55 : plot.isIrrigating ? 0.2 : 0}
          roughness={0.7}
        />
      </mesh>

      {/* Center soil bed (moisture visual) */}
      <mesh position={[0, 0.18, 0]} receiveShadow>
        <boxGeometry args={[4.15, 0.22, 4.15]} />
        <meshStandardMaterial
          color={sColor}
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

      {/* Wheat / Maize voxel crops */}
      {cropSpots.map(([dx, dz], idx) => {
        const h = (plot.crop === 'maize' ? 1.55 : 0.95) * stageHeight * (plot.cropStress > 0.6 ? 0.78 : 1.0);
        const w = plot.crop === 'maize' ? 0.34 : 0.42;
        return (
          <group key={idx} position={[dx, 0.28, dz]}>
            <mesh position={[0, h * 0.5, 0]} castShadow>
              <boxGeometry args={[w, h, w]} />
              <meshStandardMaterial color={cColor} roughness={0.85} />
            </mesh>
            {plot.crop === 'maize' && (
              <mesh position={[0, h + 0.14, 0]}>
                <boxGeometry args={[0.16, 0.28, 0.16]} />
                <meshStandardMaterial color={plot.cropStress > 0.5 ? '#d97706' : '#facc15'} />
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

      {/* Plot ID label */}
      <Text
        position={[0, 0.55, 2.55]}
        fontSize={0.4}
        color={isSelected ? '#38bdf8' : '#f8fafc'}
        anchorX="center"
        anchorY="middle"
        outlineWidth={0.03}
        outlineColor="#0f172a"
      >
        {plot.plotId}
      </Text>
    </group>
  );
}
