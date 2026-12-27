import { useMemo, useRef, useState } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import type { CropType, PlotState } from '../../types/simulation';

interface FarmPlotProps {
  plot: PlotState;
  isSelected: boolean;
  onSelect: (plotId: string) => void;
}

function soilColor(moisturePct: number, crop: CropType): string {
  if (crop === 'rice' && moisturePct >= 58) return '#48685c'; // shallow wet paddy
  if (moisturePct >= 70) return '#3a2414'; // dark wet earth
  if (moisturePct >= 48) return '#6b4426'; // moist loam
  if (moisturePct >= 30) return '#926740'; // drying soil
  return '#b58d61'; // dry dusty earth
}

function cropBaseColor(stress: number, crop: CropType): string {
  if (stress >= 0.50) return '#bfa042'; // dry yellowed crop
  if (stress >= 0.25) return crop === 'wheat' ? '#c8b63a' : '#8fb03a';
  switch (crop) {
    case 'wheat':
      return '#67ab38';
    case 'maize':
      return '#2e8642';
    case 'rice':
      return '#4fc156';
    case 'cotton':
      return '#3c7a4d';
    case 'soybean':
      return '#499442';
  }
}

export function FarmPlot({ plot, isSelected, onSelect }: FarmPlotProps) {
  const [hovered, setHovered] = useState(false);
  const irrGlowRef = useRef<THREE.Mesh>(null);

  const stageLevel =
    plot.growthStage === 'initial' ? 0 : plot.growthStage === 'development' ? 1 : 2;
  const stageHeight = stageLevel === 0 ? 0.38 : stageLevel === 1 ? 0.72 : 1.0;

  // Neat connected crop rows inside each field
  const cropSpots = useMemo(() => {
    const pts: [number, number][] = [];
    const stepX = plot.crop === 'rice' ? 0.68 : 0.88;
    const stepZ = plot.crop === 'rice' ? 0.78 : 0.96;
    for (let dx = -1.75; dx <= 1.76; dx += stepX) {
      for (let dz = -1.75; dz <= 1.76; dz += stepZ) {
        pts.push([dx, dz]);
      }
    }
    return pts;
  }, [plot.crop]);

  const sColor = soilColor(plot.soilMoisture, plot.crop);
  const cColor = cropBaseColor(plot.cropStress, plot.crop);
  const bundColor = isSelected ? '#38bdf8' : hovered ? '#d6c7a1' : '#7b6344';

  useFrame((state) => {
    if (irrGlowRef.current) {
      const mat = irrGlowRef.current.material as THREE.MeshStandardMaterial;
      mat.opacity = 0.24 + Math.sin(state.clock.elapsedTime * 5 + plot.index) * 0.1;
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
      {/* Natural low earthen bund separating connected farm fields */}
      <mesh position={[0, 0.07, 0]} receiveShadow>
        <boxGeometry args={[5.08, 0.14, 5.08]} />
        <meshStandardMaterial
          color={bundColor}
          emissive={isSelected ? '#0284c7' : '#000000'}
          emissiveIntensity={isSelected ? 0.3 : 0}
          roughness={0.95}
        />
      </mesh>

      {/* Tilled natural soil bed */}
      <mesh position={[0, 0.11, 0]} receiveShadow>
        <boxGeometry args={[4.68, 0.12, 4.68]} />
        <meshStandardMaterial
          color={sColor}
          roughness={plot.soilMoisture >= 68 ? 0.38 : 0.94}
        />
      </mesh>

      {/* Subtle irrigation water sheen when actually receiving water */}
      {plot.isIrrigating && (
        <mesh ref={irrGlowRef} position={[0, 0.185, 0]}>
          <boxGeometry args={[4.6, 0.03, 4.6]} />
          <meshStandardMaterial
            color="#38bdf8"
            emissive="#0ea5e9"
            emissiveIntensity={0.45}
            transparent
            opacity={0.28}
          />
        </mesh>
      )}

      {/* 5 distinct natural Minecraft-style crops planted in rows */}
      {cropSpots.map(([dx, dz], idx) => {
        const wiltScale = plot.cropStress > 0.55 ? 0.78 : 1.0;

        if (plot.crop === 'maize') {
          const h = 1.65 * stageHeight * wiltScale;
          return (
            <group key={idx} position={[dx, 0.17, dz]}>
              <mesh position={[0, h * 0.5, 0]} castShadow>
                <boxGeometry args={[0.24, h, 0.24]} />
                <meshStandardMaterial color={cColor} roughness={0.86} />
              </mesh>
              {stageLevel >= 1 && (
                <>
                  <mesh position={[0.16, h * 0.58, 0]}>
                    <boxGeometry args={[0.26, 0.1, 0.12]} />
                    <meshStandardMaterial color={cColor} roughness={0.9} />
                  </mesh>
                  <mesh position={[-0.14, h * 0.45, 0.08]}>
                    <boxGeometry args={[0.15, 0.3, 0.15]} />
                    <meshStandardMaterial color={plot.cropStress > 0.5 ? '#c47e27' : '#f4c531'} />
                  </mesh>
                </>
              )}
              {stageLevel >= 2 && (
                <mesh position={[0, h + 0.12, 0]}>
                  <boxGeometry args={[0.12, 0.24, 0.12]} />
                  <meshStandardMaterial color="#e0b22d" />
                </mesh>
              )}
            </group>
          );
        }

        if (plot.crop === 'wheat') {
          const h = 1.05 * stageHeight * wiltScale;
          return (
            <group key={idx} position={[dx, 0.17, dz]}>
              <mesh position={[0, h * 0.5, 0]} castShadow>
                <boxGeometry args={[0.28, h, 0.28]} />
                <meshStandardMaterial color={stageLevel === 2 ? '#d4a72c' : cColor} roughness={0.88} />
              </mesh>
              {stageLevel === 2 && (
                <mesh position={[0, h + 0.07, 0]}>
                  <boxGeometry args={[0.2, 0.2, 0.2]} />
                  <meshStandardMaterial color="#f2cf4e" />
                </mesh>
              )}
            </group>
          );
        }

        if (plot.crop === 'rice') {
          const h = 0.72 * stageHeight * wiltScale;
          return (
            <group key={idx} position={[dx, 0.17, dz]}>
              <mesh position={[0, h * 0.5, 0]} castShadow>
                <boxGeometry args={[0.24, h, 0.24]} />
                <meshStandardMaterial color={cColor} roughness={0.82} />
              </mesh>
              {stageLevel === 2 && (
                <mesh position={[0.05, h + 0.04, 0]}>
                  <boxGeometry args={[0.18, 0.09, 0.14]} />
                  <meshStandardMaterial color="#c4e85c" />
                </mesh>
              )}
            </group>
          );
        }

        if (plot.crop === 'cotton') {
          const h = 0.92 * stageHeight * wiltScale;
          return (
            <group key={idx} position={[dx, 0.17, dz]}>
              <mesh position={[0, h * 0.45, 0]} castShadow>
                <boxGeometry args={[0.42, h * 0.88, 0.42]} />
                <meshStandardMaterial color={cColor} roughness={0.92} />
              </mesh>
              {stageLevel === 2 && (
                <>
                  <mesh position={[0.14, h * 0.76, 0.12]}>
                    <boxGeometry args={[0.17, 0.17, 0.17]} />
                    <meshStandardMaterial color="#f8fafc" />
                  </mesh>
                  <mesh position={[-0.13, h * 0.66, -0.1]}>
                    <boxGeometry args={[0.15, 0.15, 0.15]} />
                    <meshStandardMaterial color="#f1f5f9" />
                  </mesh>
                </>
              )}
            </group>
          );
        }

        // Soybean
        const h = 0.82 * stageHeight * wiltScale;
        return (
          <group key={idx} position={[dx, 0.17, dz]}>
            <mesh position={[0, h * 0.44, 0]} castShadow>
              <boxGeometry args={[0.44, h * 0.8, 0.44]} />
              <meshStandardMaterial color={cColor} roughness={0.88} />
            </mesh>
            {stageLevel >= 1 && (
              <mesh position={[0.17, h * 0.34, 0.14]}>
                <boxGeometry args={[0.11, 0.2, 0.11]} />
                <meshStandardMaterial color={stageLevel === 2 ? '#a16207' : '#84cc16'} />
              </mesh>
            )}
          </group>
        );
      })}
    </group>
  );
}
