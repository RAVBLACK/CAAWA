import { useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import type { WeatherCondition } from '../../types/simulation';

interface WeatherEffectsProps {
  condition: WeatherCondition;
}

const CLOUD_LAYOUT: [number, number, number, number][] = [
  [-22, 20, -14, 1.4],
  [-4, 22, -20, 1.2],
  [16, 19, -10, 1.6],
  [-18, 21, 12, 1.1],
  [10, 23, 18, 1.5],
  [24, 20, 2, 1.0],
];

export function WeatherEffects({ condition }: WeatherEffectsProps) {
  const cloudsRef = useRef<THREE.Group>(null);
  const rainRef = useRef<THREE.InstancedMesh>(null);

  const isRain = condition === 'rain';
  const isCloudy = condition === 'cloudy' || isRain;
  const isDrought = condition === 'drought';

  const skyColor = isRain ? '#6b7f94' : isCloudy ? '#9fb5c9' : isDrought ? '#d9cfa8' : '#8cc8ff';
  const fogColor = isRain ? '#7f93a8' : isCloudy ? '#b0c4d4' : isDrought ? '#e6d8b5' : '#bae6fd';
  const sunIntensity = isRain ? 0.65 : isCloudy ? 1.0 : isDrought ? 2.15 : 1.7;
  const hemiIntensity = isRain ? 0.72 : isCloudy ? 0.85 : isDrought ? 1.0 : 0.95;

  const rainCount = 360;
  const rainSeeds = useMemo(() => {
    const arr: { x: number; y: number; z: number; speed: number }[] = [];
    for (let i = 0; i < rainCount; i++) {
      arr.push({
        x: ((i * 73) % 58) - 29,
        y: ((i * 29) % 24) + 1,
        z: ((i * 47) % 58) - 29,
        speed: 18 + (i % 7) * 1.8,
      });
    }
    return arr;
  }, []);
  const dummy = useMemo(() => new THREE.Object3D(), []);

  useFrame((_, rawDelta) => {
    const dt = Math.min(0.05, rawDelta);
    if (cloudsRef.current) {
      cloudsRef.current.position.x += dt * (isRain ? 1.8 : 0.75);
      if (cloudsRef.current.position.x > 26) cloudsRef.current.position.x = -26;
    }
    if (isRain && rainRef.current) {
      for (let i = 0; i < rainCount; i++) {
        const p = rainSeeds[i];
        p.y -= p.speed * dt;
        if (p.y < 0.2) p.y = 22 + (i % 5);
        dummy.position.set(p.x, p.y, p.z);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        rainRef.current.setMatrixAt(i, dummy.matrix);
      }
      rainRef.current.instanceMatrix.needsUpdate = true;
    }
  });

  return (
    <>
      <color attach="background" args={[skyColor]} />
      <fog attach="fog" args={[fogColor, isDrought ? 38 : 48, 125]} />

      <hemisphereLight args={[isDrought ? '#fff3d1' : '#e0f2fe', '#4d7c3f', hemiIntensity]} />
      <directionalLight
        position={[26, 36, 22]}
        color={isDrought ? '#ffe6b3' : isRain ? '#cbd5e1' : '#ffffff'}
        intensity={sunIntensity}
        castShadow
        shadow-mapSize-width={2048}
        shadow-mapSize-height={2048}
        shadow-camera-left={-30}
        shadow-camera-right={30}
        shadow-camera-top={30}
        shadow-camera-bottom={-30}
        shadow-camera-near={5}
        shadow-camera-far={95}
        shadow-bias={-0.0004}
      />

      {/* Blocky Minecraft-style drifting clouds */}
      <group ref={cloudsRef}>
        {CLOUD_LAYOUT.map(([x, y, z, s], idx) => (
          <mesh key={idx} position={[x, y, z]}>
            <boxGeometry args={[6.5 * s, 1.1, 4.0 * s]} />
            <meshStandardMaterial
              color={isRain ? '#94a3b8' : isCloudy ? '#e2e8f0' : '#ffffff'}
              roughness={1}
              transparent
              opacity={isCloudy ? 0.92 : isDrought ? 0.35 : 0.78}
            />
          </mesh>
        ))}
      </group>

      {/* Lightweight animated rainfall */}
      {isRain && (
        <instancedMesh ref={rainRef} args={[undefined, undefined, rainCount]}>
          <boxGeometry args={[0.05, 0.75, 0.05]} />
          <meshBasicMaterial color="#93c5fd" transparent opacity={0.72} />
        </instancedMesh>
      )}
    </>
  );
}
