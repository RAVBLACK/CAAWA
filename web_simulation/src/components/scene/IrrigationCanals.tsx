import { useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import type { PlotState } from '../../types/simulation';

interface IrrigationCanalsProps {
  plots: PlotState[];
}

function WaterPulse({ targetX, targetZ, index }: { targetX: number; targetZ: number; index: number }) {
  const pulse1 = useRef<THREE.Mesh>(null);
  const pulse2 = useRef<THREE.Mesh>(null);

  const trunkZ = targetZ < 0 ? -5.8 : 5.8;

  const updatePulse = (mesh: THREE.Mesh | null, t: number) => {
    if (!mesh) return;
    // Path: (0, 0) -> (0, trunkZ) -> (targetX, trunkZ) -> (targetX, targetZ)
    if (t < 0.3) {
      const k = t / 0.3;
      mesh.position.set(0, 0.28, THREE.MathUtils.lerp(targetZ < 0 ? -2.6 : 2.6, trunkZ, k));
    } else if (t < 0.72) {
      const k = (t - 0.3) / 0.42;
      mesh.position.set(THREE.MathUtils.lerp(0, targetX, k), 0.28, trunkZ);
    } else {
      const k = (t - 0.72) / 0.28;
      mesh.position.set(targetX, 0.28, THREE.MathUtils.lerp(trunkZ, targetZ, k));
    }
  };

  useFrame((state) => {
    const base = (state.clock.elapsedTime * 0.55 + index * 0.13) % 1;
    updatePulse(pulse1.current, base);
    updatePulse(pulse2.current, (base + 0.5) % 1);
  });

  return (
    <>
      <mesh ref={pulse1}>
        <boxGeometry args={[0.38, 0.24, 0.38]} />
        <meshStandardMaterial color="#7dd3fc" emissive="#38bdf8" emissiveIntensity={1.6} />
      </mesh>
      <mesh ref={pulse2}>
        <boxGeometry args={[0.32, 0.2, 0.32]} />
        <meshStandardMaterial color="#bae6fd" emissive="#0ea5e9" emissiveIntensity={1.4} />
      </mesh>
    </>
  );
}

export function IrrigationCanals({ plots }: IrrigationCanalsProps) {
  const uniqueCols = [-12.4, -6.2, 0, 6.2, 12.4];

  return (
    <group>
      {/* Main North & South distributor canals */}
      {[-5.8, 5.8].map((z) => (
        <group key={z} position={[0, 0.08, z]}>
          <mesh receiveShadow>
            <boxGeometry args={[26.2, 0.14, 1.1]} />
            <meshStandardMaterial color="#475569" roughness={0.9} />
          </mesh>
          <mesh position={[0, 0.05, 0]}>
            <boxGeometry args={[25.6, 0.1, 0.65]} />
            <meshStandardMaterial color="#0284c7" emissive="#0369a1" emissiveIntensity={0.2} roughness={0.2} />
          </mesh>
        </group>
      ))}

      {/* Central feeders from reservoir to North/South distributor canals */}
      {[-4.1, 4.1].map((z) => (
        <group key={z} position={[0, 0.08, z]}>
          <mesh receiveShadow>
            <boxGeometry args={[1.1, 0.14, 3.6]} />
            <meshStandardMaterial color="#475569" roughness={0.9} />
          </mesh>
          <mesh position={[0, 0.05, 0]}>
            <boxGeometry args={[0.65, 0.1, 3.4]} />
            <meshStandardMaterial color="#0284c7" emissive="#0369a1" emissiveIntensity={0.2} roughness={0.2} />
          </mesh>
        </group>
      ))}

      {/* Branch feeder pipes into each column of plots */}
      {uniqueCols.map((x) => (
        <group key={x}>
          {[-11.0, 11.0].map((z) => (
            <group key={z} position={[x, 0.06, z]}>
              <mesh receiveShadow>
                <boxGeometry args={[0.7, 0.12, 10.6]} />
                <meshStandardMaterial color="#475569" roughness={0.9} />
              </mesh>
              <mesh position={[0, 0.04, 0]}>
                <boxGeometry args={[0.36, 0.08, 10.4]} />
                <meshStandardMaterial color="#0ea5e9" roughness={0.25} />
              </mesh>
            </group>
          ))}
        </group>
      ))}

      {/* Animated water pulses flowing only to plots actively receiving water */}
      {plots
        .filter((p) => p.isIrrigating)
        .map((p) => (
          <WaterPulse key={p.plotId} targetX={p.worldX} targetZ={p.worldZ} index={p.index} />
        ))}
    </group>
  );
}
