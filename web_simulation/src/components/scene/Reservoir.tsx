import { useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import { Text } from '@react-three/drei';
import * as THREE from 'three';

interface ReservoirProps {
  liters: number;
  capacity: number;
}

export function Reservoir({ liters, capacity }: ReservoirProps) {
  const waterRef = useRef<THREE.Mesh>(null);
  const currentHeight = useRef(2.2);
  const targetFrac = Math.max(0.05, Math.min(1, liters / Math.max(1, capacity)));
  const maxWaterH = 3.2;

  useFrame((state, delta) => {
    const targetH = targetFrac * maxWaterH;
    currentHeight.current = THREE.MathUtils.lerp(currentHeight.current, targetH, Math.min(1, delta * 3.5));
    if (waterRef.current) {
      waterRef.current.scale.y = Math.max(0.06, currentHeight.current / maxWaterH);
      waterRef.current.position.y = 0.35 + (currentHeight.current * 0.5) + Math.sin(state.clock.elapsedTime * 2.2) * 0.025;
    }
  });

  const fillPct = Math.round(targetFrac * 100);

  return (
    <group position={[0, 0, 0]}>
      {/* Stone-brick base plinth */}
      <mesh position={[0, 0.25, 0]} castShadow receiveShadow>
        <boxGeometry args={[7.8, 0.5, 5.4]} />
        <meshStandardMaterial color="#64748b" roughness={0.9} />
      </mesh>

      {/* Low stone retaining curb */}
      {[
        [0, 0.65, -2.5, 7.6, 0.4, 0.4],
        [0, 0.65, 2.5, 7.6, 0.4, 0.4],
        [-3.6, 0.65, 0, 0.4, 0.4, 4.6],
        [3.6, 0.65, 0, 0.4, 0.4, 4.6],
      ].map(([x, y, z, w, h, d], i) => (
        <mesh key={i} position={[x, y, z]} castShadow receiveShadow>
          <boxGeometry args={[w, h, d]} />
          <meshStandardMaterial color="#475569" roughness={0.85} />
        </mesh>
      ))}

      {/* Glass tank walls */}
      {[
        [0, 2.0, -2.4, 7.2, 3.3, 0.14],
        [0, 2.0, 2.4, 7.2, 3.3, 0.14],
        [-3.53, 2.0, 0, 0.14, 3.3, 4.8],
        [3.53, 2.0, 0, 0.14, 3.3, 4.8],
      ].map(([x, y, z, w, h, d], i) => (
        <mesh key={i} position={[x, y, z]}>
          <boxGeometry args={[w, h, d]} />
          <meshPhysicalMaterial color="#bae6fd" transparent opacity={0.22} roughness={0.12} metalness={0.05} />
        </mesh>
      ))}

      {/* Animated water volume */}
      <mesh ref={waterRef} position={[0, 1.9, 0]}>
        <boxGeometry args={[6.9, maxWaterH, 4.6]} />
        <meshStandardMaterial
          color="#0ea5e9"
          emissive="#0369a1"
          emissiveIntensity={0.28}
          transparent
          opacity={0.84}
          roughness={0.15}
        />
      </mesh>

      {/* Corner lantern pillars */}
      {[
        [-3.6, -2.5],
        [3.6, -2.5],
        [-3.6, 2.5],
        [3.6, 2.5],
      ].map(([x, z], i) => (
        <group key={i} position={[x, 0, z]}>
          <mesh position={[0, 2.1, 0]} castShadow>
            <boxGeometry args={[0.45, 3.6, 0.45]} />
            <meshStandardMaterial color="#334155" roughness={0.8} />
          </mesh>
          <mesh position={[0, 4.0, 0]}>
            <boxGeometry args={[0.55, 0.45, 0.55]} />
            <meshStandardMaterial color="#fde68a" emissive="#fbbf24" emissiveIntensity={1.2} />
          </mesh>
        </group>
      ))}

      {/* Floating reservoir label */}
      <Text
        position={[0, 4.65, 0]}
        fontSize={0.55}
        color="#e0f2fe"
        anchorX="center"
        anchorY="middle"
        outlineWidth={0.04}
        outlineColor="#0f172a"
      >
        {`RESERVOIR ${fillPct}%`}
      </Text>
    </group>
  );
}
