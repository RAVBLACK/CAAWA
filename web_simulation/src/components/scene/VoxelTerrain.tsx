import { useEffect, useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';

function seeded(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

interface TreeData {
  x: number;
  z: number;
  height: number;
  pine: boolean;
}

export function VoxelTerrain() {
  const hillsRef = useRef<THREE.InstancedMesh>(null);
  const cloudsRef = useRef<THREE.Group>(null);

  // Stepped voxel hills framing the farm valley
  const hillBlocks = useMemo(() => {
    const rng = seeded(77);
    const list: { x: number; y: number; z: number; h: number }[] = [];
    for (let x = -34; x <= 34; x += 2) {
      for (let z = -34; z <= 34; z += 2) {
        const distFarmX = Math.max(0, Math.abs(x) - 18.5);
        const distFarmZ = Math.max(0, Math.abs(z) - 21.5);
        const edgeDist = Math.hypot(distFarmX, distFarmZ);
        if (edgeDist < 2.2) continue;
        const wave = Math.sin(x * 0.14) * Math.cos(z * 0.13) + 0.5 * Math.sin((x + z) * 0.09);
        const layers = Math.min(5, Math.max(1, Math.floor((edgeDist * 0.24) + wave * 1.1 + rng() * 0.7)));
        for (let y = 0; y < layers; y++) {
          list.push({ x, y: -0.2 + y * 1.0, z, h: y === layers - 1 ? 1 : 0 });
        }
      }
    }
    return list;
  }, []);

  const trees = useMemo<TreeData[]>(() => {
    const spots: TreeData[] = [
      { x: -21, z: -18, height: 3, pine: false },
      { x: -22, z: -6, height: 4, pine: true },
      { x: -21, z: 7, height: 3, pine: false },
      { x: -22, z: 18, height: 4, pine: true },
      { x: 21, z: -19, height: 4, pine: true },
      { x: 22, z: -7, height: 3, pine: false },
      { x: 21, z: 6, height: 4, pine: true },
      { x: 22, z: 17, height: 3, pine: false },
      { x: -12, z: -23, height: 3, pine: false },
      { x: 3, z: -24, height: 4, pine: true },
      { x: 14, z: -23, height: 3, pine: false },
      { x: -13, z: 23, height: 4, pine: true },
      { x: 0, z: 24, height: 3, pine: false },
      { x: 13, z: 23, height: 4, pine: true },
    ];
    return spots;
  }, []);

  useEffect(() => {
    const mesh = hillsRef.current;
    if (!mesh) return;
    const dummy = new THREE.Object3D();
    const grass = new THREE.Color('#5f9c45');
    const grassDark = new THREE.Color('#528a3b');
    const dirt = new THREE.Color('#7a5738');
    hillBlocks.forEach((b, i) => {
      dummy.position.set(b.x, b.y, b.z);
      dummy.scale.set(2, 1, 2);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      mesh.setColorAt(i, b.h === 1 ? ((b.x + b.z) % 4 === 0 ? grass : grassDark) : dirt);
    });
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [hillBlocks]);

  useFrame((_, delta) => {
    if (cloudsRef.current) {
      cloudsRef.current.position.x += delta * 0.45;
      if (cloudsRef.current.position.x > 42) cloudsRef.current.position.x = -42;
    }
  });

  return (
    <group>
      {/* Main flat grass farm ground */}
      <mesh position={[0, -0.5, 0]} receiveShadow>
        <boxGeometry args={[42, 1, 46]} />
        <meshStandardMaterial color="#67a84a" roughness={0.95} />
      </mesh>

      {/* Earthy sub-slab skirt */}
      <mesh position={[0, -2.5, 0]}>
        <boxGeometry args={[72, 3, 72]} />
        <meshStandardMaterial color="#5d422a" roughness={1} />
      </mesh>

      {/* Central stone walkway running east-west */}
      <mesh position={[0, 0.02, 0]} receiveShadow>
        <boxGeometry args={[34, 0.08, 3.2]} />
        <meshStandardMaterial color="#9ea5ad" roughness={0.9} />
      </mesh>

      {/* Stepped voxel hills around valley */}
      <instancedMesh ref={hillsRef} args={[undefined, undefined, hillBlocks.length]} receiveShadow castShadow>
        <boxGeometry args={[1, 1, 1]} />
        <meshStandardMaterial roughness={0.92} />
      </instancedMesh>

      {/* Voxel trees */}
      {trees.map((t, idx) => (
        <group key={idx} position={[t.x, 0.2, t.z]}>
          <mesh position={[0, t.height * 0.5, 0]} castShadow receiveShadow>
            <boxGeometry args={[0.85, t.height, 0.85]} />
            <meshStandardMaterial color="#6e4726" roughness={0.95} />
          </mesh>
          {t.pine ? (
            <>
              <mesh position={[0, t.height + 0.3, 0]} castShadow>
                <boxGeometry args={[2.8, 1.3, 2.8]} />
                <meshStandardMaterial color="#2f6e3a" roughness={0.85} />
              </mesh>
              <mesh position={[0, t.height + 1.5, 0]} castShadow>
                <boxGeometry args={[2.0, 1.2, 2.0]} />
                <meshStandardMaterial color="#388144" roughness={0.85} />
              </mesh>
              <mesh position={[0, t.height + 2.6, 0]} castShadow>
                <boxGeometry args={[1.0, 1.0, 1.0]} />
                <meshStandardMaterial color="#45944f" roughness={0.85} />
              </mesh>
            </>
          ) : (
            <>
              <mesh position={[0, t.height + 0.8, 0]} castShadow>
                <boxGeometry args={[3.0, 1.8, 3.0]} />
                <meshStandardMaterial color="#4b9640" roughness={0.85} />
              </mesh>
              <mesh position={[0, t.height + 2.0, 0]} castShadow>
                <boxGeometry args={[1.8, 1.0, 1.8]} />
                <meshStandardMaterial color="#5ab04d" roughness={0.85} />
              </mesh>
            </>
          )}
        </group>
      ))}

      {/* Drifting voxel clouds */}
      <group ref={cloudsRef} position={[-10, 19, -8]}>
        {[
          [-14, 0, -6, 8, 1.2, 5],
          [8, 1.5, 4, 10, 1.4, 5],
          [24, 0.5, -10, 7, 1.2, 4],
          [-2, 1.0, 14, 9, 1.3, 4],
        ].map(([x, y, z, w, h, d], i) => (
          <mesh key={i} position={[x, y, z]}>
            <boxGeometry args={[w, h, d]} />
            <meshStandardMaterial color="#f8fafc" transparent opacity={0.82} roughness={1} />
          </mesh>
        ))}
      </group>
    </group>
  );
}
