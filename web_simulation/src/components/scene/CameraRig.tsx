import { useEffect, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import * as THREE from 'three';
import { useFarmStore } from '../../store/useFarmStore';

const FREE_POS = new THREE.Vector3(24, 21, 30);
const FREE_TARGET = new THREE.Vector3(0, 0, 0);
const TOP_POS = new THREE.Vector3(0, 44, 0.01);

export function CameraRig() {
  const controlsRef = useRef<OrbitControlsImpl>(null);
  const { camera } = useThree();
  const cameraMode = useFarmStore((s) => s.cameraMode);
  const cameraResetSignal = useFarmStore((s) => s.cameraResetSignal);
  const keys = useRef<Record<string, boolean>>({});
  const transitionGoal = useRef<{ pos: THREE.Vector3; target: THREE.Vector3 } | null>(null);

  useEffect(() => {
    const onDown = (e: KeyboardEvent) => {
      keys.current[e.code] = true;
    };
    const onUp = (e: KeyboardEvent) => {
      keys.current[e.code] = false;
    };
    window.addEventListener('keydown', onDown);
    window.addEventListener('keyup', onUp);
    return () => {
      window.removeEventListener('keydown', onDown);
      window.removeEventListener('keyup', onUp);
    };
  }, []);

  useEffect(() => {
    if (cameraMode === 'top_down') {
      transitionGoal.current = { pos: TOP_POS.clone(), target: FREE_TARGET.clone() };
    } else if (cameraMode === 'free') {
      transitionGoal.current = { pos: FREE_POS.clone(), target: FREE_TARGET.clone() };
    } else {
      transitionGoal.current = null;
    }
  }, [cameraMode, cameraResetSignal]);

  useFrame((_, delta) => {
    const controls = controlsRef.current;
    if (!controls || cameraMode === 'third_person') return;

    // Smooth preset transition
    if (transitionGoal.current) {
      const { pos, target } = transitionGoal.current;
      const k = Math.min(1, delta * 5);
      camera.position.lerp(pos, k);
      controls.target.lerp(target, k);
      if (camera.position.distanceTo(pos) < 0.15 && controls.target.distanceTo(target) < 0.15) {
        transitionGoal.current = null;
      }
      controls.update();
      return;
    }

    // WASD horizontal movement relative to camera look direction
    const moveSpeed = 18 * delta;
    const forward = new THREE.Vector3();
    camera.getWorldDirection(forward);
    forward.y = 0;
    if (forward.lengthSq() > 0) forward.normalize();
    const right = new THREE.Vector3().crossVectors(forward, THREE.Object3D.DEFAULT_UP).normalize();

    const offset = new THREE.Vector3();
    if (keys.current['KeyW'] || keys.current['ArrowUp']) offset.addScaledVector(forward, moveSpeed);
    if (keys.current['KeyS'] || keys.current['ArrowDown']) offset.addScaledVector(forward, -moveSpeed);
    if (keys.current['KeyD'] || keys.current['ArrowRight']) offset.addScaledVector(right, moveSpeed);
    if (keys.current['KeyA'] || keys.current['ArrowLeft']) offset.addScaledVector(right, -moveSpeed);

    if (offset.lengthSq() > 0) {
      camera.position.add(offset);
      controls.target.add(offset);
      controls.update();
    }
  });

  if (cameraMode === 'third_person') {
    return null;
  }

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      minDistance={8}
      maxDistance={65}
      maxPolarAngle={Math.PI / 2 - 0.08}
      onStart={() => {
        transitionGoal.current = null;
      }}
    />
  );
}
