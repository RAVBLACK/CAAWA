import { useEffect, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import { PointerLockControls } from '@react-three/drei';
import type { PointerLockControls as PointerLockControlsImpl } from 'three-stdlib';
import * as THREE from 'three';
import { useFarmStore } from '../../store/useFarmStore';

const EYE_HEIGHT = 1.75;
const WALK_SPEED = 7.0;
const SPRINT_MULT = 1.65;
const JUMP_VEL = 7.2;
const GRAVITY = 20.0;
const FARM_LIMIT = 27.5;

function collides(x: number, z: number): boolean {
  // Farm outer fence boundary
  if (Math.abs(x) > FARM_LIMIT || Math.abs(z) > FARM_LIMIT) return true;
  // Central water reservoir obstacle at (0, 0), approx 7.2 x 7.2 box
  if (Math.abs(x) < 4.3 && Math.abs(z) < 4.3) return true;
  return false;
}

interface FirstPersonPlayerProps {
  onLockChange: (locked: boolean) => void;
}

export function FirstPersonPlayer({ onLockChange }: FirstPersonPlayerProps) {
  const { camera, gl } = useThree();
  const cameraMode = useFarmStore((s) => s.cameraMode);
  const controlsRef = useRef<PointerLockControlsImpl | null>(null);
  const keys = useRef<Record<string, boolean>>({});
  const velY = useRef(0);
  const grounded = useRef(true);
  const fwd = useRef(new THREE.Vector3());
  const right = useRef(new THREE.Vector3());
  const move = useRef(new THREE.Vector3());

  useEffect(() => {
    if (cameraMode !== 'first_person') return;
    // Start player on the south avenue facing the central reservoir & plots
    camera.position.set(0, EYE_HEIGHT, 6.2);
    camera.lookAt(0, EYE_HEIGHT, -10);
  }, [camera, cameraMode]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      keys.current[e.code] = true;
      if (e.code === 'Space' && grounded.current && cameraMode === 'first_person') {
        velY.current = JUMP_VEL;
        grounded.current = false;
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      keys.current[e.code] = false;
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
    };
  }, [cameraMode]);

  useEffect(() => {
    const dom = gl.domElement;
    const handleClick = () => {
      if (cameraMode === 'first_person' && controlsRef.current && !controlsRef.current.isLocked) {
        controlsRef.current.lock();
      }
    };
    dom.addEventListener('click', handleClick);
    return () => dom.removeEventListener('click', handleClick);
  }, [gl, cameraMode]);

  useFrame((_, rawDelta) => {
    if (cameraMode !== 'first_person') return;
    const dt = Math.min(0.05, rawDelta);
    const k = keys.current;
    const speed = WALK_SPEED * (k['ShiftLeft'] || k['ShiftRight'] ? SPRINT_MULT : 1.0);

    camera.getWorldDirection(fwd.current);
    fwd.current.y = 0;
    if (fwd.current.lengthSq() > 1e-6) fwd.current.normalize();
    right.current.crossVectors(fwd.current, THREE.Object3D.DEFAULT_UP).normalize();

    move.current.set(0, 0, 0);
    if (k['KeyW']) move.current.add(fwd.current);
    if (k['KeyS']) move.current.sub(fwd.current);
    if (k['KeyD']) move.current.add(right.current);
    if (k['KeyA']) move.current.sub(right.current);

    if (move.current.lengthSq() > 1e-6) {
      move.current.normalize().multiplyScalar(speed * dt);
      const nextX = camera.position.x + move.current.x;
      const nextZ = camera.position.z + move.current.z;
      if (!collides(nextX, camera.position.z)) camera.position.x = nextX;
      if (!collides(camera.position.x, nextZ)) camera.position.z = nextZ;
    }

    // Simple jump & gravity
    if (!grounded.current || camera.position.y > EYE_HEIGHT) {
      velY.current -= GRAVITY * dt;
      camera.position.y += velY.current * dt;
      if (camera.position.y <= EYE_HEIGHT) {
        camera.position.y = EYE_HEIGHT;
        velY.current = 0;
        grounded.current = true;
      }
    }
  });

  if (cameraMode !== 'first_person') return null;

  return (
    <PointerLockControls
      ref={controlsRef}
      onLock={() => onLockChange(true)}
      onUnlock={() => onLockChange(false)}
    />
  );
}
