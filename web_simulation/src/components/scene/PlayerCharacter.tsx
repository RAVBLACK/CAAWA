import { useEffect, useMemo, useRef } from 'react';
import { useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { useFarmStore } from '../../store/useFarmStore';

const TREE_SPOTS: [number, number][] = [
  [-21, -18], [-22, -6], [-21, 7], [-22, 18],
  [21, -19], [22, -7], [21, 6], [22, 17],
  [-12, -23], [3, -24], [14, -23],
  [-13, 23], [0, 24], [13, 23],
];

const PLAYER_RADIUS = 0.45;
const WALK_SPEED = 6.8;
const SPRINT_SPEED = 11.5;
const GRAVITY = 26.0;
const JUMP_VELOCITY = 9.2;

function resolveCollisions(x: number, z: number): { x: number; z: number } {
  let nx = Math.max(-19.2, Math.min(19.2, x));
  let nz = Math.max(-21.2, Math.min(21.2, z));

  // Central reservoir plinth AABB collision ([-4.1, 4.1] x [-2.9, 2.9])
  const rx = 4.1 + PLAYER_RADIUS;
  const rz = 2.9 + PLAYER_RADIUS;
  if (Math.abs(nx) < rx && Math.abs(nz) < rz) {
    const overlapX = rx - Math.abs(nx);
    const overlapZ = rz - Math.abs(nz);
    if (overlapX < overlapZ) {
      nx = nx >= 0 ? rx : -rx;
    } else {
      nz = nz >= 0 ? rz : -rz;
    }
  }

  // Tree trunk radial collisions
  const minTreeDist = 0.7 + PLAYER_RADIUS;
  for (const [tx, tz] of TREE_SPOTS) {
    const dx = nx - tx;
    const dz = nz - tz;
    const dist = Math.hypot(dx, dz);
    if (dist > 0.0001 && dist < minTreeDist) {
      const push = (minTreeDist - dist) / dist;
      nx += dx * push;
      nz += dz * push;
    }
  }

  return { x: nx, z: nz };
}

function lerpAngle(current: number, target: number, alpha: number): number {
  let diff = target - current;
  while (diff > Math.PI) diff -= Math.PI * 2;
  while (diff < -Math.PI) diff += Math.PI * 2;
  return current + diff * alpha;
}

export function PlayerCharacter() {
  const { camera, gl } = useThree();
  const cameraMode = useFarmStore((s) => s.cameraMode);
  const cameraResetSignal = useFarmStore((s) => s.cameraResetSignal);
  const plots = useFarmStore((s) => s.plots);

  const rootRef = useRef<THREE.Group>(null);
  const leftArmRef = useRef<THREE.Group>(null);
  const rightArmRef = useRef<THREE.Group>(null);
  const leftLegRef = useRef<THREE.Group>(null);
  const rightLegRef = useRef<THREE.Group>(null);
  const bodyRef = useRef<THREE.Group>(null);

  const posRef = useRef(new THREE.Vector3(0, 0, 5.2));
  const velYRef = useRef(0);
  const groundedRef = useRef(true);
  const facingYawRef = useRef(Math.PI);
  const animPhaseRef = useRef(0);

  // Third-person orbit camera angles around player
  const camYawRef = useRef(0);
  const camPitchRef = useRef(0.36);
  const camDistRef = useRef(9.5);
  const isDraggingRef = useRef(false);
  const lastPointerRef = useRef({ x: 0, y: 0 });
  const keysRef = useRef<Record<string, boolean>>({});

  // Cache plot bounds for gentle step-up height
  const plotRects = useMemo(
    () => plots.map((p) => ({ x: p.worldX, z: p.worldZ })),
    [plots],
  );

  // Reset player & camera on reset signal
  useEffect(() => {
    if (cameraMode === 'third_person') {
      camYawRef.current = 0;
      camPitchRef.current = 0.36;
      camDistRef.current = 9.5;
    }
  }, [cameraResetSignal, cameraMode]);

  useEffect(() => {
    const dom = gl.domElement;

    const onKeyDown = (e: KeyboardEvent) => {
      if (['INPUT', 'SELECT', 'TEXTAREA'].includes((e.target as HTMLElement)?.tagName)) return;
      keysRef.current[e.code] = true;
    };
    const onKeyUp = (e: KeyboardEvent) => {
      keysRef.current[e.code] = false;
    };
    const onPointerDown = (e: PointerEvent) => {
      if (useFarmStore.getState().cameraMode !== 'third_person') return;
      isDraggingRef.current = true;
      lastPointerRef.current = { x: e.clientX, y: e.clientY };
    };
    const onPointerMove = (e: PointerEvent) => {
      if (!isDraggingRef.current || useFarmStore.getState().cameraMode !== 'third_person') return;
      const dx = e.clientX - lastPointerRef.current.x;
      const dy = e.clientY - lastPointerRef.current.y;
      lastPointerRef.current = { x: e.clientX, y: e.clientY };
      camYawRef.current -= dx * 0.0065;
      camPitchRef.current = Math.max(0.08, Math.min(1.18, camPitchRef.current + dy * 0.0055));
    };
    const onPointerUp = () => {
      isDraggingRef.current = false;
    };
    const onWheel = (e: WheelEvent) => {
      if (useFarmStore.getState().cameraMode !== 'third_person') return;
      camDistRef.current = Math.max(4.5, Math.min(18.0, camDistRef.current + e.deltaY * 0.006));
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    dom.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    dom.addEventListener('wheel', onWheel, { passive: true });
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      dom.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerUp);
      dom.removeEventListener('wheel', onWheel);
    };
  }, [gl]);

  useFrame((state, rawDelta) => {
    const dt = Math.min(0.05, rawDelta);
    const root = rootRef.current;
    if (!root) return;

    const isThirdPerson = cameraMode === 'third_person';
    let moving = false;
    let sprinting = false;

    if (isThirdPerson) {
      const keys = keysRef.current;
      let moveF = 0;
      let moveR = 0;
      if (keys['KeyW'] || keys['ArrowUp']) moveF += 1;
      if (keys['KeyS'] || keys['ArrowDown']) moveF -= 1;
      if (keys['KeyD'] || keys['ArrowRight']) moveR += 1;
      if (keys['KeyA'] || keys['ArrowLeft']) moveR -= 1;

      sprinting = Boolean(keys['ShiftLeft'] || keys['ShiftRight']);
      const speed = sprinting ? SPRINT_SPEED : WALK_SPEED;

      if (moveF !== 0 || moveR !== 0) {
        moving = true;
        // Camera-relative horizontal basis derived from camYaw
        const forward = new THREE.Vector3(-Math.sin(camYawRef.current), 0, -Math.cos(camYawRef.current));
        const right = new THREE.Vector3(Math.cos(camYawRef.current), 0, -Math.sin(camYawRef.current));
        const dir = new THREE.Vector3()
          .addScaledVector(forward, moveF)
          .addScaledVector(right, moveR)
          .normalize();

        const next = resolveCollisions(
          posRef.current.x + dir.x * speed * dt,
          posRef.current.z + dir.z * speed * dt,
        );
        posRef.current.x = next.x;
        posRef.current.z = next.z;

        const targetYaw = Math.atan2(dir.x, dir.z);
        facingYawRef.current = lerpAngle(facingYawRef.current, targetYaw, Math.min(1, dt * 12));
      }

      // Jump
      if (keys['Space'] && groundedRef.current) {
        velYRef.current = JUMP_VELOCITY;
        groundedRef.current = false;
      }
    }

    // Ground height (smooth step-up onto farm plot decks)
    let groundY = 0;
    for (const r of plotRects) {
      if (Math.abs(posRef.current.x - r.x) < 2.35 && Math.abs(posRef.current.z - r.z) < 2.35) {
        groundY = 0.24;
        break;
      }
    }

    // Gravity & landing
    velYRef.current -= GRAVITY * dt;
    posRef.current.y += velYRef.current * dt;
    if (posRef.current.y <= groundY) {
      posRef.current.y = groundY;
      velYRef.current = 0;
      groundedRef.current = true;
    }

    // Apply transform
    root.position.copy(posRef.current);
    root.rotation.y = facingYawRef.current;

    // Walking / sprinting / idle limb animation
    if (moving && groundedRef.current) {
      animPhaseRef.current += dt * (sprinting ? 14 : 9);
      const swing = Math.sin(animPhaseRef.current) * (sprinting ? 0.85 : 0.55);
      if (leftLegRef.current) leftLegRef.current.rotation.x = swing;
      if (rightLegRef.current) rightLegRef.current.rotation.x = -swing;
      if (leftArmRef.current) leftArmRef.current.rotation.x = -swing * 0.85;
      if (rightArmRef.current) rightArmRef.current.rotation.x = swing * 0.85;
      if (bodyRef.current) bodyRef.current.position.y = Math.abs(Math.cos(animPhaseRef.current)) * 0.06;
    } else if (!groundedRef.current) {
      // Mid-air tuck pose
      if (leftLegRef.current) leftLegRef.current.rotation.x = THREE.MathUtils.lerp(leftLegRef.current.rotation.x, 0.3, dt * 8);
      if (rightLegRef.current) rightLegRef.current.rotation.x = THREE.MathUtils.lerp(rightLegRef.current.rotation.x, -0.25, dt * 8);
      if (leftArmRef.current) leftArmRef.current.rotation.x = THREE.MathUtils.lerp(leftArmRef.current.rotation.x, -0.4, dt * 8);
      if (rightArmRef.current) rightArmRef.current.rotation.x = THREE.MathUtils.lerp(rightArmRef.current.rotation.x, 0.4, dt * 8);
    } else {
      const breathe = Math.sin(state.clock.elapsedTime * 2.2) * 0.025;
      if (leftLegRef.current) leftLegRef.current.rotation.x = THREE.MathUtils.lerp(leftLegRef.current.rotation.x, 0, dt * 10);
      if (rightLegRef.current) rightLegRef.current.rotation.x = THREE.MathUtils.lerp(rightLegRef.current.rotation.x, 0, dt * 10);
      if (leftArmRef.current) leftArmRef.current.rotation.x = THREE.MathUtils.lerp(leftArmRef.current.rotation.x, breathe, dt * 10);
      if (rightArmRef.current) rightArmRef.current.rotation.x = THREE.MathUtils.lerp(rightArmRef.current.rotation.x, -breathe, dt * 10);
      if (bodyRef.current) bodyRef.current.position.y = breathe * 0.8;
    }

    // Smooth third-person follow camera (disabled in free / top-down modes)
    if (isThirdPerson) {
      const dist = camDistRef.current;
      const pitch = camPitchRef.current;
      const yaw = camYawRef.current;
      const targetPos = new THREE.Vector3(posRef.current.x, posRef.current.y + 1.55, posRef.current.z);
      const desiredCamPos = new THREE.Vector3(
        targetPos.x + Math.sin(yaw) * Math.cos(pitch) * dist,
        Math.max(1.25, targetPos.y + Math.sin(pitch) * dist),
        targetPos.z + Math.cos(yaw) * Math.cos(pitch) * dist,
      );
      camera.position.lerp(desiredCamPos, Math.min(1, dt * 10));
      camera.lookAt(targetPos);
    }
  });

  return (
    <group ref={rootRef} position={[0, 0, 5.2]}>
      {/* Soft grounded shadow disc */}
      <mesh position={[0, 0.02, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.45, 16]} />
        <meshBasicMaterial color="#000000" transparent opacity={0.25} depthWrite={false} />
      </mesh>

      <group ref={bodyRef}>
        {/* Left Leg (pivoted at hip) */}
        <group ref={leftLegRef} position={[-0.14, 0.72, 0]}>
          <mesh position={[0, -0.36, 0]} castShadow>
            <boxGeometry args={[0.26, 0.72, 0.26]} />
            <meshStandardMaterial color="#1e3a8a" roughness={0.9} />
          </mesh>
        </group>

        {/* Right Leg */}
        <group ref={rightLegRef} position={[0.14, 0.72, 0]}>
          <mesh position={[0, -0.36, 0]} castShadow>
            <boxGeometry args={[0.26, 0.72, 0.26]} />
            <meshStandardMaterial color="#1e3a8a" roughness={0.9} />
          </mesh>
        </group>

        {/* Torso (teal agricultural research jacket) */}
        <mesh position={[0, 1.08, 0]} castShadow>
          <boxGeometry args={[0.56, 0.72, 0.3]} />
          <meshStandardMaterial color="#0284c7" roughness={0.85} />
        </mesh>

        {/* Left Arm (pivoted at shoulder) */}
        <group ref={leftArmRef} position={[-0.41, 1.38, 0]}>
          <mesh position={[0, -0.29, 0]} castShadow>
            <boxGeometry args={[0.24, 0.62, 0.24]} />
            <meshStandardMaterial color="#0369a1" roughness={0.85} />
          </mesh>
          <mesh position={[0, -0.58, 0]} castShadow>
            <boxGeometry args={[0.24, 0.14, 0.24]} />
            <meshStandardMaterial color="#e6b89c" roughness={0.9} />
          </mesh>
        </group>

        {/* Right Arm */}
        <group ref={rightArmRef} position={[0.41, 1.38, 0]}>
          <mesh position={[0, -0.29, 0]} castShadow>
            <boxGeometry args={[0.24, 0.62, 0.24]} />
            <meshStandardMaterial color="#0369a1" roughness={0.85} />
          </mesh>
          <mesh position={[0, -0.58, 0]} castShadow>
            <boxGeometry args={[0.24, 0.14, 0.24]} />
            <meshStandardMaterial color="#e6b89c" roughness={0.9} />
          </mesh>
        </group>

        {/* Blocky Head */}
        <mesh position={[0, 1.72, 0]} castShadow>
          <boxGeometry args={[0.52, 0.52, 0.52]} />
          <meshStandardMaterial color="#e6b89c" roughness={0.88} />
        </mesh>

        {/* Eyes (facing +Z local forward) */}
        <mesh position={[-0.11, 1.74, 0.27]}>
          <boxGeometry args={[0.08, 0.08, 0.03]} />
          <meshStandardMaterial color="#1e293b" />
        </mesh>
        <mesh position={[0.11, 1.74, 0.27]}>
          <boxGeometry args={[0.08, 0.08, 0.03]} />
          <meshStandardMaterial color="#1e293b" />
        </mesh>

        {/* Straw Farmer Hat */}
        <mesh position={[0, 2.01, 0]} castShadow>
          <boxGeometry args={[0.82, 0.09, 0.82]} />
          <meshStandardMaterial color="#eab308" roughness={0.9} />
        </mesh>
        <mesh position={[0, 2.13, 0]} castShadow>
          <boxGeometry args={[0.56, 0.18, 0.56]} />
          <meshStandardMaterial color="#ca8a04" roughness={0.9} />
        </mesh>
      </group>
    </group>
  );
}
