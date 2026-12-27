import {
  Color3,
  MeshBuilder,
  Scene,
  ShadowGenerator,
  StandardMaterial,
  TransformNode,
  UniversalCamera,
  Vector3,
} from '@babylonjs/core';

export type GameCameraMode = 'fpp' | 'tpp';

export interface PlayerControllerHandle {
  camera: UniversalCamera;
  getMode: () => GameCameraMode;
  setMode: (mode: GameCameraMode) => void;
  update: (dt: number) => void;
  isLocked: () => boolean;
  dispose: () => void;
}

const EYE_HEIGHT = 1.72;
const WALK_SPEED = 7.2;
const SPRINT_MULT = 1.65;
const JUMP_VEL = 7.2;
const GRAVITY = 20.0;

export function createPlayerController(
  scene: Scene,
  canvas: HTMLCanvasElement,
  collides: (x: number, z: number) => boolean,
  shadowGen: ShadowGenerator,
  onLockChange: (locked: boolean) => void
): PlayerControllerHandle {
  const pos = new Vector3(0, 0, 6.5);
  let yaw = 0; // looking toward -Z (reservoir & north fields)
  let pitch = 0.08;
  let velY = 0;
  let grounded = true;
  let mode: GameCameraMode = 'fpp';
  let tppDist = 7.0;
  let isDragging = false;
  let lastMouseX = 0;
  let lastMouseY = 0;
  let walkPhase = 0;

  const camera = new UniversalCamera('gameCam', new Vector3(pos.x, EYE_HEIGHT, pos.z), scene);
  camera.minZ = 0.2;
  camera.maxZ = 180;
  camera.fov = 1.05;
  scene.activeCamera = camera;

  // Animated stylized voxel farmer character (visible in TPP)
  const avatar = new TransformNode('farmerAvatar', scene);
  const skinMat = new StandardMaterial('skinMat', scene);
  skinMat.diffuseColor = Color3.FromHexString('#d7a27e');
  const shirtMat = new StandardMaterial('shirtMat', scene);
  shirtMat.diffuseColor = Color3.FromHexString('#2f6f9f');
  const pantsMat = new StandardMaterial('pantsMat', scene);
  pantsMat.diffuseColor = Color3.FromHexString('#3b4a5a');
  const hatMat = new StandardMaterial('hatMat', scene);
  hatMat.diffuseColor = Color3.FromHexString('#c9a252');

  const head = MeshBuilder.CreateBox('pHead', { width: 0.46, height: 0.46, depth: 0.46 }, scene);
  head.position.y = 1.56;
  head.material = skinMat;
  head.parent = avatar;
  shadowGen.addShadowCaster(head);

  const hat = MeshBuilder.CreateBox('pHat', { width: 0.68, height: 0.1, depth: 0.68 }, scene);
  hat.position.y = 1.82;
  hat.material = hatMat;
  hat.parent = avatar;

  const torso = MeshBuilder.CreateBox('pTorso', { width: 0.52, height: 0.68, depth: 0.28 }, scene);
  torso.position.y = 1.02;
  torso.material = shirtMat;
  torso.parent = avatar;
  shadowGen.addShadowCaster(torso);

  const armL = MeshBuilder.CreateBox('pArmL', { width: 0.18, height: 0.62, depth: 0.18 }, scene);
  armL.position.set(-0.36, 1.0, 0);
  armL.material = shirtMat;
  armL.parent = avatar;

  const armR = MeshBuilder.CreateBox('pArmR', { width: 0.18, height: 0.62, depth: 0.18 }, scene);
  armR.position.set(0.36, 1.0, 0);
  armR.material = shirtMat;
  armR.parent = avatar;

  const legL = MeshBuilder.CreateBox('pLegL', { width: 0.22, height: 0.68, depth: 0.22 }, scene);
  legL.position.set(-0.14, 0.34, 0);
  legL.material = pantsMat;
  legL.parent = avatar;
  shadowGen.addShadowCaster(legL);

  const legR = MeshBuilder.CreateBox('pLegR', { width: 0.22, height: 0.68, depth: 0.22 }, scene);
  legR.position.set(0.14, 0.34, 0);
  legR.material = pantsMat;
  legR.parent = avatar;
  shadowGen.addShadowCaster(legR);

  avatar.setEnabled(false);

  const keys: Record<string, boolean> = {};
  const onKeyDown = (e: KeyboardEvent) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    keys[e.code] = true;
    if (e.code === 'Space' && grounded) {
      velY = JUMP_VEL;
      grounded = false;
    }
  };
  const onKeyUp = (e: KeyboardEvent) => {
    keys[e.code] = false;
  };
  const onMouseDown = (e: MouseEvent) => {
    if (mode === 'fpp') {
      if (document.pointerLockElement !== canvas) {
        canvas.requestPointerLock?.();
      }
    } else if (e.button === 0 || e.button === 2) {
      isDragging = true;
      lastMouseX = e.clientX;
      lastMouseY = e.clientY;
    }
  };
  const onMouseUp = () => {
    isDragging = false;
  };
  const onMouseMove = (e: MouseEvent) => {
    if (mode === 'fpp' && document.pointerLockElement === canvas) {
      yaw += e.movementX * 0.0024;
      pitch = Math.max(-1.1, Math.min(1.1, pitch + e.movementY * 0.0022));
    } else if (mode === 'tpp' && isDragging) {
      const dx = e.clientX - lastMouseX;
      const dy = e.clientY - lastMouseY;
      lastMouseX = e.clientX;
      lastMouseY = e.clientY;
      yaw += dx * 0.006;
      pitch = Math.max(0.12, Math.min(1.05, pitch + dy * 0.005));
    }
  };
  const onWheel = (e: WheelEvent) => {
    if (mode === 'tpp') {
      tppDist = Math.max(3.8, Math.min(15.0, tppDist + e.deltaY * 0.005));
    }
  };
  const onLockChangeEv = () => {
    onLockChange(document.pointerLockElement === canvas);
  };

  window.addEventListener('keydown', onKeyDown);
  window.addEventListener('keyup', onKeyUp);
  window.addEventListener('mouseup', onMouseUp);
  window.addEventListener('mousemove', onMouseMove);
  canvas.addEventListener('mousedown', onMouseDown);
  canvas.addEventListener('wheel', onWheel, { passive: true });
  document.addEventListener('pointerlockchange', onLockChangeEv);

  return {
    camera,
    getMode: () => mode,
    setMode(next: GameCameraMode) {
      if (next === mode) return;
      mode = next;
      avatar.setEnabled(mode === 'tpp');
      if (mode === 'tpp') {
        if (document.pointerLockElement === canvas) {
          document.exitPointerLock?.();
        }
        pitch = Math.max(0.22, Math.min(0.75, pitch));
      } else {
        pitch = Math.max(-0.5, Math.min(0.5, pitch));
      }
    },
    isLocked: () => document.pointerLockElement === canvas,
    update(dt: number) {
      const clampedDt = Math.min(0.05, dt);
      const speed = WALK_SPEED * (keys['ShiftLeft'] || keys['ShiftRight'] ? SPRINT_MULT : 1.0);

      // Camera-relative horizontal forward/right
      const fwdX = Math.sin(yaw);
      const fwdZ = -Math.cos(yaw);
      const rightX = Math.cos(yaw);
      const rightZ = Math.sin(yaw);

      let mx = 0;
      let mz = 0;
      if (keys['KeyW']) { mx += fwdX; mz += fwdZ; }
      if (keys['KeyS']) { mx -= fwdX; mz -= fwdZ; }
      if (keys['KeyD']) { mx += rightX; mz += rightZ; }
      if (keys['KeyA']) { mx -= rightX; mz -= rightZ; }

      const moving = mx * mx + mz * mz > 1e-6;
      if (moving) {
        const len = Math.sqrt(mx * mx + mz * mz);
        mx = (mx / len) * speed * clampedDt;
        mz = (mz / len) * speed * clampedDt;
        const nx = pos.x + mx;
        const nz = pos.z + mz;
        if (!collides(nx, pos.z)) pos.x = nx;
        if (!collides(pos.x, nz)) pos.z = nz;
        walkPhase += clampedDt * (keys['ShiftLeft'] ? 12.0 : 8.5);
      }

      if (!grounded || pos.y > 0) {
        velY -= GRAVITY * clampedDt;
        pos.y += velY * clampedDt;
        if (pos.y <= 0) {
          pos.y = 0;
          velY = 0;
          grounded = true;
        }
      }

      // Update animated farmer body
      avatar.position.copyFrom(pos);
      avatar.rotation.y = yaw;
      const swing = moving ? Math.sin(walkPhase) * 0.55 : 0;
      legL.rotation.x = swing;
      legR.rotation.x = -swing;
      armL.rotation.x = -swing * 0.8;
      armR.rotation.x = swing * 0.8;

      if (mode === 'fpp') {
        camera.position.set(pos.x, pos.y + EYE_HEIGHT, pos.z);
        const target = new Vector3(
          pos.x + Math.sin(yaw) * Math.cos(pitch),
          pos.y + EYE_HEIGHT - Math.sin(pitch),
          pos.z - Math.cos(yaw) * Math.cos(pitch)
        );
        camera.setTarget(target);
      } else {
        const camX = pos.x - Math.sin(yaw) * Math.cos(pitch) * tppDist;
        const camZ = pos.z + Math.cos(yaw) * Math.cos(pitch) * tppDist;
        const camY = Math.max(1.2, pos.y + 1.8 + Math.sin(pitch) * tppDist);
        const desired = new Vector3(camX, camY, camZ);
        Vector3.LerpToRef(camera.position, desired, Math.min(1, clampedDt * 12), camera.position);
        camera.setTarget(new Vector3(pos.x, pos.y + 1.45, pos.z));
      }
    },
    dispose() {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('mouseup', onMouseUp);
      window.removeEventListener('mousemove', onMouseMove);
      canvas.removeEventListener('mousedown', onMouseDown);
      canvas.removeEventListener('wheel', onWheel);
      document.removeEventListener('pointerlockchange', onLockChangeEv);
      avatar.getChildMeshes().forEach((m) => m.dispose());
      avatar.dispose();
    },
  };
}
