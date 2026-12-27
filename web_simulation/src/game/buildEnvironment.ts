import {
  Mesh,
  MeshBuilder,
  Scene,
  ShadowGenerator,
  TransformNode,
  Vector3,
} from '@babylonjs/core';
import type { FarmMaterials } from './createTextures';

export interface EnvironmentHandle {
  reservoirWater: Mesh;
  updateReservoir: (liters: number, capacity: number, timeSec: number) => void;
  collides: (x: number, z: number) => boolean;
  dispose: () => void;
}

export function buildFarmEnvironment(
  scene: Scene,
  mats: FarmMaterials,
  shadowGen: ShadowGenerator
): EnvironmentHandle {
  const envRoot = new TransformNode('envRoot', scene);

  // Main grassy terrain
  const ground = MeshBuilder.CreateGround('ground', { width: 120, height: 120, subdivisions: 2 }, scene);
  ground.material = mats.grass;
  ground.receiveShadows = true;
  ground.parent = envRoot;

  // Dirt avenues connecting fields to central reservoir
  const nsPath = MeshBuilder.CreateBox('nsPath', { width: 3.4, height: 0.04, depth: 38 }, scene);
  nsPath.position.y = 0.01;
  nsPath.material = mats.dirtPath;
  nsPath.receiveShadows = true;
  nsPath.parent = envRoot;

  const ewPath = MeshBuilder.CreateBox('ewPath', { width: 32, height: 0.04, depth: 4.8 }, scene);
  ewPath.position.y = 0.01;
  ewPath.material = mats.dirtPath;
  ewPath.receiveShadows = true;
  ewPath.parent = envRoot;

  // Subtle rolling outer hills for natural horizon
  const hillSpecs: [number, number, number, number, number][] = [
    [-38, 1.5, -34, 24, 18],
    [36, 1.8, -32, 26, 20],
    [-40, 1.2, 28, 22, 22],
    [38, 2.0, 34, 28, 20],
    [0, 1.4, -44, 34, 14],
  ];
  hillSpecs.forEach(([x, h, z, w, d], i) => {
    const hill = MeshBuilder.CreateBox(`hill_${i}`, { width: w, height: h, depth: d }, scene);
    hill.position.set(x, h * 0.5, z);
    hill.material = mats.grass;
    hill.receiveShadows = true;
    hill.parent = envRoot;
  });

  // Central stone-bordered water reservoir
  const resSize = 6.2;
  const wallT = 0.65;
  const wallH = 1.05;
  const wallOffsets: [number, number, number, number][] = [
    [0, -(resSize / 2 + wallT / 2), resSize + wallT * 2, wallT],
    [0, resSize / 2 + wallT / 2, resSize + wallT * 2, wallT],
    [-(resSize / 2 + wallT / 2), 0, wallT, resSize],
    [resSize / 2 + wallT / 2, 0, wallT, resSize],
  ];
  wallOffsets.forEach(([x, z, w, d], i) => {
    const wall = MeshBuilder.CreateBox(`resWall_${i}`, { width: w, height: wallH, depth: d }, scene);
    wall.position.set(x, wallH * 0.5, z);
    wall.material = mats.stone;
    wall.receiveShadows = true;
    shadowGen.addShadowCaster(wall);
    wall.parent = envRoot;
  });

  const reservoirWater = MeshBuilder.CreateBox(
    'reservoirWater',
    { width: resSize, height: 0.9, depth: resSize },
    scene
  );
  reservoirWater.position.set(0, 0.48, 0);
  reservoirWater.material = mats.water;
  reservoirWater.parent = envRoot;
  reservoirWater.isPickable = false;

  // Small rustic farm storage shed (north-west edge)
  const shedX = -19.5;
  const shedZ = -20.5;
  const shedBody = MeshBuilder.CreateBox('shedBody', { width: 5.5, height: 3.0, depth: 4.2 }, scene);
  shedBody.position.set(shedX, 1.5, shedZ);
  shedBody.material = mats.wood;
  shedBody.receiveShadows = true;
  shadowGen.addShadowCaster(shedBody);
  shedBody.parent = envRoot;

  const shedRoof = MeshBuilder.CreateBox('shedRoof', { width: 6.3, height: 0.85, depth: 5.0 }, scene);
  shedRoof.position.set(shedX, 3.35, shedZ);
  shedRoof.material = mats.roof;
  shadowGen.addShadowCaster(shedRoof);
  shedRoof.parent = envRoot;

  // Wooden outer farm fence posts & rails
  const fenceR = 23.0;
  for (let p = -fenceR; p <= fenceR; p += 4.6) {
    const sides: [number, number][] = [
      [p, -fenceR],
      [p, fenceR],
      [-fenceR, p],
      [fenceR, p],
    ];
    sides.forEach(([fx, fz], k) => {
      const post = MeshBuilder.CreateBox(`post_${p}_${k}`, { width: 0.25, height: 1.15, depth: 0.25 }, scene);
      post.position.set(fx, 0.57, fz);
      post.material = mats.wood;
      post.parent = envRoot;
      post.isPickable = false;
    });
  }
  const rails: [number, number, number, number][] = [
    [0, -fenceR, fenceR * 2, 0.14],
    [0, fenceR, fenceR * 2, 0.14],
    [-fenceR, 0, 0.14, fenceR * 2],
    [fenceR, 0, 0.14, fenceR * 2],
  ];
  rails.forEach(([rx, rz, rw, rd], i) => {
    const rail = MeshBuilder.CreateBox(`rail_${i}`, { width: rw, height: 0.14, depth: rd }, scene);
    rail.position.set(rx, 0.85, rz);
    rail.material = mats.wood;
    rail.parent = envRoot;
    rail.isPickable = false;
  });

  // Layered stylized voxel trees around the farm perimeter
  const treeSpots: [number, number, number][] = [
    [-27, -14, 1.1],
    [-28, 6, 0.95],
    [-26, 20, 1.15],
    [26, -18, 1.1],
    [27, -2, 1.2],
    [26, 16, 1.0],
    [-8, -26, 1.05],
    [12, -26, 1.15],
    [-10, 26, 0.95],
    [14, 26, 1.1],
  ];
  treeSpots.forEach(([tx, tz, s], idx) => {
    const trunk = MeshBuilder.CreateBox(`trunk_${idx}`, { width: 0.75 * s, height: 2.8 * s, depth: 0.75 * s }, scene);
    trunk.position.set(tx, 1.4 * s, tz);
    trunk.material = mats.trunk;
    shadowGen.addShadowCaster(trunk);
    trunk.parent = envRoot;

    const c1 = MeshBuilder.CreateBox(`canopy1_${idx}`, { width: 3.1 * s, height: 1.8 * s, depth: 3.1 * s }, scene);
    c1.position.set(tx, 3.2 * s, tz);
    c1.material = mats.leaf;
    shadowGen.addShadowCaster(c1);
    c1.parent = envRoot;

    const c2 = MeshBuilder.CreateBox(`canopy2_${idx}`, { width: 2.1 * s, height: 1.3 * s, depth: 2.1 * s }, scene);
    c2.position.set(tx, 4.4 * s, tz);
    c2.material = mats.leaf;
    c2.parent = envRoot;
  });

  return {
    reservoirWater,
    updateReservoir(liters: number, capacity: number, timeSec: number) {
      const frac = Math.max(0.12, Math.min(1.0, liters / Math.max(1, capacity)));
      const h = 0.88 * frac;
      reservoirWater.scaling.y = frac;
      reservoirWater.position.y = 0.08 + h * 0.5 + Math.sin(timeSec * 2.2) * 0.015;
    },
    collides(x: number, z: number) {
      // Fence boundary
      if (Math.abs(x) > fenceR - 0.8 || Math.abs(z) > fenceR - 0.8) return true;
      // Central reservoir box
      if (Math.abs(x) < 4.05 && Math.abs(z) < 4.05) return true;
      // Storage shed box
      if (x > shedX - 3.2 && x < shedX + 3.2 && z > shedZ - 2.6 && z < shedZ + 2.6) return true;
      return false;
    },
    dispose() {
      envRoot.getChildMeshes().forEach((m) => m.dispose());
      envRoot.dispose();
    },
  };
}

export function createStartPosition(): Vector3 {
  return new Vector3(0, 0, 6.2);
}
