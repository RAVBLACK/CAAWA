import { DynamicTexture, Scene, StandardMaterial, Color3 } from '@babylonjs/core';

function makeVoxelTexture(
  name: string,
  scene: Scene,
  baseHex: string,
  palette: string[],
  tileRepeat: number,
  seed: number,
  rowStripes = false
): DynamicTexture {
  const size = 64;
  const tex = new DynamicTexture(name, { width: size, height: size }, scene, false);
  const ctx = tex.getContext() as CanvasRenderingContext2D;
  ctx.fillStyle = baseHex;
  ctx.fillRect(0, 0, size, size);

  let s = seed >>> 0;
  const rand = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };

  const cell = 4;
  for (let y = 0; y < size; y += cell) {
    for (let x = 0; x < size; x += cell) {
      if (rowStripes && (y / cell) % 4 === 0) {
        ctx.fillStyle = 'rgba(0,0,0,0.22)';
      } else {
        ctx.fillStyle = palette[Math.floor(rand() * palette.length)];
      }
      ctx.fillRect(x, y, cell, cell);
    }
  }
  tex.uScale = tileRepeat;
  tex.vScale = tileRepeat;
  tex.wrapU = 1;
  tex.wrapV = 1;
  tex.update(false);
  return tex;
}

export interface FarmMaterials {
  grass: StandardMaterial;
  dirtPath: StandardMaterial;
  stone: StandardMaterial;
  wood: StandardMaterial;
  roof: StandardMaterial;
  water: StandardMaterial;
  canalDry: StandardMaterial;
  canalWet: StandardMaterial;
  soilDry: StandardMaterial;
  soilMoist: StandardMaterial;
  soilWet: StandardMaterial;
  soilPaddy: StandardMaterial;
  leaf: StandardMaterial;
  trunk: StandardMaterial;
  bund: StandardMaterial;
}

export function createFarmMaterials(scene: Scene): FarmMaterials {
  const grass = new StandardMaterial('matGrass', scene);
  grass.diffuseTexture = makeVoxelTexture(
    'texGrass',
    scene,
    '#5c9442',
    ['#558c3c', '#629d47', '#4f8238', '#6aa34e', '#58903e'],
    18,
    11
  );
  grass.specularColor = new Color3(0.05, 0.05, 0.05);

  const dirtPath = new StandardMaterial('matPath', scene);
  dirtPath.diffuseTexture = makeVoxelTexture(
    'texPath',
    scene,
    '#9b7c56',
    ['#8f714d', '#a6865e', '#866946', '#b09169'],
    6,
    22
  );
  dirtPath.specularColor = new Color3(0.04, 0.04, 0.04);

  const stone = new StandardMaterial('matStone', scene);
  stone.diffuseTexture = makeVoxelTexture(
    'texStone',
    scene,
    '#858d94',
    ['#757d85', '#9199a0', '#6d757c', '#9ea6ad'],
    3,
    33
  );
  stone.specularColor = new Color3(0.08, 0.08, 0.08);

  const wood = new StandardMaterial('matWood', scene);
  wood.diffuseTexture = makeVoxelTexture(
    'texWood',
    scene,
    '#8f5f39',
    ['#7c512f', '#9c683f', '#72492a', '#a77349'],
    2,
    44
  );
  wood.specularColor = new Color3(0.04, 0.04, 0.04);

  const roof = new StandardMaterial('matRoof', scene);
  roof.diffuseTexture = makeVoxelTexture(
    'texRoof',
    scene,
    '#9e4835',
    ['#8d3e2d', '#ae513d', '#823828', '#b85c47'],
    3,
    55
  );
  roof.specularColor = new Color3(0.05, 0.05, 0.05);

  const water = new StandardMaterial('matWater', scene);
  water.diffuseColor = new Color3(0.14, 0.56, 0.85);
  water.emissiveColor = new Color3(0.04, 0.16, 0.28);
  water.specularColor = new Color3(0.6, 0.85, 1.0);
  water.alpha = 0.86;

  const canalDry = new StandardMaterial('matCanalDry', scene);
  canalDry.diffuseColor = new Color3(0.62, 0.50, 0.35);
  canalDry.specularColor = new Color3(0.03, 0.03, 0.03);

  const canalWet = new StandardMaterial('matCanalWet', scene);
  canalWet.diffuseColor = new Color3(0.18, 0.62, 0.90);
  canalWet.emissiveColor = new Color3(0.06, 0.22, 0.38);
  canalWet.specularColor = new Color3(0.65, 0.9, 1.0);
  canalWet.alpha = 0.88;

  const soilDry = new StandardMaterial('matSoilDry', scene);
  soilDry.diffuseTexture = makeVoxelTexture(
    'texSoilDry',
    scene,
    '#ab8257',
    ['#9f764c', '#b78d62', '#956d44'],
    2,
    66,
    true
  );
  soilDry.specularColor = new Color3(0.02, 0.02, 0.02);

  const soilMoist = new StandardMaterial('matSoilMoist', scene);
  soilMoist.diffuseTexture = makeVoxelTexture(
    'texSoilMoist',
    scene,
    '#6d4729',
    ['#613e22', '#784f2f', '#57361d'],
    2,
    77,
    true
  );
  soilMoist.specularColor = new Color3(0.06, 0.06, 0.06);

  const soilWet = new StandardMaterial('matSoilWet', scene);
  soilWet.diffuseTexture = makeVoxelTexture(
    'texSoilWet',
    scene,
    '#3e2615',
    ['#341f10', '#482d1a', '#2c190c'],
    2,
    88,
    true
  );
  soilWet.specularColor = new Color3(0.22, 0.22, 0.22);

  const soilPaddy = new StandardMaterial('matSoilPaddy', scene);
  soilPaddy.diffuseColor = new Color3(0.26, 0.44, 0.42);
  soilPaddy.emissiveColor = new Color3(0.02, 0.08, 0.1);
  soilPaddy.specularColor = new Color3(0.45, 0.55, 0.58);
  soilPaddy.alpha = 0.96;

  const leaf = new StandardMaterial('matLeaf', scene);
  leaf.diffuseTexture = makeVoxelTexture(
    'texLeaf',
    scene,
    '#3d7c34',
    ['#336b2b', '#488d3d', '#2d5e25', '#529b46'],
    2,
    99
  );
  leaf.specularColor = new Color3(0.04, 0.04, 0.04);

  const trunk = new StandardMaterial('matTrunk', scene);
  trunk.diffuseTexture = makeVoxelTexture(
    'texTrunk',
    scene,
    '#65442b',
    ['#573a24', '#714d31', '#4d331f'],
    1,
    101
  );
  trunk.specularColor = new Color3(0.03, 0.03, 0.03);

  const bund = new StandardMaterial('matBund', scene);
  bund.diffuseColor = new Color3(0.48, 0.39, 0.27);
  bund.specularColor = new Color3(0.03, 0.03, 0.03);

  return {
    grass,
    dirtPath,
    stone,
    wood,
    roof,
    water,
    canalDry,
    canalWet,
    soilDry,
    soilMoist,
    soilWet,
    soilPaddy,
    leaf,
    trunk,
    bund,
  };
}
