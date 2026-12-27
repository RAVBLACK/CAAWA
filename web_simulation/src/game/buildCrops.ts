import { Color3, Mesh, MeshBuilder, Scene, StandardMaterial, TransformNode } from '@babylonjs/core';
import type { CropType, PlotState } from '../types/simulation';

export interface PlotCropVisual {
  plotId: string;
  root: TransformNode;
  cropGroup: TransformNode;
  stemMat: StandardMaterial;
  accentMat: StandardMaterial;
  soilMesh: Mesh;
  bundMesh: Mesh;
  canalWaterMesh: Mesh;
  accentMeshes: Mesh[];
  lastStage: number;
  lastCrop: CropType;
}

function cropHealthyColor(crop: CropType): Color3 {
  switch (crop) {
    case 'wheat':
      return Color3.FromHexString('#5ea335');
    case 'maize':
      return Color3.FromHexString('#2c823e');
    case 'rice':
      return Color3.FromHexString('#52c459');
    case 'cotton':
      return Color3.FromHexString('#367549');
    case 'soybean':
      return Color3.FromHexString('#48913f');
  }
}

export function buildPlotCrops(
  scene: Scene,
  plot: PlotState,
  soilMesh: Mesh,
  bundMesh: Mesh,
  canalWaterMesh: Mesh,
  root: TransformNode
): PlotCropVisual {
  const cropGroup = new TransformNode(`crops_${plot.plotId}`, scene);
  cropGroup.parent = root;

  const stemMat = new StandardMaterial(`stem_${plot.plotId}`, scene);
  stemMat.diffuseColor = cropHealthyColor(plot.crop);
  stemMat.specularColor = new Color3(0.04, 0.04, 0.04);

  const accentMat = new StandardMaterial(`accent_${plot.plotId}`, scene);
  accentMat.specularColor = new Color3(0.08, 0.08, 0.08);
  if (plot.crop === 'wheat') accentMat.diffuseColor = Color3.FromHexString('#eab934');
  else if (plot.crop === 'maize') accentMat.diffuseColor = Color3.FromHexString('#f4c630');
  else if (plot.crop === 'rice') accentMat.diffuseColor = Color3.FromHexString('#c3e657');
  else if (plot.crop === 'cotton') accentMat.diffuseColor = Color3.FromHexString('#f8fafc');
  else accentMat.diffuseColor = Color3.FromHexString('#88b836');

  const accentMeshes: Mesh[] = [];
  const stepX = plot.crop === 'rice' ? 0.70 : 0.92;
  const stepZ = plot.crop === 'rice' ? 0.78 : 0.98;

  let idx = 0;
  for (let dx = -1.72; dx <= 1.73; dx += stepX) {
    for (let dz = -1.72; dz <= 1.73; dz += stepZ) {
      idx += 1;
      const pNode = new TransformNode(`${plot.plotId}_p_${idx}`, scene);
      pNode.parent = cropGroup;
      pNode.position.set(dx, 0.16, dz);

      if (plot.crop === 'maize') {
        const stalk = MeshBuilder.CreateBox(`${plot.plotId}_ms_${idx}`, { width: 0.22, height: 1.55, depth: 0.22 }, scene);
        stalk.position.y = 0.775;
        stalk.material = stemMat;
        stalk.parent = pNode;
        stalk.isPickable = false;

        const leafL = MeshBuilder.CreateBox(`${plot.plotId}_ml_${idx}`, { width: 0.52, height: 0.10, depth: 0.14 }, scene);
        leafL.position.set(0.14, 0.95, 0);
        leafL.rotation.z = -0.35;
        leafL.material = stemMat;
        leafL.parent = pNode;
        leafL.isPickable = false;

        const ear = MeshBuilder.CreateBox(`${plot.plotId}_me_${idx}`, { width: 0.16, height: 0.34, depth: 0.16 }, scene);
        ear.position.set(-0.14, 0.78, 0.10);
        ear.material = accentMat;
        ear.parent = pNode;
        ear.isPickable = false;
        accentMeshes.push(ear);
      } else if (plot.crop === 'wheat') {
        const s1 = MeshBuilder.CreateBox(`${plot.plotId}_ws1_${idx}`, { width: 0.10, height: 0.98, depth: 0.10 }, scene);
        s1.position.set(-0.08, 0.49, 0.04);
        s1.material = stemMat;
        s1.parent = pNode;
        s1.isPickable = false;

        const s2 = MeshBuilder.CreateBox(`${plot.plotId}_ws2_${idx}`, { width: 0.10, height: 0.92, depth: 0.10 }, scene);
        s2.position.set(0.08, 0.46, -0.04);
        s2.material = stemMat;
        s2.parent = pNode;
        s2.isPickable = false;

        const head = MeshBuilder.CreateBox(`${plot.plotId}_wh_${idx}`, { width: 0.24, height: 0.24, depth: 0.24 }, scene);
        head.position.set(0, 1.04, 0);
        head.material = accentMat;
        head.parent = pNode;
        head.isPickable = false;
        accentMeshes.push(head);
      } else if (plot.crop === 'rice') {
        const tuft = MeshBuilder.CreateBox(`${plot.plotId}_rs_${idx}`, { width: 0.24, height: 0.68, depth: 0.24 }, scene);
        tuft.position.y = 0.34;
        tuft.material = stemMat;
        tuft.parent = pNode;
        tuft.isPickable = false;

        const grain = MeshBuilder.CreateBox(`${plot.plotId}_rg_${idx}`, { width: 0.20, height: 0.10, depth: 0.14 }, scene);
        grain.position.set(0.06, 0.72, 0);
        grain.material = accentMat;
        grain.parent = pNode;
        grain.isPickable = false;
        accentMeshes.push(grain);
      } else if (plot.crop === 'cotton') {
        const bush = MeshBuilder.CreateBox(`${plot.plotId}_cb_${idx}`, { width: 0.42, height: 0.76, depth: 0.42 }, scene);
        bush.position.y = 0.38;
        bush.material = stemMat;
        bush.parent = pNode;
        bush.isPickable = false;

        const boll1 = MeshBuilder.CreateBox(`${plot.plotId}_cbo1_${idx}`, { width: 0.17, height: 0.17, depth: 0.17 }, scene);
        boll1.position.set(0.14, 0.68, 0.12);
        boll1.material = accentMat;
        boll1.parent = pNode;
        boll1.isPickable = false;
        accentMeshes.push(boll1);

        const boll2 = MeshBuilder.CreateBox(`${plot.plotId}_cbo2_${idx}`, { width: 0.15, height: 0.15, depth: 0.15 }, scene);
        boll2.position.set(-0.14, 0.56, -0.10);
        boll2.material = accentMat;
        boll2.parent = pNode;
        boll2.isPickable = false;
        accentMeshes.push(boll2);
      } else {
        // Soybean
        const shrub = MeshBuilder.CreateBox(`${plot.plotId}_sb_${idx}`, { width: 0.44, height: 0.66, depth: 0.44 }, scene);
        shrub.position.y = 0.33;
        shrub.material = stemMat;
        shrub.parent = pNode;
        shrub.isPickable = false;

        const pod = MeshBuilder.CreateBox(`${plot.plotId}_sp_${idx}`, { width: 0.12, height: 0.22, depth: 0.12 }, scene);
        pod.position.set(0.18, 0.32, 0.14);
        pod.material = accentMat;
        pod.parent = pNode;
        pod.isPickable = false;
        accentMeshes.push(pod);
      }
    }
  }

  return {
    plotId: plot.plotId,
    root,
    cropGroup,
    stemMat,
    accentMat,
    soilMesh,
    bundMesh,
    canalWaterMesh,
    accentMeshes,
    lastStage: -1,
    lastCrop: plot.crop,
  };
}

export function updatePlotCropVisual(vis: PlotCropVisual, plot: PlotState, mats: {
  soilDry: StandardMaterial;
  soilMoist: StandardMaterial;
  soilWet: StandardMaterial;
  soilPaddy: StandardMaterial;
  canalDry: StandardMaterial;
  canalWet: StandardMaterial;
}, isSelected: boolean): void {
  const stageLevel =
    plot.growthStage === 'initial' ? 0 : plot.growthStage === 'development' ? 1 : 2;
  const targetScaleY =
    (stageLevel === 0 ? 0.38 : stageLevel === 1 ? 0.72 : 1.0) * (plot.cropStress > 0.55 ? 0.80 : 1.0);
  vis.cropGroup.scaling.y += (targetScaleY - vis.cropGroup.scaling.y) * 0.22;

  // Color blending driven directly by backend cropStress
  const healthy = cropHealthyColor(plot.crop);
  const stressed = Color3.FromHexString('#bfa23d');
  const t = Math.max(0, Math.min(1, plot.cropStress * 1.35));
  vis.stemMat.diffuseColor = Color3.Lerp(healthy, stressed, t);

  if (plot.crop === 'wheat' && stageLevel === 2) {
    vis.stemMat.diffuseColor = Color3.Lerp(Color3.FromHexString('#c9a230'), Color3.FromHexString('#b39542'), t * 0.5);
  }
  if (plot.crop === 'soybean') {
    vis.accentMat.diffuseColor = stageLevel === 2 ? Color3.FromHexString('#a16207') : Color3.FromHexString('#84cc16');
  }

  const showAccents = plot.crop === 'cotton' || plot.crop === 'wheat' || plot.crop === 'rice' ? stageLevel >= 2 : stageLevel >= 1;
  for (const m of vis.accentMeshes) {
    m.setEnabled(showAccents);
  }

  // Soil appearance driven directly by backend soilMoisture
  if (plot.crop === 'rice' && plot.soilMoisture >= 58) {
    vis.soilMesh.material = mats.soilPaddy;
  } else if (plot.soilMoisture >= 68) {
    vis.soilMesh.material = mats.soilWet;
  } else if (plot.soilMoisture >= 46) {
    vis.soilMesh.material = mats.soilMoist;
  } else {
    vis.soilMesh.material = mats.soilDry;
  }

  // Irrigation channel water strictly reflects actual backend irrigation
  vis.canalWaterMesh.material = plot.isIrrigating ? mats.canalWet : mats.canalDry;

  // Subtle selection highlight on low earthen bund
  const bm = vis.bundMesh.material as StandardMaterial | null;
  if (bm && isSelected) {
    bm.emissiveColor = new Color3(0.08, 0.35, 0.52);
  } else if (bm) {
    bm.emissiveColor = Color3.Black();
  }
}
