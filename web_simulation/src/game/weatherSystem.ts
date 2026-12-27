import {
  Color3,
  Color4,
  DirectionalLight,
  DynamicTexture,
  HemisphericLight,
  MeshBuilder,
  ParticleSystem,
  Scene,
  StandardMaterial,
  TransformNode,
  Vector3,
} from '@babylonjs/core';
import type { WeatherCondition } from '../types/simulation';

export interface WeatherSystemHandle {
  update: (condition: WeatherCondition, dt: number) => void;
  dispose: () => void;
}

export function createWeatherSystem(
  scene: Scene,
  sun: DirectionalLight,
  hemi: HemisphericLight
): WeatherSystemHandle {
  const cloudsGroup = new TransformNode('cloudsGroup', scene);
  const cloudMat = new StandardMaterial('cloudMat', scene);
  cloudMat.diffuseColor = new Color3(1, 1, 1);
  cloudMat.specularColor = Color3.Black();
  cloudMat.alpha = 0.8;

  const cloudSpecs: [number, number, number, number][] = [
    [-26, 22, -16, 1.5],
    [-4, 24, -22, 1.2],
    [18, 21, -12, 1.6],
    [-20, 23, 14, 1.1],
    [10, 25, 18, 1.4],
    [26, 22, 2, 1.0],
  ];
  cloudSpecs.forEach(([x, y, z, s], idx) => {
    const c = MeshBuilder.CreateBox(`cloud_${idx}`, { width: 7.5 * s, height: 1.2, depth: 4.5 * s }, scene);
    c.position.set(x, y, z);
    c.material = cloudMat;
    c.parent = cloudsGroup;
    c.isPickable = false;
  });

  // Simple raindrop texture for Babylon ParticleSystem
  const rainTex = new DynamicTexture('rainTex', { width: 8, height: 32 }, scene, false);
  const ctx = rainTex.getContext() as CanvasRenderingContext2D;
  ctx.fillStyle = 'rgba(180, 220, 255, 0.9)';
  ctx.fillRect(2, 0, 4, 32);
  rainTex.update(false);

  const rainPS = new ParticleSystem('rainPS', 900, scene);
  rainPS.particleTexture = rainTex;
  rainPS.emitter = new Vector3(0, 20, 0);
  rainPS.minEmitBox = new Vector3(-28, 0, -28);
  rainPS.maxEmitBox = new Vector3(28, 0, 28);
  rainPS.direction1 = new Vector3(-0.3, -18, -0.2);
  rainPS.direction2 = new Vector3(0.3, -22, 0.2);
  rainPS.minLifeTime = 0.9;
  rainPS.maxLifeTime = 1.3;
  rainPS.minSize = 0.14;
  rainPS.maxSize = 0.26;
  rainPS.emitRate = 750;
  rainPS.color1 = new Color4(0.65, 0.84, 1.0, 0.72);
  rainPS.color2 = new Color4(0.55, 0.76, 0.98, 0.55);
  rainPS.stop();

  const curSky = new Color3(0.55, 0.78, 0.99);
  const curFog = new Color3(0.73, 0.88, 0.99);

  return {
    update(condition: WeatherCondition, dt: number) {
      const isRain = condition === 'rain';
      const isCloudy = condition === 'cloudy' || isRain;
      const isDrought = condition === 'drought';

      const targetSky = isRain
        ? Color3.FromHexString('#687d92')
        : isCloudy
          ? Color3.FromHexString('#9db3c7')
          : isDrought
            ? Color3.FromHexString('#dfd2aa')
            : Color3.FromHexString('#87c4ff');
      const targetFog = isRain
        ? Color3.FromHexString('#7d92a6')
        : isCloudy
          ? Color3.FromHexString('#aec2d4')
          : isDrought
            ? Color3.FromHexString('#e6d6b0')
            : Color3.FromHexString('#bce4fc');

      const lerpK = Math.min(1, dt * 1.8);
      Color3.LerpToRef(curSky, targetSky, lerpK, curSky);
      Color3.LerpToRef(curFog, targetFog, lerpK, curFog);
      scene.clearColor = new Color4(curSky.r, curSky.g, curSky.b, 1);
      scene.fogColor = curFog;
      scene.fogDensity = isDrought ? 0.0095 : isRain ? 0.011 : 0.0055;

      const targetSun = isRain ? 0.55 : isCloudy ? 0.95 : isDrought ? 2.1 : 1.7;
      sun.intensity += (targetSun - sun.intensity) * lerpK;
      const targetHemi = isRain ? 0.65 : isCloudy ? 0.82 : 0.95;
      hemi.intensity += (targetHemi - hemi.intensity) * lerpK;

      cloudMat.diffuseColor = isRain
        ? Color3.FromHexString('#8e9fae')
        : isCloudy
          ? Color3.FromHexString('#dce4ec')
          : Color3.FromHexString('#ffffff');
      cloudMat.alpha = isCloudy ? 0.92 : isDrought ? 0.35 : 0.78;

      cloudsGroup.position.x += dt * (isRain ? 2.1 : 0.85);
      if (cloudsGroup.position.x > 26) cloudsGroup.position.x = -26;

      if (isRain && !rainPS.isStarted()) {
        rainPS.start();
      } else if (!isRain && rainPS.isStarted()) {
        rainPS.stop();
      }
    },
    dispose() {
      rainPS.dispose();
      rainTex.dispose();
      cloudsGroup.getChildMeshes().forEach((m) => m.dispose());
      cloudMat.dispose();
    },
  };
}
