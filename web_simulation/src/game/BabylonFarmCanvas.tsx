import { useEffect, useRef } from 'react';
import {
  Color3,
  DirectionalLight,
  Engine,
  HemisphericLight,
  MeshBuilder,
  Scene,
  ShadowGenerator,
  TransformNode,
  Vector3,
} from '@babylonjs/core';
import { useFarmStore } from '../store/useFarmStore';
import { buildPlotCrops, updatePlotCropVisual, type PlotCropVisual } from './buildCrops';
import { buildFarmEnvironment } from './buildEnvironment';
import { createFarmMaterials } from './createTextures';
import { createPlayerController, type PlayerControllerHandle } from './playerController';
import { createWeatherSystem } from './weatherSystem';

export function BabylonFarmCanvas() {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const playerRef = useRef<PlayerControllerHandle | null>(null);
  const cameraMode = useFarmStore((s) => s.cameraMode);
  const setPointerLocked = useFarmStore((s) => s.setPointerLocked);
  const selectPlot = useFarmStore((s) => s.selectPlot);

  // Seamless FPP <-> TPP toggle preserving player position & simulation state
  useEffect(() => {
    if (!playerRef.current) return;
    playerRef.current.setMode(cameraMode === 'third_person' ? 'tpp' : 'fpp');
  }, [cameraMode]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const engine = new Engine(canvas, true, { preserveDrawingBuffer: false, stencil: false });
    const scene = new Scene(engine);
    scene.fogMode = Scene.FOGMODE_EXP2;
    scene.fogDensity = 0.0055;

    const hemi = new HemisphericLight('hemi', new Vector3(0, 1, 0), scene);
    hemi.groundColor = new Color3(0.32, 0.38, 0.25);
    hemi.intensity = 0.95;

    const sun = new DirectionalLight('sun', new Vector3(-0.55, -0.82, -0.45), scene);
    sun.position = new Vector3(26, 38, 22);
    sun.intensity = 1.7;

    const shadowGen = new ShadowGenerator(1024, sun);
    shadowGen.useBlurExponentialShadowMap = true;
    shadowGen.blurKernel = 12;

    const mats = createFarmMaterials(scene);
    const env = buildFarmEnvironment(scene, mats, shadowGen);
    const weather = createWeatherSystem(scene, sun, hemi);
    const player = createPlayerController(scene, canvas, env.collides, shadowGen, setPointerLocked);
    playerRef.current = player;

    const plotVisuals = new Map<string, PlotCropVisual>();
    const plotRootContainer = new TransformNode('plotsRoot', scene);

    // Click picking on soil beds (never blocks UI buttons)
    scene.onPointerDown = (_evt, pickInfo) => {
      if (player.getMode() === 'fpp' && !player.isLocked()) return;
      if (pickInfo?.hit && pickInfo.pickedMesh?.metadata?.plotId) {
        selectPlot(String(pickInfo.pickedMesh.metadata.plotId));
      } else if (pickInfo?.hit && pickInfo.pickedMesh?.name === 'ground') {
        selectPlot(null);
      }
    };

    const ensurePlots = () => {
      const plots = useFarmStore.getState().plots;
      if (plots.length === 0) return;
      if (plotVisuals.size === plots.length) return;

      // Clean rebuild only when plot count changes (e.g., first backend load)
      plotVisuals.forEach((v) => v.root.dispose());
      plotVisuals.clear();

      for (const plot of plots) {
        const root = new TransformNode(`plot_${plot.plotId}`, scene);
        root.position.set(plot.worldX, 0, plot.worldZ);
        root.parent = plotRootContainer;

        const bund = MeshBuilder.CreateBox(`bund_${plot.plotId}`, { width: 4.95, height: 0.14, depth: 4.95 }, scene);
        bund.position.y = 0.07;
        const bundMat = mats.bund.clone(`bundMat_${plot.plotId}`);
        bund.material = bundMat;
        bund.receiveShadows = true;
        bund.parent = root;
        bund.metadata = { plotId: plot.plotId };

        const soil = MeshBuilder.CreateBox(`soil_${plot.plotId}`, { width: 4.55, height: 0.10, depth: 4.55 }, scene);
        soil.position.y = 0.12;
        soil.material = mats.soilMoist;
        soil.receiveShadows = true;
        soil.parent = root;
        soil.metadata = { plotId: plot.plotId };

        // Narrow irrigation feeder channel toward the central reservoir side
        const dirZ = plot.worldZ > 0 ? -1 : 1;
        const canal = MeshBuilder.CreateBox(`canal_${plot.plotId}`, { width: 0.36, height: 0.07, depth: 1.5 }, scene);
        canal.position.set(0, 0.09, dirZ * 2.55);
        canal.material = mats.canalDry;
        canal.parent = root;
        canal.isPickable = false;

        const vis = buildPlotCrops(scene, plot, soil, bund, canal, root);
        plotVisuals.set(plot.plotId, vis);
      }
    };

    let elapsed = 0;
    engine.runRenderLoop(() => {
      const dt = engine.getDeltaTime() * 0.001;
      elapsed += dt;
      const state = useFarmStore.getState();

      ensurePlots();
      player.update(dt);
      weather.update(state.metrics.weatherCondition ?? 'sunny', dt);
      env.updateReservoir(state.metrics.reservoirLiters, state.metrics.reservoirCapacityLiters, elapsed);

      for (const plot of state.plots) {
        const vis = plotVisuals.get(plot.plotId);
        if (vis) {
          updatePlotCropVisual(vis, plot, mats, state.selectedPlotId === plot.plotId);
        }
      }

      scene.render();
    });

    const onResize = () => engine.resize();
    window.addEventListener('resize', onResize);

    return () => {
      window.removeEventListener('resize', onResize);
      player.dispose();
      weather.dispose();
      env.dispose();
      plotVisuals.forEach((v) => v.root.dispose());
      plotVisuals.clear();
      scene.dispose();
      engine.dispose();
      playerRef.current = null;
    };
  }, [selectPlot, setPointerLocked]);

  return <canvas ref={canvasRef} className="block h-full w-full outline-none" />;
}
