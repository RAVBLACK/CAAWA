import { Canvas } from '@react-three/fiber';
import { useFarmStore } from '../../store/useFarmStore';
import { CameraRig } from './CameraRig';
import { FarmPlot } from './FarmPlot';
import { FirstPersonPlayer } from './FirstPersonPlayer';
import { IrrigationCanals } from './IrrigationCanals';
import { PlayerCharacter } from './PlayerCharacter';
import { Reservoir } from './Reservoir';
import { VoxelTerrain } from './VoxelTerrain';

export function FarmScene() {
  const plots = useFarmStore((s) => s.plots);
  const metrics = useFarmStore((s) => s.metrics);
  const selectedPlotId = useFarmStore((s) => s.selectedPlotId);
  const selectPlot = useFarmStore((s) => s.selectPlot);
  const cameraMode = useFarmStore((s) => s.cameraMode);
  const setPointerLocked = useFarmStore((s) => s.setPointerLocked);

  return (
    <Canvas
      shadows
      camera={{ position: [0, 1.75, 6.2], fov: 62, near: 0.25, far: 180 }}
      className="h-full w-full"
      onPointerMissed={() => {
        if (cameraMode !== 'first_person') selectPlot(null);
      }}
    >
      {/* Crisp daytime sky */}
      <color attach="background" args={['#8cc8ff']} />
      <fog attach="fog" args={['#bae6fd', 48, 125]} />

      {/* Natural daylight lighting */}
      <hemisphereLight args={['#e0f2fe', '#4d7c3f', 0.95]} />
      <directionalLight
        position={[26, 36, 22]}
        intensity={1.75}
        castShadow
        shadow-mapSize-width={2048}
        shadow-mapSize-height={2048}
        shadow-camera-left={-32}
        shadow-camera-right={32}
        shadow-camera-top={32}
        shadow-camera-bottom={-32}
        shadow-camera-near={5}
        shadow-camera-far={100}
        shadow-bias={-0.0004}
      />

      <FirstPersonPlayer onLockChange={setPointerLocked} />
      {cameraMode !== 'first_person' && <CameraRig />}
      <VoxelTerrain />
      {cameraMode === 'third_person' && <PlayerCharacter />}
      <Reservoir liters={metrics.reservoirLiters} capacity={metrics.reservoirCapacityLiters} />
      <IrrigationCanals plots={plots} />

      {plots.map((plot) => (
        <FarmPlot
          key={plot.plotId}
          plot={plot}
          isSelected={selectedPlotId === plot.plotId}
          onSelect={selectPlot}
        />
      ))}
    </Canvas>
  );
}
