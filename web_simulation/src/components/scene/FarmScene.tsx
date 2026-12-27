import { Canvas } from '@react-three/fiber';
import { useFarmStore } from '../../store/useFarmStore';
import { CameraRig } from './CameraRig';
import { FarmPlot } from './FarmPlot';
import { FirstPersonPlayer } from './FirstPersonPlayer';
import { IrrigationCanals } from './IrrigationCanals';
import { PlayerCharacter } from './PlayerCharacter';
import { Reservoir } from './Reservoir';
import { VoxelTerrain } from './VoxelTerrain';
import { WeatherEffects } from './WeatherEffects';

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
      camera={{ position: [0, 1.75, 5.8], fov: 64, near: 0.25, far: 180 }}
      className="h-full w-full"
      onPointerMissed={() => selectPlot(null)}
    >
      <WeatherEffects condition={metrics.weatherCondition ?? 'sunny'} />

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
