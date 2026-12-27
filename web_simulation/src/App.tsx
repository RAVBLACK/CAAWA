import { useEffect } from 'react';
import { ControlDock } from './components/ui/ControlDock';
import { PlotInspector } from './components/ui/PlotInspector';
import { TopBar } from './components/ui/TopBar';
import { BabylonFarmCanvas } from './game/BabylonFarmCanvas';
import { useFarmStore } from './store/useFarmStore';

export default function App() {
  const init = useFarmStore((s) => s.init);
  const stepDay = useFarmStore((s) => s.stepDay);
  const isRunning = useFarmStore((s) => s.isRunning);
  const speedMs = useFarmStore((s) => s.speedMs);
  const isLoading = useFarmStore((s) => s.isLoading);
  const error = useFarmStore((s) => s.error);
  const backendOffline = useFarmStore((s) => s.backendOffline);
  const switchDataSource = useFarmStore((s) => s.switchDataSource);
  const cameraMode = useFarmStore((s) => s.cameraMode);
  const pointerLocked = useFarmStore((s) => s.pointerLocked);

  useEffect(() => {
    void init();
  }, [init]);

  useEffect(() => {
    if (!isRunning) return;
    const timer = window.setInterval(() => {
      void stepDay();
    }, speedMs);
    return () => window.clearInterval(timer);
  }, [isRunning, speedMs, stepDay]);

  return (
    <main className="relative h-screen w-screen overflow-hidden bg-slate-950">
      {isLoading && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/90 text-sm text-sky-200">
          Loading Babylon.js Farm...
        </div>
      )}

      {backendOffline && (
        <div className="fixed left-1/2 top-16 z-50 flex -translate-x-1/2 items-center gap-3 rounded-full border border-rose-400/40 bg-rose-950/90 px-4 py-1.5 text-xs text-rose-100 backdrop-blur">
          <span>{error ?? 'Python backend offline'}</span>
          <button
            onClick={() => void switchDataSource(true)}
            className="rounded-full bg-white/15 px-2.5 py-0.5 font-medium hover:bg-white/25"
          >
            Retry
          </button>
          <button
            onClick={() => void switchDataSource(false)}
            className="rounded-full bg-amber-500/30 px-2.5 py-0.5 font-medium text-amber-100 hover:bg-amber-500/40"
          >
            Demo Mode
          </button>
        </div>
      )}

      {/* Minimal center crosshair in FPP */}
      {cameraMode === 'first_person' && pointerLocked && (
        <div className="pointer-events-none fixed inset-0 z-30 flex items-center justify-center">
          <div className="relative h-4 w-4">
            <span className="absolute left-1/2 top-0 h-4 w-0.5 -translate-x-1/2 bg-white/80" />
            <span className="absolute left-0 top-1/2 h-0.5 w-4 -translate-y-1/2 bg-white/80" />
          </div>
        </div>
      )}

      {!pointerLocked && !backendOffline && (
        <div className="pointer-events-none fixed bottom-16 left-1/2 z-20 -translate-x-1/2 rounded-full bg-slate-950/55 px-3.5 py-1 text-[11px] text-white/85 backdrop-blur">
          {cameraMode === 'first_person'
            ? 'Click field to look · WASD move · Shift sprint · Space jump · ESC free mouse'
            : 'Drag to orbit · Scroll to zoom · WASD walk · Shift sprint · Space jump'}
        </div>
      )}

      <BabylonFarmCanvas />
      <TopBar />
      <PlotInspector />
      <ControlDock />
    </main>
  );
}
