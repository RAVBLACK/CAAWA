import { useEffect } from 'react';
import { FarmScene } from './components/scene/FarmScene';
import { ControlDock } from './components/ui/ControlDock';
import { FarmOverview } from './components/ui/FarmOverview';
import { PlotInspector } from './components/ui/PlotInspector';
import { TopBar } from './components/ui/TopBar';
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
          Connecting to Python Agricultural Simulation...
        </div>
      )}

      {/* Explicit backend-offline banner (NEVER silently falls back to mock data) */}
      {backendOffline && (
        <div className="fixed left-1/2 top-24 z-50 flex -translate-x-1/2 flex-wrap items-center gap-3 rounded-xl border border-rose-500/50 bg-rose-950/95 px-4 py-2.5 text-xs text-rose-100 shadow-lg">
          <span>{error ?? 'Python backend is unreachable.'}</span>
          <button
            onClick={() => void switchDataSource(true)}
            className="rounded-lg border border-sky-400/50 bg-sky-500/20 px-2.5 py-1 font-semibold text-sky-100 hover:bg-sky-500/30"
          >
            Retry Backend
          </button>
          <button
            onClick={() => void switchDataSource(false)}
            className="rounded-lg border border-amber-400/50 bg-amber-500/20 px-2.5 py-1 font-semibold text-amber-100 hover:bg-amber-500/30"
          >
            Use Mock Demo Mode
          </button>
        </div>
      )}

      {/* First-person crosshair when pointer lock is active */}
      {cameraMode === 'first_person' && pointerLocked && (
        <div className="pointer-events-none fixed inset-0 z-30 flex items-center justify-center">
          <div className="relative h-5 w-5">
            <span className="absolute left-1/2 top-0 h-5 w-0.5 -translate-x-1/2 bg-white/80 shadow" />
            <span className="absolute left-0 top-1/2 h-0.5 w-5 -translate-y-1/2 bg-white/80 shadow" />
          </div>
        </div>
      )}

      {/* Subtle first-person instruction chip */}
      {cameraMode === 'first_person' && !pointerLocked && !backendOffline && (
        <div className="pointer-events-none fixed bottom-20 left-1/2 z-20 -translate-x-1/2 rounded-full border border-white/20 bg-slate-950/70 px-4 py-1.5 text-[11px] text-slate-100 backdrop-blur">
          Click the farm to enter First-Person · WASD move · Shift sprint · Space jump · ESC release mouse
        </div>
      )}

      <FarmScene />
      <TopBar />
      <FarmOverview />
      <PlotInspector />
      <ControlDock />
    </main>
  );
}
