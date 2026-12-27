import { useEffect } from 'react';
import { FarmScene } from './components/scene/FarmScene';
import { CompareDrawer } from './components/ui/CompareDrawer';
import { ControlDock } from './components/ui/ControlDock';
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
          Initializing 3D Agricultural Digital Twin...
        </div>
      )}

      {error && (
        <div className="fixed left-1/2 top-24 z-50 -translate-x-1/2 rounded-xl border border-rose-500/40 bg-rose-950/90 px-4 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      <FarmScene />
      <TopBar />
      <PlotInspector />
      <CompareDrawer />
      <ControlDock />
    </main>
  );
}
