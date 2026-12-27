import {
  BarChart3,
  Camera,
  ChevronRight,
  Compass,
  Pause,
  Play,
  RotateCcw,
  StepForward,
} from 'lucide-react';
import { CONTROLLER_OPTIONS, type ControllerId } from '../../types/simulation';
import { useFarmStore } from '../../store/useFarmStore';

export function ControlDock() {
  const isRunning = useFarmStore((s) => s.isRunning);
  const speedMs = useFarmStore((s) => s.speedMs);
  const controller = useFarmStore((s) => s.controller);
  const cameraMode = useFarmStore((s) => s.cameraMode);
  const showCompare = useFarmStore((s) => s.showCompare);
  const setRunning = useFarmStore((s) => s.setRunning);
  const stepDay = useFarmStore((s) => s.stepDay);
  const reset = useFarmStore((s) => s.reset);
  const setSpeedMs = useFarmStore((s) => s.setSpeedMs);
  const setController = useFarmStore((s) => s.setController);
  const setCameraMode = useFarmStore((s) => s.setCameraMode);
  const triggerCameraReset = useFarmStore((s) => s.triggerCameraReset);
  const toggleCompare = useFarmStore((s) => s.toggleCompare);

  return (
    <div className="pointer-events-none fixed bottom-4 left-4 right-4 z-20 flex flex-wrap items-end justify-between gap-2">
      {/* Playback + Controller */}
      <div className="hud-panel pointer-events-auto flex flex-wrap items-center gap-2 rounded-xl p-2">
        <button
          onClick={() => setRunning(!isRunning)}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
            isRunning
              ? 'bg-amber-500/20 text-amber-200 hover:bg-amber-500/30 border border-amber-400/30'
              : 'bg-emerald-500/20 text-emerald-200 hover:bg-emerald-500/30 border border-emerald-400/30'
          }`}
        >
          {isRunning ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          {isRunning ? 'Pause' : 'Start'}
        </button>

        <button
          onClick={() => void stepDay()}
          disabled={isRunning}
          className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40"
        >
          <StepForward className="h-3.5 w-3.5" />
          +1 Day
        </button>

        <button
          onClick={() => void reset()}
          className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
          title="Reset simulation"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>

        <div className="mx-1 h-5 w-px bg-slate-700" />

        <select
          value={speedMs}
          onChange={(e) => setSpeedMs(Number(e.target.value))}
          className="rounded-lg border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs text-slate-200 outline-none focus:border-sky-400"
          aria-label="Simulation speed"
        >
          <option value={2200}>0.5×</option>
          <option value={1400}>1×</option>
          <option value={750}>2×</option>
          <option value={350}>4×</option>
        </select>

        <select
          value={controller}
          onChange={(e) => void setController(e.target.value as ControllerId)}
          className="rounded-lg border border-sky-500/40 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-sky-100 outline-none focus:border-sky-400"
          aria-label="Irrigation controller"
        >
          {CONTROLLER_OPTIONS.map((opt) => (
            <option key={opt.id} value={opt.id}>
              {opt.label}
            </option>
          ))}
        </select>

        <button
          onClick={toggleCompare}
          className={`flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium transition border ${
            showCompare
              ? 'border-sky-400/50 bg-sky-500/20 text-sky-200'
              : 'border-slate-700 bg-slate-800/80 text-slate-200 hover:bg-slate-700'
          }`}
        >
          <BarChart3 className="h-3.5 w-3.5" />
          Compare
          <ChevronRight className={`h-3 w-3 transition-transform ${showCompare ? 'rotate-90' : ''}`} />
        </button>
      </div>

      {/* Camera presets & controls hint */}
      <div className="hud-panel pointer-events-auto flex items-center gap-1.5 rounded-xl p-2">
        <button
          onClick={() => setCameraMode('third_person')}
          className={`flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium border ${
            cameraMode === 'third_person'
              ? 'border-sky-400/40 bg-sky-500/20 text-sky-200'
              : 'border-slate-700 bg-slate-800/70 text-slate-300 hover:bg-slate-700'
          }`}
        >
          <Compass className="h-3.5 w-3.5" />
          3rd Person
        </button>
        <button
          onClick={() => setCameraMode('free')}
          className={`flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium border ${
            cameraMode === 'free'
              ? 'border-sky-400/40 bg-sky-500/20 text-sky-200'
              : 'border-slate-700 bg-slate-800/70 text-slate-300 hover:bg-slate-700'
          }`}
        >
          Free
        </button>
        <button
          onClick={() => setCameraMode('top_down')}
          className={`flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium border ${
            cameraMode === 'top_down'
              ? 'border-sky-400/40 bg-sky-500/20 text-sky-200'
              : 'border-slate-700 bg-slate-800/70 text-slate-300 hover:bg-slate-700'
          }`}
        >
          <Camera className="h-3.5 w-3.5" />
          Top-Down
        </button>
        <button
          onClick={triggerCameraReset}
          className="rounded-lg border border-slate-700 bg-slate-800/70 px-2.5 py-1.5 text-xs text-slate-300 hover:bg-slate-700"
        >
          Reset
        </button>
        <span className="hidden px-2 text-[10px] text-slate-400 xl:inline">
          WASD move · Space jump · Shift sprint · Drag look · Scroll zoom
        </span>
      </div>
    </div>
  );
}
