import { Droplets, Eye, Pause, Play, RotateCcw, StepForward, Info } from 'lucide-react';
import { CONTROLLER_OPTIONS, type ControllerId } from '../../types/simulation';
import { useFarmStore } from '../../store/useFarmStore';

export function ControlDock() {
  const isRunning = useFarmStore((s) => s.isRunning);
  const controller = useFarmStore((s) => s.controller);
  const cameraMode = useFarmStore((s) => s.cameraMode);
  const showOverview = useFarmStore((s) => s.showOverview);
  const setRunning = useFarmStore((s) => s.setRunning);
  const stepDay = useFarmStore((s) => s.stepDay);
  const runIrrigation = useFarmStore((s) => s.runIrrigation);
  const reset = useFarmStore((s) => s.reset);
  const setController = useFarmStore((s) => s.setController);
  const setCameraMode = useFarmStore((s) => s.setCameraMode);
  const toggleOverview = useFarmStore((s) => s.toggleOverview);

  return (
    <div className="pointer-events-none fixed bottom-4 left-4 right-4 z-20 flex flex-wrap items-end justify-between gap-2">
      {/* Essential 5 research controls */}
      <div className="hud-panel pointer-events-auto flex flex-wrap items-center gap-2 rounded-xl p-2">
        <button
          onClick={() => setRunning(!isRunning)}
          className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
            isRunning
              ? 'border border-amber-400/30 bg-amber-500/20 text-amber-200 hover:bg-amber-500/30'
              : 'border border-emerald-400/30 bg-emerald-500/20 text-emerald-200 hover:bg-emerald-500/30'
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
          Next Day
        </button>

        <button
          onClick={() => void runIrrigation()}
          className="flex items-center gap-1 rounded-lg border border-sky-400/40 bg-sky-500/20 px-2.5 py-1.5 text-xs font-semibold text-sky-100 hover:bg-sky-500/30"
        >
          <Droplets className="h-3.5 w-3.5" />
          Run Irrigation
        </button>

        <button
          onClick={() => void reset()}
          className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
          title="Reset simulation"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          Reset
        </button>

        <div className="mx-1 h-5 w-px bg-slate-700" />

        <select
          value={controller}
          onChange={(e) => void setController(e.target.value as ControllerId)}
          className="rounded-lg border border-sky-500/40 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-sky-100 outline-none focus:border-sky-400"
          aria-label="Controller selection"
        >
          {CONTROLLER_OPTIONS.map((opt) => (
            <option key={opt.id} value={opt.id}>
              {opt.label}
            </option>
          ))}
        </select>

        <button
          onClick={toggleOverview}
          className={`flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
            showOverview
              ? 'border-sky-400/50 bg-sky-500/20 text-sky-200'
              : 'border-slate-700 bg-slate-800/80 text-slate-200 hover:bg-slate-700'
          }`}
        >
          <Info className="h-3.5 w-3.5" />
          Overview
        </button>
      </div>

      {/* Camera switcher */}
      <div className="hud-panel pointer-events-auto flex items-center gap-1.5 rounded-xl p-2">
        <button
          onClick={() => setCameraMode('first_person')}
          className={`flex items-center gap-1 rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
            cameraMode === 'first_person'
              ? 'border-sky-400/50 bg-sky-500/20 text-sky-200'
              : 'border-slate-700 bg-slate-800/70 text-slate-300 hover:bg-slate-700'
          }`}
        >
          <Eye className="h-3.5 w-3.5" />
          First-Person
        </button>
        <button
          onClick={() => setCameraMode('third_person')}
          className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
            cameraMode === 'third_person'
              ? 'border-sky-400/40 bg-sky-500/20 text-sky-200'
              : 'border-slate-700 bg-slate-800/70 text-slate-300 hover:bg-slate-700'
          }`}
        >
          3rd Person
        </button>
        <button
          onClick={() => setCameraMode('free')}
          className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
            cameraMode === 'free'
              ? 'border-sky-400/40 bg-sky-500/20 text-sky-200'
              : 'border-slate-700 bg-slate-800/70 text-slate-300 hover:bg-slate-700'
          }`}
        >
          Free
        </button>
      </div>
    </div>
  );
}
