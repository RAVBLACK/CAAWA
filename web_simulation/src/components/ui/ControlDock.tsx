import { Pause, Play, RotateCcw, StepForward, ArrowLeftRight } from 'lucide-react';
import { SCENARIO_OPTIONS, type ScenarioId } from '../../types/simulation';
import { useFarmStore } from '../../store/useFarmStore';

export function ControlDock() {
  const isRunning = useFarmStore((s) => s.isRunning);
  const controller = useFarmStore((s) => s.controller);
  const scenario = useFarmStore((s) => s.scenario);
  const cameraMode = useFarmStore((s) => s.cameraMode);
  const setRunning = useFarmStore((s) => s.setRunning);
  const stepDay = useFarmStore((s) => s.stepDay);
  const reset = useFarmStore((s) => s.reset);
  const setScenario = useFarmStore((s) => s.setScenario);
  const toggleTraditionalVsRcMbwf = useFarmStore((s) => s.toggleTraditionalVsRcMbwf);
  const setCameraMode = useFarmStore((s) => s.setCameraMode);

  const isRc = controller === 'rc_mbwf';

  return (
    <div className="pointer-events-none fixed bottom-4 left-1/2 z-20 flex -translate-x-1/2 flex-wrap items-center gap-2">
      <div className="pointer-events-auto flex flex-wrap items-center gap-2 rounded-full border border-white/15 bg-slate-950/60 px-3 py-1.5 backdrop-blur-md">
        <button
          onClick={() => setRunning(!isRunning)}
          className={`flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold transition ${
            isRunning
              ? 'bg-amber-500/25 text-amber-100 hover:bg-amber-500/35'
              : 'bg-emerald-500/25 text-emerald-100 hover:bg-emerald-500/35'
          }`}
        >
          {isRunning ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
          {isRunning ? 'Pause' : 'Start'}
        </button>

        <button
          onClick={() => void stepDay()}
          disabled={isRunning}
          className="flex items-center gap-1 rounded-full px-2.5 py-1 text-xs text-slate-100 hover:bg-white/10 disabled:opacity-40"
          title="Advance 1 day"
        >
          <StepForward className="h-3.5 w-3.5" />
          Next
        </button>

        <button
          onClick={() => void toggleTraditionalVsRcMbwf()}
          className={`flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold transition ${
            isRc
              ? 'bg-sky-500/30 text-sky-100 hover:bg-sky-500/40'
              : 'bg-amber-500/25 text-amber-100 hover:bg-amber-500/35'
          }`}
          title="Reset same weather & switch between Traditional and RC-MBWF"
        >
          <ArrowLeftRight className="h-3.5 w-3.5" />
          {isRc ? 'Switch to Traditional' : 'Switch to RC-MBWF'}
        </button>

        <select
          value={scenario}
          onChange={(e) => void setScenario(e.target.value as ScenarioId)}
          className="rounded-full border border-white/15 bg-slate-900/90 px-2.5 py-1 text-xs text-slate-100 outline-none"
          aria-label="Weather scenario"
        >
          {SCENARIO_OPTIONS.map((opt) => (
            <option key={opt.id} value={opt.id}>
              {opt.label}
            </option>
          ))}
        </select>

        <button
          onClick={() => void reset()}
          className="flex items-center gap-1 rounded-full p-1.5 text-slate-200 hover:bg-white/10"
          title="Reset farm"
          aria-label="Reset farm"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>

        <button
          onClick={() => setCameraMode(cameraMode === 'first_person' ? 'free' : 'first_person')}
          className="rounded-full border border-white/15 px-2.5 py-1 text-[11px] text-slate-200 hover:bg-white/10"
        >
          {cameraMode === 'first_person' ? 'Orbit' : 'Walk'}
        </button>
      </div>
    </div>
  );
}
