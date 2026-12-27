import { AlertTriangle, Droplets, Info, X } from 'lucide-react';
import { useFarmStore } from '../../store/useFarmStore';

export function PlotInspector() {
  const selectedPlotId = useFarmStore((s) => s.selectedPlotId);
  const plots = useFarmStore((s) => s.plots);
  const selectPlot = useFarmStore((s) => s.selectPlot);

  const plot = plots.find((p) => p.plotId === selectedPlotId);
  if (!plot) return null;

  const lowConf = plot.sensorDropout || plot.sensorConfidence < 0.45;
  const stressColor =
    plot.cropStress >= 0.55 ? 'text-rose-400' : plot.cropStress >= 0.25 ? 'text-amber-300' : 'text-emerald-300';

  return (
    <aside className="hud-panel hud-scrollbar fixed right-4 top-20 z-20 max-h-[calc(100vh-11rem)] w-72 overflow-y-auto rounded-xl p-3.5 text-xs">
      <div className="mb-3 flex items-start justify-between">
        <div>
          <div className="flex items-center gap-2">
            <h2 className="font-mono text-base font-bold text-white">{plot.plotId}</h2>
            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] uppercase text-slate-300">
              {plot.crop}
            </span>
            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] uppercase text-slate-400">
              {plot.soilType}
            </span>
          </div>
          <p className="mt-0.5 text-[11px] text-slate-400">
            {plot.areaM2} m² • Stage: <span className="capitalize text-slate-200">{plot.growthStage.replace('_', ' ')}</span>
          </p>
        </div>
        <button
          onClick={() => selectPlot(null)}
          className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-white"
          aria-label="Close plot details"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Soil Moisture bar */}
      <div className="mb-3 space-y-1">
        <div className="flex justify-between text-[11px]">
          <span className="text-slate-400">Soil Moisture</span>
          <span className="font-mono font-semibold text-sky-300">{plot.soilMoisture.toFixed(1)}%</span>
        </div>
        <div className="h-2 overflow-hidden rounded-full bg-slate-800">
          <div
            className="h-full rounded-full bg-gradient-to-r from-amber-600 via-sky-500 to-cyan-400 transition-all duration-300"
            style={{ width: `${Math.max(2, Math.min(100, plot.soilMoisture))}%` }}
          />
        </div>
      </div>

      {/* Key numbers grid */}
      <div className="mb-3 grid grid-cols-2 gap-2">
        <div className="rounded-lg bg-slate-900/70 p-2">
          <div className="text-[10px] text-slate-400">Water Demand</div>
          <div className="font-mono text-xs font-semibold text-white">{plot.waterDemandLiters} L</div>
        </div>
        <div className="rounded-lg bg-slate-900/70 p-2">
          <div className="flex items-center gap-1 text-[10px] text-slate-400">
            <Droplets className="h-3 w-3 text-sky-400" /> Received
          </div>
          <div className="font-mono text-xs font-semibold text-sky-300">{plot.waterReceivedLiters} L</div>
        </div>
        <div className="rounded-lg bg-slate-900/70 p-2">
          <div className="text-[10px] text-slate-400">Current Stress</div>
          <div className={`font-mono text-xs font-semibold ${stressColor}`}>{plot.cropStress.toFixed(3)}</div>
        </div>
        <div className="rounded-lg bg-slate-900/70 p-2">
          <div className="text-[10px] text-slate-400">Sensor Confidence</div>
          <div className={`font-mono text-xs font-semibold ${lowConf ? 'text-amber-300' : 'text-emerald-300'}`}>
            {(plot.sensorConfidence * 100).toFixed(0)}%
          </div>
        </div>
      </div>

      {lowConf && (
        <div className="mb-3 flex items-start gap-2 rounded-lg border border-amber-400/30 bg-amber-500/10 p-2 text-[11px] text-amber-200">
          <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-300" />
          <span>
            {plot.sensorDropout
              ? 'Simulated sensor dropout active. Temporal estimator tracks moisture.'
              : 'Low sensor confidence. CAAWA applies conservative uncertainty margin.'}
          </span>
        </div>
      )}

      {/* Algorithm Decision Explanation */}
      <div className="rounded-lg border border-slate-700/70 bg-slate-900/60 p-2.5">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-slate-300">
            <Info className="h-3 w-3 text-sky-400" /> Allocation Decision
          </span>
          <span className="font-mono text-[11px] font-semibold text-sky-300">
            P = {(plot.irrigationPriority * 100).toFixed(0)}
          </span>
        </div>
        <p className="mb-2 text-[11px] leading-relaxed text-slate-300">{plot.priorityReason}</p>
        <div className="flex items-center justify-between border-t border-slate-800 pt-1.5 font-mono text-[10px] text-slate-400">
          <span>Pred. stress before: {plot.predictedStressBefore.toFixed(3)}</span>
          <span className="text-emerald-300">after: {plot.predictedStressAfter.toFixed(3)}</span>
        </div>
      </div>
    </aside>
  );
}
