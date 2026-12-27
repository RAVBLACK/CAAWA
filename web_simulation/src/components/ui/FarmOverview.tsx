import { X } from 'lucide-react';
import { CONTROLLER_OPTIONS } from '../../types/simulation';
import { useFarmStore } from '../../store/useFarmStore';

export function FarmOverview() {
  const showOverview = useFarmStore((s) => s.showOverview);
  const toggleOverview = useFarmStore((s) => s.toggleOverview);
  const metrics = useFarmStore((s) => s.metrics);
  const controller = useFarmStore((s) => s.controller);

  if (!showOverview) return null;
  const ctrlLabel = CONTROLLER_OPTIONS.find((c) => c.id === controller)?.label ?? controller;

  return (
    <aside className="hud-panel fixed left-4 top-20 z-20 w-64 rounded-xl p-3.5 text-xs">
      <div className="mb-2.5 flex items-center justify-between">
        <h2 className="font-semibold text-white">Farm Overview</h2>
        <button
          onClick={toggleOverview}
          className="rounded p-0.5 text-slate-400 hover:bg-slate-800 hover:text-white"
          aria-label="Close overview"
        >
          <X className="h-4 w-4" />
        </button>
      </div>
      <dl className="space-y-2 text-[11px]">
        <div className="flex justify-between">
          <dt className="text-slate-400">Reservoir Water</dt>
          <dd className="font-mono font-semibold text-sky-300">{metrics.reservoirLiters.toLocaleString()} L</dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-slate-400">Irrigation Delivered</dt>
          <dd className="font-mono font-semibold text-cyan-300">{metrics.dailyWaterSuppliedLiters.toLocaleString()} L</dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-slate-400">Average Crop Stress</dt>
          <dd className="font-mono font-semibold text-emerald-300">{metrics.averageStress.toFixed(3)}</dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-slate-400">Stressed Plots</dt>
          <dd className="font-mono font-semibold text-amber-300">{metrics.stressedPlotCount} / 20</dd>
        </div>
        <div className="flex justify-between border-t border-slate-800 pt-1.5">
          <dt className="text-slate-400">Controller</dt>
          <dd className="font-semibold text-sky-200">{ctrlLabel}</dd>
        </div>
      </dl>
    </aside>
  );
}
