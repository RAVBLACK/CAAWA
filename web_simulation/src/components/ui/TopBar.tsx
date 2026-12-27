import { Droplets, Sun } from 'lucide-react';
import { CONTROLLER_OPTIONS } from '../../types/simulation';
import { useFarmStore } from '../../store/useFarmStore';

export function TopBar() {
  const metrics = useFarmStore((s) => s.metrics);
  const controller = useFarmStore((s) => s.controller);
  const isMockData = useFarmStore((s) => s.isMockData);
  const backendOffline = useFarmStore((s) => s.backendOffline);

  const ctrlLabel = CONTROLLER_OPTIONS.find((c) => c.id === controller)?.label ?? controller;

  return (
    <header className="pointer-events-none fixed left-4 right-4 top-4 z-20 flex flex-wrap items-center justify-between gap-2">
      <div className="hud-panel pointer-events-auto flex items-center gap-3 rounded-xl px-3.5 py-2">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-500/20 text-sky-300">
          <Droplets className="h-4 w-4" />
        </div>
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-sm font-semibold tracking-tight text-white">
              Confidence-Aware Intelligent Water Allocation for Agriculture
            </h1>
            {backendOffline ? (
              <span className="rounded-full border border-rose-400/40 bg-rose-500/20 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-rose-200">
                Backend Offline
              </span>
            ) : isMockData ? (
              <span className="rounded-full border border-amber-400/30 bg-amber-500/20 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-amber-300">
                Mock Demo Mode
              </span>
            ) : (
              <span className="rounded-full border border-emerald-400/30 bg-emerald-500/20 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-emerald-300">
                Live Python Backend
              </span>
            )}
          </div>
        </div>
      </div>

      <div className="hud-panel pointer-events-auto flex flex-wrap items-center gap-5 rounded-xl px-4 py-2">
        <div className="flex items-center gap-1.5">
          <Sun className="h-3.5 w-3.5 text-amber-300" />
          <div className="leading-tight">
            <div className="text-[10px] uppercase tracking-wider text-slate-400">Day</div>
            <div className="font-mono text-xs font-semibold text-white">{metrics.day}</div>
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          <Droplets className="h-3.5 w-3.5 text-sky-300" />
          <div className="leading-tight">
            <div className="text-[10px] uppercase tracking-wider text-slate-400">Reservoir</div>
            <div className="font-mono text-xs font-semibold text-white">
              {metrics.reservoirLiters.toLocaleString()} L
            </div>
          </div>
        </div>
        <div className="leading-tight">
          <div className="text-[10px] uppercase tracking-wider text-slate-400">Controller</div>
          <div className="text-xs font-semibold text-sky-200">{ctrlLabel}</div>
        </div>
      </div>
    </header>
  );
}
