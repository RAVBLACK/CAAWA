import { Droplets, Flame, Gauge, Scale, Sprout, Sun, CloudRain } from 'lucide-react';
import { useFarmStore } from '../../store/useFarmStore';

export function TopBar() {
  const metrics = useFarmStore((s) => s.metrics);
  const isMockData = useFarmStore((s) => s.isMockData);

  const items = [
    { icon: Sun, label: 'Day', value: `${metrics.day}`, accent: 'text-amber-300' },
    { icon: Droplets, label: 'Reservoir', value: `${metrics.reservoirLiters.toLocaleString()} L`, accent: 'text-sky-300' },
    { icon: Gauge, label: 'Used', value: `${metrics.totalWaterConsumedLiters.toLocaleString()} L`, accent: 'text-cyan-300' },
    { icon: Flame, label: 'Avg Stress', value: metrics.averageStress.toFixed(3), accent: metrics.averageStress > 0.35 ? 'text-rose-400' : 'text-emerald-300' },
    { icon: Flame, label: 'Max Stress', value: metrics.maxStress.toFixed(3), accent: metrics.maxStress > 0.55 ? 'text-rose-400' : 'text-amber-300' },
    { icon: Scale, label: 'Fairness', value: metrics.jainsFairness.toFixed(3), accent: 'text-indigo-300' },
    { icon: Sprout, label: 'Stressed / Irrig.', value: `${metrics.stressedPlotCount} / ${metrics.irrigatedPlotCount}`, accent: 'text-lime-300' },
  ];

  return (
    <header className="pointer-events-none fixed left-4 right-4 top-4 z-20 flex flex-wrap items-center justify-between gap-2">
      <div className="hud-panel pointer-events-auto flex items-center gap-3 rounded-xl px-3.5 py-2">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-sky-500/20 text-sky-300">
          <Droplets className="h-4 w-4" />
        </div>
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-sm font-semibold tracking-tight text-white">CAAWA 3D Digital Twin</h1>
            {isMockData && (
              <span className="rounded-full bg-amber-500/20 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-amber-300 border border-amber-400/30">
                Mock Demo Data
              </span>
            )}
          </div>
          <p className="flex items-center gap-2 text-[11px] text-slate-400">
            <span className="inline-flex items-center gap-1">
              {metrics.rainfallMm > 0 ? <CloudRain className="h-3 w-3 text-sky-300" /> : <Sun className="h-3 w-3 text-amber-300" />}
              {metrics.rainfallMm > 0 ? `${metrics.rainfallMm} mm rain` : 'Dry'}
            </span>
            <span>•</span>
            <span>{metrics.temperatureC}°C</span>
          </p>
        </div>
      </div>

      <div className="hud-panel pointer-events-auto flex flex-wrap items-center gap-4 rounded-xl px-4 py-2">
        {items.map((item) => {
          const Icon = item.icon;
          return (
            <div key={item.label} className="flex items-center gap-2">
              <Icon className={`h-3.5 w-3.5 ${item.accent}`} />
              <div className="leading-tight">
                <div className="text-[10px] uppercase tracking-wider text-slate-400">{item.label}</div>
                <div className="font-mono text-xs font-semibold text-white">{item.value}</div>
              </div>
            </div>
          );
        })}
      </div>
    </header>
  );
}
