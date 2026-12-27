import { useFarmStore } from '../../store/useFarmStore';

function moistureWord(pct: number): string {
  if (pct >= 68) return 'Well watered';
  if (pct >= 48) return 'Moist';
  if (pct >= 30) return 'Drying';
  return 'Dry';
}

function healthWord(stress: number): string {
  if (stress < 0.12) return 'Healthy';
  if (stress < 0.28) return 'Growing well';
  if (stress < 0.50) return 'Needs water';
  return 'Stressed';
}

export function PlotInspector() {
  const selectedPlotId = useFarmStore((s) => s.selectedPlotId);
  const plots = useFarmStore((s) => s.plots);
  const selectPlot = useFarmStore((s) => s.selectPlot);

  const plot = plots.find((p) => p.plotId === selectedPlotId);
  if (!plot) return null;

  const moisture = plot.moistureLabel ?? moistureWord(plot.soilMoisture);
  const health = plot.healthLabel ?? healthWord(plot.cropStress);

  return (
    <aside
      className="fixed right-4 top-4 z-20 w-52 rounded-2xl border border-white/15 bg-slate-950/65 p-3.5 text-xs text-white backdrop-blur-md"
      onClick={() => selectPlot(null)}
    >
      <div className="mb-2 text-sm font-semibold capitalize">{plot.crop}</div>
      <dl className="space-y-1.5 text-[12px]">
        <div className="flex justify-between">
          <dt className="text-slate-300">Moisture</dt>
          <dd className="font-medium text-sky-200">{moisture}</dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-slate-300">Health</dt>
          <dd className="font-medium text-emerald-200">{health}</dd>
        </div>
        <div className="flex justify-between">
          <dt className="text-slate-300">Water today</dt>
          <dd className="font-mono text-slate-100">{Math.round(plot.waterReceivedLiters)} L</dd>
        </div>
      </dl>
    </aside>
  );
}
