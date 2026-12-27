import { X } from 'lucide-react';
import { useFarmStore } from '../../store/useFarmStore';

export function CompareDrawer() {
  const showCompare = useFarmStore((s) => s.showCompare);
  const comparisonRows = useFarmStore((s) => s.comparisonRows);
  const controller = useFarmStore((s) => s.controller);
  const setController = useFarmStore((s) => s.setController);
  const toggleCompare = useFarmStore((s) => s.toggleCompare);

  if (!showCompare) return null;

  return (
    <section className="hud-panel fixed bottom-20 left-4 z-20 w-[440px] max-w-[calc(100vw-2rem)] rounded-xl p-3.5 text-xs">
      <div className="mb-2.5 flex items-center justify-between">
        <div>
          <h3 className="font-semibold text-white">Controller Comparison (Mock Demo)</h3>
          <p className="text-[10px] text-slate-400">Click a row to switch active allocator on current farm state</p>
        </div>
        <button onClick={toggleCompare} className="rounded-md p-1 text-slate-400 hover:bg-slate-800 hover:text-white">
          <X className="h-4 w-4" />
        </button>
      </div>

      <table className="w-full text-left font-mono text-[11px]">
        <thead>
          <tr className="border-b border-slate-700/80 text-[10px] uppercase text-slate-400">
            <th className="py-1.5">Controller</th>
            <th className="py-1.5 text-right">Avg Stress</th>
            <th className="py-1.5 text-right">Fairness</th>
            <th className="py-1.5 text-right">Water (L)</th>
            <th className="py-1.5 text-right">Plots</th>
          </tr>
        </thead>
        <tbody>
          {comparisonRows.map((row) => {
            const active = row.controller === controller;
            return (
              <tr
                key={row.controller}
                onClick={() => void setController(row.controller)}
                className={`cursor-pointer border-b border-slate-800/70 transition ${
                  active ? 'bg-sky-500/20 text-sky-100' : 'text-slate-300 hover:bg-slate-800/60'
                }`}
              >
                <td className="py-1.5 font-sans font-medium">{row.label}</td>
                <td className="py-1.5 text-right">{row.avgStress.toFixed(3)}</td>
                <td className="py-1.5 text-right">{row.fairness.toFixed(3)}</td>
                <td className="py-1.5 text-right">{row.waterUsedLiters.toLocaleString()}</td>
                <td className="py-1.5 text-right">{row.irrigatedPlots}/20</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}
