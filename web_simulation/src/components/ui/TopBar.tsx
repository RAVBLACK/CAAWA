import { Cloud, CloudRain, Sun, Flame } from 'lucide-react';
import { useFarmStore } from '../../store/useFarmStore';

export function TopBar() {
  const metrics = useFarmStore((s) => s.metrics);
  const isMockData = useFarmStore((s) => s.isMockData);
  const backendOffline = useFarmStore((s) => s.backendOffline);

  const w = metrics.weatherCondition ?? 'sunny';
  const WeatherIcon =
    w === 'rain' ? CloudRain : w === 'cloudy' ? Cloud : w === 'drought' ? Flame : Sun;
  const wLabel =
    w === 'rain' ? 'Rainy' : w === 'cloudy' ? 'Cloudy' : w === 'drought' ? 'Drought' : 'Sunny';

  return (
    <header className="pointer-events-none fixed left-4 top-4 z-20">
      <div className="pointer-events-auto flex items-center gap-2.5 rounded-full border border-white/15 bg-slate-950/55 px-4 py-1.5 text-xs text-white backdrop-blur-md">
        <WeatherIcon className="h-3.5 w-3.5 text-amber-300" />
        <span className="font-medium">
          {wLabel} — Day {metrics.day}
        </span>
        {!backendOffline && (
          <span
            className={`h-2 w-2 rounded-full ${isMockData ? 'bg-amber-400' : 'bg-emerald-400'}`}
            title={isMockData ? 'Mock Demo Mode' : 'Live Python Backend'}
          />
        )}
      </div>
    </header>
  );
}
