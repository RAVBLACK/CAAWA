import type { ControllerId, SimulationSnapshot } from '../types/simulation';
import type { SimulationAdapter } from './simulationService';

/**
 * Future FastAPI REST / WebSocket adapter connecting to the real Python
 * simulation engine (``simulation/engine.py`` + ``algorithms/caawa_optimizer.py``).
 *
 * NOT connected yet — included to preserve a clean swap-in boundary so no
 * React components need to change when the FastAPI backend is added.
 */
export class FastApiSimulationAdapter implements SimulationAdapter {
  readonly isMock = false;

  constructor(private readonly baseUrl: string = 'http://127.0.0.1:8000') {}

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const res = await fetch(`${this.baseUrl}${path}`, {
      headers: { 'Content-Type': 'application/json' },
      ...init,
    });
    if (!res.ok) {
      throw new Error(`FastAPI backend error ${res.status}: ${res.statusText}`);
    }
    return (await res.json()) as T;
  }

  async initialize(controller: ControllerId, seed = 42): Promise<SimulationSnapshot> {
    return this.request<SimulationSnapshot>('/api/simulation/init', {
      method: 'POST',
      body: JSON.stringify({ controller, seed }),
    });
  }

  async stepDay(controller: ControllerId): Promise<SimulationSnapshot> {
    return this.request<SimulationSnapshot>('/api/simulation/step', {
      method: 'POST',
      body: JSON.stringify({ controller }),
    });
  }

  async reset(controller: ControllerId, seed = 42): Promise<SimulationSnapshot> {
    return this.request<SimulationSnapshot>('/api/simulation/reset', {
      method: 'POST',
      body: JSON.stringify({ controller, seed }),
    });
  }

  async recomputeForController(controller: ControllerId): Promise<SimulationSnapshot> {
    return this.request<SimulationSnapshot>('/api/simulation/allocate', {
      method: 'POST',
      body: JSON.stringify({ controller }),
    });
  }
}
