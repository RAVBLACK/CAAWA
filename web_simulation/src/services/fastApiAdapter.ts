import type { ControllerId, ScenarioId, SimulationSnapshot } from '../types/simulation';
import type { SimulationAdapter } from './simulationService';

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

  async initialize(controller: ControllerId, seed = 42, scenario: ScenarioId = 'drought'): Promise<SimulationSnapshot> {
    return this.request<SimulationSnapshot>('/api/simulation/init', {
      method: 'POST',
      body: JSON.stringify({ controller, seed, scenario }),
    });
  }

  async stepDay(controller: ControllerId): Promise<SimulationSnapshot> {
    return this.request<SimulationSnapshot>('/api/simulation/step', {
      method: 'POST',
      body: JSON.stringify({ controller }),
    });
  }

  async irrigate(controller: ControllerId): Promise<SimulationSnapshot> {
    return this.request<SimulationSnapshot>('/api/simulation/irrigate', {
      method: 'POST',
      body: JSON.stringify({ controller }),
    });
  }

  async reset(controller: ControllerId, seed = 42, scenario: ScenarioId = 'drought'): Promise<SimulationSnapshot> {
    return this.request<SimulationSnapshot>('/api/simulation/reset', {
      method: 'POST',
      body: JSON.stringify({ controller, seed, scenario }),
    });
  }

  async recomputeForController(controller: ControllerId): Promise<SimulationSnapshot> {
    return this.request<SimulationSnapshot>('/api/simulation/allocate', {
      method: 'POST',
      body: JSON.stringify({ controller }),
    });
  }
}
