import type { ControllerId, SimulationSnapshot } from '../types/simulation';

/**
 * Modular adapter interface connecting the 3D Digital Twin to either:
 *   - MockSimulationAdapter (local demonstration data, clearly badged)
 *   - FastApiSimulationAdapter (future REST / WebSocket bridge to Python engine)
 */
export interface SimulationAdapter {
  readonly isMock: boolean;
  initialize(controller: ControllerId, seed?: number): Promise<SimulationSnapshot>;
  stepDay(controller: ControllerId): Promise<SimulationSnapshot>;
  reset(controller: ControllerId, seed?: number): Promise<SimulationSnapshot>;
  recomputeForController(controller: ControllerId): Promise<SimulationSnapshot>;
}
