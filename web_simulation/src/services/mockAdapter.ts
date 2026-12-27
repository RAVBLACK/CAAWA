import type {
  ControllerComparisonRow,
  ControllerId,
  CropType,
  GrowthStage,
  PlotState,
  SimulationMetrics,
  SimulationSnapshot,
  SoilType,
} from '../types/simulation';
import { CONTROLLER_OPTIONS } from '../types/simulation';
import type { SimulationAdapter } from './simulationService';

/**
 * Deterministic 20-plot DEMO adapter for Phase 1 visualization.
 *
 * IMPORTANT: This is demonstration data running locally in the browser so the
 * 3D world is immediately interactive without a backend server. It does NOT
 * replace the Python CAAWA / CAAWA-Optimizer research algorithms.
 */

const PLOT_ROWS = 4;
const PLOT_COLS = 5;
const GROWTH_STAGES: GrowthStage[] = ['initial', 'development', 'mid_season', 'late_season'];

// Spatial layout around central reservoir at (0, 0)
// Left wing: 10 plots (2 cols x 5 rows) or 2x5 north + 2x5 south?
// Clean symmetric campus layout: 5 cols x 2 rows NORTH of reservoir, 5 cols x 2 rows SOUTH!
export function getPlotWorldPosition(index: number): { row: number; col: number; x: number; z: number } {
  const row = Math.floor(index / PLOT_COLS); // 0..3
  const col = index % PLOT_COLS;             // 0..4
  const spacingX = 6.2;
  const x = (col - (PLOT_COLS - 1) / 2) * spacingX;
  // Gap around z = 0 for central reservoir & main stone avenue
  const zOffsets = [-16.2, -9.8, 9.8, 16.2];
  return { row, col, x, z: zOffsets[row] };
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function computeJains(values: number[]): number {
  const denom = values.length * values.reduce((s, v) => s + v * v, 0);
  if (denom <= 0) return 1;
  const sum = values.reduce((s, v) => s + v, 0);
  return Math.max(0, Math.min(1, (sum * sum) / denom));
}

function stageForDay(day: number): GrowthStage {
  if (day < 6) return GROWTH_STAGES[0];
  if (day < 14) return GROWTH_STAGES[1];
  if (day < 24) return GROWTH_STAGES[2];
  return GROWTH_STAGES[3];
}

function computeStress(moisturePct: number, crop: CropType): number {
  const crit = crop === 'maize' ? 58 : 54;
  const wp = 20;
  if (moisturePct >= crit) return 0;
  if (moisturePct <= wp) return 1;
  return (crit - moisturePct) / (crit - wp);
}

interface DemoAllocation {
  received: number;
  priority: number;
  reason: string;
  predBefore: number;
  predAfter: number;
}

function simulateDemoAllocation(
  plots: PlotState[],
  controller: ControllerId,
  day: number,
  budgetLiters: number,
): Record<string, DemoAllocation> {
  const result: Record<string, DemoAllocation> = {};
  const entries = plots.map((p, idx) => {
    const predBefore = Math.min(1, computeStress(Math.max(0, p.soilMoisture - 6), p.crop));
    const deficit = (100 - p.soilMoisture) / 100;
    const vuln = p.crop === 'maize' ? 1.12 : 0.95;
    const unc = 1 - p.sensorConfidence;

    let priority = deficit;
    let reason = 'Scheduled cycle';

    if (controller === 'scheduled') {
      const onCycle = (day + idx) % 2 === 0;
      priority = onCycle ? 0.85 : 0.12;
      reason = onCycle ? 'On fixed 2-day irrigation calendar' : 'Off-cycle day (skipped by fixed schedule)';
    } else if (controller === 'greedy_sensor') {
      const noisyDeficit = Math.max(0, Math.min(1, deficit + (p.sensorDropout ? -0.18 : (idx % 3 - 1) * unc * 0.25)));
      priority = noisyDeficit;
      reason = p.sensorDropout
        ? 'Missing sensor reading: fell back to mid-capacity estimate'
        : 'Ranked by largest immediate noisy sensor deficit';
    } else if (controller === 'caawa') {
      priority = Math.min(1, 0.35 * predBefore + 0.25 * deficit + 0.2 * unc + 0.2 * (vuln - 0.5));
      reason =
        unc > 0.45
          ? 'Boosted by low sensor confidence & uncertainty margin'
          : 'Weighted score: predicted stress, stage sensitivity & fairness';
    } else if (controller === 'caawa_optimizer') {
      priority = Math.min(1, 0.55 * predBefore * vuln + 0.3 * deficit + 0.15 * unc);
      reason =
        predBefore > 0.35
          ? 'High marginal stress reduction per litre over 3-day horizon'
          : 'Lower marginal benefit than drier plots; partial/deferred';
    } else {
      priority = Math.min(1, 0.45 * predBefore * vuln + 0.35 * deficit + 0.2 * (p.waterReceivedLiters < 120 ? 0.9 : 0.3));
      reason = 'Balanced MPC: 30% fairness reserve + marginal-benefit optimization';
    }

    return { plot: p, idx, priority, reason, predBefore };
  });

  const sorted = [...entries].sort((a, b) => b.priority - a.priority || a.idx - b.idx);
  let remaining = budgetLiters;

  if (controller === 'scheduled') {
    const active = entries.filter((e) => (day + e.idx) % 2 === 0);
    const desired = active.reduce((s, e) => s + Math.min(620, e.plot.waterDemandLiters), 0);
    const scale = desired > 0 ? Math.min(1, remaining / desired) : 0;
    for (const e of entries) {
      const amt = (day + e.idx) % 2 === 0 ? Math.min(620, e.plot.waterDemandLiters) * scale : 0;
      const gainPct = amt / (e.plot.areaM2 * 1.4);
      const predAfter = Math.max(0, computeStress(Math.min(100, e.plot.soilMoisture + gainPct - 4), e.plot.crop));
      result[e.plot.plotId] = { received: amt, priority: e.priority, reason: e.reason, predBefore: e.predBefore, predAfter };
    }
  } else if (controller === 'caawa_opt_balanced') {
    const reserve = budgetLiters * 0.3;
    const totalReq = entries.reduce((s, e) => s + e.plot.waterDemandLiters, 0);
    const shareScale = totalReq > 0 ? Math.min(1, reserve / totalReq) : 0;
    const allocMap: Record<string, number> = {};
    for (const e of entries) {
      const base = e.plot.waterDemandLiters * shareScale;
      allocMap[e.plot.plotId] = base;
      remaining -= base;
    }
    for (const e of sorted) {
      if (remaining <= 0) break;
      const headroom = Math.max(0, e.plot.waterDemandLiters - allocMap[e.plot.plotId]);
      const grant = Math.min(headroom, remaining);
      allocMap[e.plot.plotId] += grant;
      remaining -= grant;
    }
    for (const e of entries) {
      const amt = allocMap[e.plot.plotId];
      const gainPct = amt / (e.plot.areaM2 * 1.4);
      const predAfter = Math.max(0, computeStress(Math.min(100, e.plot.soilMoisture + gainPct - 4), e.plot.crop));
      result[e.plot.plotId] = { received: amt, priority: e.priority, reason: e.reason, predBefore: e.predBefore, predAfter };
    }
  } else {
    for (const e of sorted) {
      const grant = Math.max(0, Math.min(e.plot.waterDemandLiters, remaining));
      remaining -= grant;
      const gainPct = grant / (e.plot.areaM2 * 1.4);
      const predAfter = Math.max(0, computeStress(Math.min(100, e.plot.soilMoisture + gainPct - 4), e.plot.crop));
      result[e.plot.plotId] = { received: grant, priority: e.priority, reason: e.reason, predBefore: e.predBefore, predAfter };
    }
  }

  return result;
}

export class MockSimulationAdapter implements SimulationAdapter {
  readonly isMock = true;
  private rng: () => number = mulberry32(42);
  private plots: PlotState[] = [];
  private day = 0;
  private reservoirCapacity = 10000;
  private reservoir = 8500;
  private totalConsumed = 0;
  private rainfall = 0;
  private tempC = 28.5;

  private buildInitialPlots(seed: number): PlotState[] {
    this.rng = mulberry32(seed);
    const list: PlotState[] = [];
    for (let i = 0; i < PLOT_ROWS * PLOT_COLS; i++) {
      const pos = getPlotWorldPosition(i);
      const crop: CropType = i % 2 === 0 ? 'wheat' : 'maize';
      const soilType: SoilType = Math.floor(i / 2) % 2 === 0 ? 'loamy' : 'sandy';
      const areaM2 = Math.round((85 + this.rng() * 35) * 10) / 10;
      const moisture = Math.round((32 + this.rng() * 48) * 10) / 10;
      const conf = Math.round((0.32 + this.rng() * 0.65) * 100) / 100;
      const demand = Math.round((crop === 'maize' ? 420 : 360) + this.rng() * 240);
      const stress = computeStress(moisture, crop);
      list.push({
        plotId: `P${String(i + 1).padStart(2, '0')}`,
        index: i,
        gridRow: pos.row,
        gridCol: pos.col,
        worldX: pos.x,
        worldZ: pos.z,
        areaM2,
        crop,
        soilType,
        soilMoisture: moisture,
        moistureCapacityMm: soilType === 'sandy' ? 85 : 145,
        waterDemandLiters: demand,
        waterReceivedLiters: 0,
        growthStage: 'initial',
        cropStress: stress,
        predictedStressBefore: Math.min(1, computeStress(Math.max(0, moisture - 6), crop)),
        predictedStressAfter: stress,
        sensorConfidence: conf,
        sensorDropout: conf < 0.38,
        irrigationPriority: 0.5,
        priorityReason: 'Awaiting first allocation step',
        isIrrigating: false,
      });
    }
    return list;
  }

  private buildSnapshot(controller: ControllerId): SimulationSnapshot {
    const dailySupplied = this.plots.reduce((s, p) => s + p.waterReceivedLiters, 0);
    const dailyDemand = this.plots.reduce((s, p) => s + p.waterDemandLiters, 0);
    const stresses = this.plots.map((p) => p.cropStress);
    const avgStress = stresses.reduce((s, v) => s + v, 0) / Math.max(1, stresses.length);
    const maxStress = Math.max(...stresses, 0);
    const ratios = this.plots.map((p) => (p.waterDemandLiters > 0 ? Math.min(1, p.waterReceivedLiters / p.waterDemandLiters) : 1));
    const metrics: SimulationMetrics = {
      day: this.day,
      reservoirLiters: Math.round(this.reservoir),
      reservoirCapacityLiters: this.reservoirCapacity,
      totalWaterConsumedLiters: Math.round(this.totalConsumed),
      dailyWaterSuppliedLiters: Math.round(dailySupplied),
      dailyWaterDemandLiters: Math.round(dailyDemand),
      averageStress: Number(avgStress.toFixed(3)),
      maxStress: Number(maxStress.toFixed(3)),
      jainsFairness: Number(computeJains(ratios).toFixed(3)),
      stressedPlotCount: this.plots.filter((p) => p.cropStress >= 0.25).length,
      irrigatedPlotCount: this.plots.filter((p) => p.waterReceivedLiters > 10).length,
      rainfallMm: Number(this.rainfall.toFixed(1)),
      temperatureC: Number(this.tempC.toFixed(1)),
    };
    return {
      isMockData: true,
      controller,
      metrics,
      plots: this.plots.map((p) => ({ ...p })),
    };
  }

  async initialize(controller: ControllerId, seed = 42): Promise<SimulationSnapshot> {
    this.day = 1;
    this.reservoir = 8200;
    this.totalConsumed = 0;
    this.rainfall = 0;
    this.tempC = 28.4;
    this.plots = this.buildInitialPlots(seed);
    return this.recomputeForController(controller);
  }

  async reset(controller: ControllerId, seed = 42): Promise<SimulationSnapshot> {
    return this.initialize(controller, seed);
  }

  async recomputeForController(controller: ControllerId): Promise<SimulationSnapshot> {
    const budget = Math.min(this.reservoir, 5600);
    const allocs = simulateDemoAllocation(this.plots, controller, this.day, budget);
    this.plots = this.plots.map((p) => {
      const a = allocs[p.plotId];
      return {
        ...p,
        waterReceivedLiters: Math.round(a.received),
        irrigationPriority: Number(a.priority.toFixed(3)),
        priorityReason: a.reason,
        predictedStressBefore: Number(a.predBefore.toFixed(3)),
        predictedStressAfter: Number(a.predAfter.toFixed(3)),
        isIrrigating: a.received > 15,
      };
    });
    return this.buildSnapshot(controller);
  }

  async stepDay(controller: ControllerId): Promise<SimulationSnapshot> {
    this.day += 1;
    const isRainy = this.rng() < 0.22;
    this.rainfall = isRainy ? 5 + this.rng() * 14 : 0;
    this.tempC = 25 + 5 * Math.sin((this.day / 30) * Math.PI * 2) + (this.rng() - 0.5) * 3;
    const inflow = 5200 + (isRainy ? 1800 : 0) + this.rng() * 900;
    this.reservoir = Math.min(this.reservoirCapacity, Math.max(2400, this.reservoir * 0.45 + inflow * 0.65));

    const stage = stageForDay(this.day);
    // Update demands & weather exposure before allocating
    this.plots = this.plots.map((p) => {
      const stageFactor = stage === 'mid_season' ? 1.25 : stage === 'development' ? 1.05 : 0.78;
      const soilDrain = p.soilType === 'sandy' ? 1.28 : 0.92;
      const demand = Math.round(((p.crop === 'maize' ? 430 : 370) * stageFactor * soilDrain) * (0.9 + this.rng() * 0.2));
      const confDrift = Math.max(0.18, Math.min(0.99, p.sensorConfidence + (this.rng() - 0.5) * 0.08));
      return {
        ...p,
        growthStage: stage,
        waterDemandLiters: Math.max(0, Math.round(demand - this.rainfall * p.areaM2 * 0.35)),
        sensorConfidence: Number(confDrift.toFixed(2)),
        sensorDropout: this.rng() < 0.09 || confDrift < 0.32,
      };
    });

    const dailyBudget = Math.min(this.reservoir, 4800 + this.rng() * 1600);
    const allocs = simulateDemoAllocation(this.plots, controller, this.day, dailyBudget);
    let usedToday = 0;

    this.plots = this.plots.map((p) => {
      const a = allocs[p.plotId];
      usedToday += a.received;
      const etLoss = (p.soilType === 'sandy' ? 9.5 : 6.2) * (stage === 'mid_season' ? 1.2 : 0.95);
      const rainGain = this.rainfall * (p.soilType === 'sandy' ? 1.15 : 1.0);
      const irrGain = (a.received / p.areaM2) * (p.soilType === 'sandy' ? 1.6 : 1.35);
      const nextMoist = Math.max(5, Math.min(98, p.soilMoisture + rainGain + irrGain - etLoss));
      const nextStress = computeStress(nextMoist, p.crop);
      return {
        ...p,
        soilMoisture: Number(nextMoist.toFixed(1)),
        waterReceivedLiters: Math.round(a.received),
        cropStress: Number(nextStress.toFixed(3)),
        irrigationPriority: Number(a.priority.toFixed(3)),
        priorityReason: a.reason,
        predictedStressBefore: Number(a.predBefore.toFixed(3)),
        predictedStressAfter: Number(a.predAfter.toFixed(3)),
        isIrrigating: a.received > 15,
      };
    });

    this.reservoir = Math.max(0, this.reservoir - usedToday);
    this.totalConsumed += usedToday;
    return this.buildSnapshot(controller);
  }

  getComparisonSnapshot(): ControllerComparisonRow[] {
    const budget = Math.min(this.reservoir, 5600);
    return CONTROLLER_OPTIONS.map((opt) => {
      const allocs = simulateDemoAllocation(this.plots, opt.id, this.day, budget);
      const afterStresses = this.plots.map((p) => allocs[p.plotId].predAfter);
      const ratios = this.plots.map((p) =>
        p.waterDemandLiters > 0 ? Math.min(1, allocs[p.plotId].received / p.waterDemandLiters) : 1,
      );
      const used = Object.values(allocs).reduce((s, a) => s + a.received, 0);
      const count = Object.values(allocs).filter((a) => a.received > 15).length;
      return {
        controller: opt.id,
        label: opt.short,
        avgStress: Number((afterStresses.reduce((s, v) => s + v, 0) / afterStresses.length).toFixed(3)),
        maxStress: Number(Math.max(...afterStresses, 0).toFixed(3)),
        fairness: Number(computeJains(ratios).toFixed(3)),
        waterUsedLiters: Math.round(used),
        irrigatedPlots: count,
      };
    });
  }
}
