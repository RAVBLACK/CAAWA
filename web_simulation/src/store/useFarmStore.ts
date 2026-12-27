import { create } from 'zustand';
import { MockSimulationAdapter } from '../services/mockAdapter';
import type {
  CameraMode,
  ControllerComparisonRow,
  ControllerId,
  PlotState,
  SimulationMetrics,
} from '../types/simulation';

const adapter = new MockSimulationAdapter();

interface FarmStore {
  isMockData: boolean;
  isLoading: boolean;
  error: string | null;
  isRunning: boolean;
  speedMs: number;
  controller: ControllerId;
  cameraMode: CameraMode;
  cameraResetSignal: number;
  showCompare: boolean;
  selectedPlotId: string | null;
  metrics: SimulationMetrics;
  plots: PlotState[];
  comparisonRows: ControllerComparisonRow[];

  init: () => Promise<void>;
  stepDay: () => Promise<void>;
  reset: () => Promise<void>;
  setRunning: (running: boolean) => void;
  setSpeedMs: (ms: number) => void;
  setController: (controller: ControllerId) => Promise<void>;
  setCameraMode: (mode: CameraMode) => void;
  triggerCameraReset: () => void;
  toggleCompare: () => void;
  selectPlot: (plotId: string | null) => void;
}

const emptyMetrics: SimulationMetrics = {
  day: 0,
  reservoirLiters: 0,
  reservoirCapacityLiters: 10000,
  totalWaterConsumedLiters: 0,
  dailyWaterSuppliedLiters: 0,
  dailyWaterDemandLiters: 0,
  averageStress: 0,
  maxStress: 0,
  jainsFairness: 1,
  stressedPlotCount: 0,
  irrigatedPlotCount: 0,
  rainfallMm: 0,
  temperatureC: 28,
};

export const useFarmStore = create<FarmStore>((set, get) => ({
  isMockData: true,
  isLoading: true,
  error: null,
  isRunning: false,
  speedMs: 1400,
  controller: 'caawa_opt_balanced',
  cameraMode: 'third_person',
  cameraResetSignal: 0,
  showCompare: false,
  selectedPlotId: 'P01',
  metrics: emptyMetrics,
  plots: [],
  comparisonRows: [],

  init: async () => {
    try {
      set({ isLoading: true, error: null });
      const snap = await adapter.initialize(get().controller, 42);
      set({
        isMockData: snap.isMockData,
        metrics: snap.metrics,
        plots: snap.plots,
        comparisonRows: adapter.getComparisonSnapshot(),
        isLoading: false,
      });
    } catch (err) {
      set({ error: String(err), isLoading: false });
    }
  },

  stepDay: async () => {
    try {
      const snap = await adapter.stepDay(get().controller);
      set({
        metrics: snap.metrics,
        plots: snap.plots,
        comparisonRows: adapter.getComparisonSnapshot(),
      });
    } catch (err) {
      set({ error: String(err), isRunning: false });
    }
  },

  reset: async () => {
    try {
      set({ isRunning: false, error: null });
      const snap = await adapter.reset(get().controller, 42);
      set({
        metrics: snap.metrics,
        plots: snap.plots,
        comparisonRows: adapter.getComparisonSnapshot(),
      });
    } catch (err) {
      set({ error: String(err) });
    }
  },

  setRunning: (running) => set({ isRunning: running }),
  setSpeedMs: (ms) => set({ speedMs: ms }),

  setController: async (controller) => {
    set({ controller });
    const snap = await adapter.recomputeForController(controller);
    set({
      metrics: snap.metrics,
      plots: snap.plots,
      comparisonRows: adapter.getComparisonSnapshot(),
    });
  },

  setCameraMode: (mode) => set({ cameraMode: mode }),
  triggerCameraReset: () =>
    set((s) => ({ cameraResetSignal: s.cameraResetSignal + 1, cameraMode: 'third_person' })),
  toggleCompare: () => set((s) => ({ showCompare: !s.showCompare })),
  selectPlot: (plotId) => set({ selectedPlotId: plotId }),
}));
