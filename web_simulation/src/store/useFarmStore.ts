import { create } from 'zustand';
import { FastApiSimulationAdapter } from '../services/fastApiAdapter';
import { MockSimulationAdapter } from '../services/mockAdapter';
import type {
  CameraMode,
  ControllerId,
  PlotState,
  ScenarioId,
  SimulationMetrics,
} from '../types/simulation';

const liveAdapter = new FastApiSimulationAdapter('http://127.0.0.1:8000');
const mockAdapter = new MockSimulationAdapter();

interface FarmStore {
  useBackend: boolean;
  backendOffline: boolean;
  isMockData: boolean;
  isLoading: boolean;
  error: string | null;
  isRunning: boolean;
  speedMs: number;
  controller: ControllerId;
  scenario: ScenarioId;
  cameraMode: CameraMode;
  cameraResetSignal: number;
  pointerLocked: boolean;
  selectedPlotId: string | null;
  metrics: SimulationMetrics;
  plots: PlotState[];

  init: () => Promise<void>;
  switchDataSource: (useBackend: boolean) => Promise<void>;
  setScenario: (scenario: ScenarioId) => Promise<void>;
  stepDay: () => Promise<void>;
  toggleTraditionalVsRcMbwf: () => Promise<void>;
  reset: () => Promise<void>;
  setRunning: (running: boolean) => void;
  setController: (controller: ControllerId) => Promise<void>;
  setCameraMode: (mode: CameraMode) => void;
  setPointerLocked: (locked: boolean) => void;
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
  weatherCondition: 'sunny',
};

export const useFarmStore = create<FarmStore>((set, get) => ({
  useBackend: true,
  backendOffline: false,
  isMockData: false,
  isLoading: true,
  error: null,
  isRunning: false,
  speedMs: 1800,
  controller: 'scheduled',
  scenario: 'drought',
  cameraMode: 'first_person',
  cameraResetSignal: 0,
  pointerLocked: false,
  selectedPlotId: null, // Clear farm view on load!
  metrics: emptyMetrics,
  plots: [],

  init: async () => {
    const { useBackend, controller, scenario } = get();
    set({ isLoading: true, error: null, backendOffline: false });
    if (useBackend) {
      try {
        const snap = await liveAdapter.initialize(controller, 42, scenario);
        set({
          isMockData: false,
          backendOffline: false,
          metrics: snap.metrics,
          plots: snap.plots,
          isLoading: false,
        });
      } catch {
        set({
          backendOffline: true,
          isMockData: false,
          plots: [],
          error: 'Python backend offline at http://127.0.0.1:8000',
          isLoading: false,
        });
      }
      return;
    }

    const snap = await mockAdapter.initialize(controller, 42);
    set({
      isMockData: true,
      backendOffline: false,
      metrics: snap.metrics,
      plots: snap.plots,
      isLoading: false,
    });
  },

  switchDataSource: async (useBackend) => {
    set({ useBackend, isRunning: false });
    await get().init();
  },

  setScenario: async (scenario) => {
    set({ scenario, isRunning: false, selectedPlotId: null });
    await get().reset();
  },

  stepDay: async () => {
    const { useBackend, controller } = get();
    try {
      const snap = useBackend
        ? await liveAdapter.stepDay(controller)
        : await mockAdapter.stepDay(controller);
      set({
        isMockData: snap.isMockData,
        backendOffline: false,
        error: null,
        metrics: snap.metrics,
        plots: snap.plots,
      });
    } catch {
      set({ isRunning: false, backendOffline: useBackend, error: 'Connection lost to Python backend.' });
    }
  },

  toggleTraditionalVsRcMbwf: async () => {
    const next: ControllerId = get().controller === 'rc_mbwf' ? 'scheduled' : 'rc_mbwf';
    set({ controller: next, isRunning: false });
    const { useBackend, scenario } = get();
    if (useBackend) {
      const snap = await liveAdapter.reset(next, 42, scenario);
      set({ metrics: snap.metrics, plots: snap.plots, error: null });
    } else {
      const snap = await mockAdapter.reset(next, 42);
      set({ metrics: snap.metrics, plots: snap.plots });
    }
  },

  reset: async () => {
    const { useBackend, controller, scenario } = get();
    try {
      set({ isRunning: false, error: null, selectedPlotId: null });
      const snap = useBackend
        ? await liveAdapter.reset(controller, 42, scenario)
        : await mockAdapter.reset(controller, 42);
      set({
        isMockData: snap.isMockData,
        backendOffline: false,
        metrics: snap.metrics,
        plots: snap.plots,
      });
    } catch {
      set({ backendOffline: useBackend, error: 'Python backend offline.' });
    }
  },

  setRunning: (running) => set({ isRunning: running }),

  setController: async (controller) => {
    set({ controller });
    const { useBackend, scenario } = get();
    if (useBackend) {
      const snap = await liveAdapter.reset(controller, 42, scenario);
      set({ metrics: snap.metrics, plots: snap.plots });
    } else {
      const snap = await mockAdapter.recomputeForController(controller);
      set({ metrics: snap.metrics, plots: snap.plots });
    }
  },

  setCameraMode: (mode) => set({ cameraMode: mode }),
  setPointerLocked: (locked) => set({ pointerLocked: locked }),
  selectPlot: (plotId) => set({ selectedPlotId: plotId }),
}));
