import { create } from 'zustand';
import { FastApiSimulationAdapter } from '../services/fastApiAdapter';
import { MockSimulationAdapter } from '../services/mockAdapter';
import type {
  CameraMode,
  ControllerComparisonRow,
  ControllerId,
  PlotState,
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
  cameraMode: CameraMode;
  cameraResetSignal: number;
  pointerLocked: boolean;
  showCompare: boolean;
  showOverview: boolean;
  selectedPlotId: string | null;
  metrics: SimulationMetrics;
  plots: PlotState[];
  comparisonRows: ControllerComparisonRow[];

  init: () => Promise<void>;
  switchDataSource: (useBackend: boolean) => Promise<void>;
  stepDay: () => Promise<void>;
  runIrrigation: () => Promise<void>;
  reset: () => Promise<void>;
  setRunning: (running: boolean) => void;
  setSpeedMs: (ms: number) => void;
  setController: (controller: ControllerId) => Promise<void>;
  setCameraMode: (mode: CameraMode) => void;
  setPointerLocked: (locked: boolean) => void;
  triggerCameraReset: () => void;
  toggleCompare: () => void;
  toggleOverview: () => void;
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
  useBackend: true,
  backendOffline: false,
  isMockData: false,
  isLoading: true,
  error: null,
  isRunning: false,
  speedMs: 1600,
  controller: 'rc_mbwf',
  cameraMode: 'first_person',
  cameraResetSignal: 0,
  pointerLocked: false,
  showCompare: false,
  showOverview: false,
  selectedPlotId: 'P01',
  metrics: emptyMetrics,
  plots: [],
  comparisonRows: [],

  init: async () => {
    const { useBackend, controller } = get();
    set({ isLoading: true, error: null, backendOffline: false });
    if (useBackend) {
      try {
        const snap = await liveAdapter.initialize(controller, 42);
        set({
          isMockData: false,
          backendOffline: false,
          metrics: snap.metrics,
          plots: snap.plots,
          comparisonRows: [],
          isLoading: false,
        });
      } catch (err) {
        // NEVER silently fall back to mock data!
        set({
          backendOffline: true,
          isMockData: false,
          plots: [],
          error: `Python backend unavailable at http://127.0.0.1:8000 (${String(err)}). Start api.server or explicitly switch to Demo Mode.`,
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
      comparisonRows: mockAdapter.getComparisonSnapshot(),
      isLoading: false,
    });
  },

  switchDataSource: async (useBackend) => {
    set({ useBackend, isRunning: false });
    await get().init();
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
        comparisonRows: useBackend ? [] : mockAdapter.getComparisonSnapshot(),
      });
    } catch (err) {
      set({ error: String(err), isRunning: false, backendOffline: useBackend });
    }
  },

  runIrrigation: async () => {
    const { useBackend, controller } = get();
    try {
      const snap = useBackend
        ? await liveAdapter.irrigate(controller)
        : await mockAdapter.recomputeForController(controller);
      set({
        isMockData: snap.isMockData,
        backendOffline: false,
        error: null,
        metrics: snap.metrics,
        plots: snap.plots,
      });
    } catch (err) {
      set({ error: String(err), backendOffline: useBackend });
    }
  },

  reset: async () => {
    const { useBackend, controller } = get();
    try {
      set({ isRunning: false, error: null });
      const snap = useBackend
        ? await liveAdapter.reset(controller, 42)
        : await mockAdapter.reset(controller, 42);
      set({
        isMockData: snap.isMockData,
        backendOffline: false,
        metrics: snap.metrics,
        plots: snap.plots,
        comparisonRows: useBackend ? [] : mockAdapter.getComparisonSnapshot(),
      });
    } catch (err) {
      set({ error: String(err), backendOffline: useBackend });
    }
  },

  setRunning: (running) => set({ isRunning: running }),
  setSpeedMs: (ms) => set({ speedMs: ms }),

  setController: async (controller) => {
    set({ controller });
    const { useBackend } = get();
    try {
      const snap = useBackend
        ? await liveAdapter.recomputeForController(controller)
        : await mockAdapter.recomputeForController(controller);
      set({
        metrics: snap.metrics,
        plots: snap.plots,
        comparisonRows: useBackend ? [] : mockAdapter.getComparisonSnapshot(),
      });
    } catch (err) {
      set({ error: String(err), backendOffline: useBackend });
    }
  },

  setCameraMode: (mode) => set({ cameraMode: mode }),
  setPointerLocked: (locked) => set({ pointerLocked: locked }),
  triggerCameraReset: () =>
    set((s) => ({ cameraResetSignal: s.cameraResetSignal + 1, cameraMode: 'first_person' })),
  toggleCompare: () => set((s) => ({ showCompare: !s.showCompare })),
  toggleOverview: () => set((s) => ({ showOverview: !s.showOverview })),
  selectPlot: (plotId) => set({ selectedPlotId: plotId }),
}));
