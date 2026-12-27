export type CropType = 'wheat' | 'maize' | 'rice' | 'cotton' | 'soybean';
export type SoilType = 'sandy' | 'loamy';
export type GrowthStage = 'initial' | 'development' | 'mid_season' | 'late_season';
export type ScenarioId = 'normal' | 'drought' | 'rainy' | 'mixed';
export type WeatherCondition = 'sunny' | 'cloudy' | 'rain' | 'drought';

export type ControllerId =
  | 'scheduled'
  | 'rc_mbwf'
  | 'greedy_sensor'
  | 'caawa'
  | 'caawa_optimizer'
  | 'caawa_opt_balanced'
  | 'ppo_v3';

export const SCENARIO_OPTIONS: { id: ScenarioId; label: string }[] = [
  { id: 'drought', label: 'Drought' },
  { id: 'normal', label: 'Normal Weather' },
  { id: 'rainy', label: 'Rainy Period' },
  { id: 'mixed', label: 'Mixed Demand' },
];

export const CONTROLLER_OPTIONS: { id: ControllerId; label: string; short: string; description: string }[] = [
  {
    id: 'scheduled',
    label: 'Traditional Scheduled',
    short: 'Traditional',
    description: 'Distributes scheduled irrigation evenly across fields regardless of sensor uncertainty or crop stress.',
  },
  {
    id: 'rc_mbwf',
    label: 'RC-MBWF',
    short: 'RC-MBWF',
    description: 'Allocates water using empirical sensor reliability, probabilistic root-zone moisture, CVaR risk, and fairness floor.',
  },
  {
    id: 'greedy_sensor',
    label: 'Greedy Sensor',
    short: 'Greedy',
    description: 'Prioritizes plots with the largest immediate noisy sensor moisture deficit.',
  },
  {
    id: 'caawa',
    label: 'CAAWA',
    short: 'CAAWA',
    description: 'Confidence-aware weighted priority scoring with temporal moisture estimation.',
  },
  {
    id: 'caawa_optimizer',
    label: 'CAAWA-Optimizer',
    short: 'Optimizer',
    description: 'Receding-horizon marginal-benefit MPC minimizing expected future crop stress.',
  },
  {
    id: 'caawa_opt_balanced',
    label: 'Balanced Optimizer',
    short: 'Balanced',
    description: 'Marginal-benefit MPC with explicit fairness reserve balancing stress and equity.',
  },
  {
    id: 'ppo_v3',
    label: 'PPO v3',
    short: 'PPO v3',
    description: 'Frozen GPU-trained Deep RL policy with fractional softmax water-filling.',
  },
];

export type CameraMode = 'first_person' | 'third_person' | 'free' | 'top_down';

export interface PlotState {
  plotId: string;
  index: number;
  gridRow: number;
  gridCol: number;
  worldX: number;
  worldZ: number;
  areaM2: number;
  crop: CropType;
  physicsCrop?: string;
  soilType: SoilType;
  soilMoisture: number; // 0..100 %
  moistureLabel?: string;
  healthLabel?: string;
  moistureCapacityMm: number;
  waterDemandLiters: number;
  waterReceivedLiters: number;
  growthStage: GrowthStage;
  cropStress: number; // 0..1
  predictedStressBefore: number; // 0..1
  predictedStressAfter: number; // 0..1
  sensorConfidence: number; // 0..1
  sensorDropout: boolean;
  irrigationPriority: number; // 0..1
  priorityReason: string;
  isIrrigating: boolean;
}

export interface SimulationMetrics {
  day: number;
  reservoirLiters: number;
  reservoirCapacityLiters: number;
  totalWaterConsumedLiters: number;
  dailyWaterSuppliedLiters: number;
  dailyWaterDemandLiters: number;
  averageStress: number;
  maxStress: number;
  jainsFairness: number;
  stressedPlotCount: number;
  irrigatedPlotCount: number;
  rainfallMm: number;
  temperatureC: number;
  weatherCondition?: WeatherCondition;
}

export interface SimulationSnapshot {
  isMockData: boolean;
  controller: ControllerId;
  scenario?: ScenarioId;
  displayCropNote?: string;
  metrics: SimulationMetrics;
  plots: PlotState[];
}

export interface ControllerComparisonRow {
  controller: ControllerId;
  label: string;
  avgStress: number;
  maxStress: number;
  fairness: number;
  waterUsedLiters: number;
  irrigatedPlots: number;
}
