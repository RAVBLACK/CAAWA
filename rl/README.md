# Deep Reinforcement Learning Irrigation Controller (PPO + RTX 4060 GPU)

A genuine **PyTorch + CUDA + Gymnasium + Stable-Baselines3 PPO** neural-network controller integrated with the existing 20-plot `SimulationEngine` and `TemporalMoistureEstimator`.

## Architecture
- **Environment:** `rl/env.py` (`SmartIrrigationEnv`) — wraps the existing `SimulationEngine`, tracks observable moisture via `TemporalMoistureEstimator` (**no ground-truth leakage**), and randomizes weather, supply, crop stage, sensor noise, bias, dropouts, and forecast errors each episode.
- **Observation (`224` floats in `[0, 1]`):** 11 features per plot (`est_moisture`, `uncertainty`, `crop`, `soil`, `stage`, `est_stress`, `pred_stress_2d`, `sensor_confidence`, `prev_irrigation`, `demand`, `request`) + 4 global features (`reservoir`, `recent_rain`, `forecast_rain`, `forecast_conf`).
- **Action (`20` floats in `[0, 1]`):** Per-plot fulfillment fraction mapped safely to `[0, request_i]` and scaled if total exceeds available reservoir water.
- **Policy:** `MlpPolicy` (`[256, 256]` actor & critic on **CUDA**), optionally warm-started via **Behavioral Cloning** (`rl/bc_pretrain.py`) from Balanced `CAAWA-Optimizer` demonstrations on **training seeds only** (`1000–1199`).
- **Splits:** Train `1000–1199` | Validation `2000–2019` | Held-Out Test `3000–3049`.

## Exact Windows PowerShell Commands

```powershell
cd D:\Agri\smart_irrigation

# 1. Verify GPU / CUDA availability
.\.venv\Scripts\python.exe -c "from rl.utils import print_gpu_diagnostics; print_gpu_diagnostics()"

# 2. Train PPO on RTX 4060 GPU (with BC warm-start, checkpoints, TensorBoard)
.\.venv\Scripts\python.exe -m rl.train_ppo --timesteps 60000 --bc-episodes 60 --bc-epochs 20 --device cuda

# 3. Resume training from a checkpoint
.\.venv\Scripts\python.exe -m rl.train_ppo --resume models/ppo_irrigation/ppo_irrigation_final.zip --timesteps 40000 --bc-episodes 0 --device cuda

# 4. Monitor training in TensorBoard
.\.venv\Scripts\python.exe -m tensorboard.main --logdir models/ppo_irrigation/tensorboard

# 5. Evaluate trained PPO model against all baselines on HELD-OUT test seeds (3000-3049)
.\.venv\Scripts\python.exe -m rl.evaluate_ppo --num-seeds 20 --device cuda

# 6. Run standalone saved PPO model on a 30-day episode
.\.venv\Scripts\python.exe -m rl.run_ppo_controller --days 30 --seed 3001
```

## Task 12.3 Validation, OOD Robustness & Ablation Study
Full report: [`rl/PPO_V3_ROBUSTNESS_AND_ABLATION_REPORT.md`](PPO_V3_ROBUSTNESS_AND_ABLATION_REPORT.md) (preserves v1, v2, and v3 models untouched).

```powershell
# Phase 2: Statistical audit & 10,000-resample seed-cluster bootstrap
.\.venv\Scripts\python.exe -m rl.audit_ppo_v3_stats

# Phase 3: Final untouched test set (seeds 9000-9049, 450 paired episodes/controller)
.\.venv\Scripts\python.exe -m rl.evaluate_final_9000

# Phase 4: 5-family OOD robustness benchmark (seeds 7000-7019)
.\.venv\Scripts\python.exe -m rl.evaluate_ood_robustness

# Phase 5: 7-variant controlled ablation study on RTX 4060 GPU (dev seeds 3000-3014)
.\.venv\Scripts\python.exe -m rl.run_ppo_v3_ablations
```

## Task 13: Real-Data Integration & Standalone RC-MBWF
Full report: [`rl/RC_MBWF_FINAL_RESEARCH_REPORT.md`](RC_MBWF_FINAL_RESEARCH_REPORT.md) | Literature audit: [`rl/RC_MBWF_LITERATURE_AND_NOVELTY_AUDIT.md`](RC_MBWF_LITERATURE_AND_NOVELTY_AUDIT.md) | Method spec: [`rl/RC_MBWF_METHOD.md`](RC_MBWF_METHOD.md).

```powershell
# Download & process authentic Berambadi (Zenodo 22115379) + Open-Meteo FAO-56 ET0
.\.venv\Scripts\python.exe -m data_pipeline.fetch_datasets
.\.venv\Scripts\python.exe -m data_pipeline.process_berambadi

# Real-data validation (2023-2024 val & 2025 H1 temporal test)
.\.venv\Scripts\python.exe -m rl.evaluate_real_data_berambadi

# RC-MBWF final benchmark (seeds 12000-12029), OOD (13000-13019) & ablations (11000-11014)
.\.venv\Scripts\python.exe -m rl.evaluate_rc_mbwf
```

## CPU vs. GPU Note
- **GPU (`cuda`):** Runs all PyTorch PPO actor/critic forward & backward passes, minibatch updates, and behavioral cloning.
- **CPU:** Runs the lightweight Python `SimulationEngine` environment steps. Because each episode is 20 plots, GPU utilization will be modest and bursty during PPO update phases — this is expected and healthy for tabular RL.

## Troubleshooting
- **`CUDA is NOT available`:** Ensure PyTorch was installed with CUDA (`--index-url https://download.pytorch.org/whl/cu128`) and an NVIDIA driver is active (`nvidia-smi`).
- **`pip.exe` blocked by Application Control:** Always invoke `.\.venv\Scripts\python.exe -m pip install ...`.
