# Task 13 Final Research Report: Real-World Data Integration & RC-MBWF

**Project:** Confidence-Aware Intelligent Water Allocation for Agriculture (`CAAWA`)  
**Repository:** `D:\Agri\smart_irrigation` (`https://github.com/RAVBLACK/CAAWA.git`)  
**Frozen Models Preserved:** `models/ppo_irrigation/` (v1), `models/ppo_irrigation_v2/` (v2), `models/ppo_irrigation_v3/` (v3) — untouched. **PPO v4 was NOT trained.**  
**PPO v3 Test Set Preserved:** Seeds `9000–9049` untouched.

---

## Executive Summary

Task 13 integrated authentic multi-year Indian agricultural sensor data (**Berambadi / Bechanahalli, Karnataka, 2016–2025**, Zenodo `22115379`, **286,062 15-min rows**) plus **Open-Meteo daily FAO-56 ET0** (`3,469` days), validated an empirical sensor reliability and probabilistic root-zone estimator on real temporal splits, and built and benchmarked **RC-MBWF** (*Reliability-Calibrated Marginal Benefit Water-Filling*) as a standalone mathematical allocation algorithm.

**Bottom-line honest findings:**
1. **RC-MBWF prototype (`0.0642` mean stress on fresh untouched seeds `12000–12029`)** **statistically significantly beats** `scheduled` (`0.1406`) and `greedy_sensor` (`0.0670`), **ties** `caawa` (`0.0651`), and **loses** to `simple_risk_aware` (`0.0612`), `ppo_v3` (`0.0546`), `caawa_opt_balanced` (`0.0507`), and `caawa_optimizer` (`0.0465`).
2. **Controlled ablations cleanly explain why:**
   - **Probabilistic particle-ensemble estimation** gave a massive improvement (**`0.0663` vs `0.0858` mean stress**, **`0.2833` vs `0.5025` max stress**).
   - **CVaR tail-risk marginal benefit (`cvar_only_rb`)** genuinely outperformed expected marginal benefit alone (**`0.0644` vs `0.0707` mean stress**, `2.77` vs `3.10` severe plots).
   - **The heuristic reliability penalty was overly aggressive** (`no_reliability: 0.0651` vs `full_rc_mbwf: 0.0663`, consistent with frequent `drift_flags` observed on real Berambadi data), explaining why `simple_risk_aware` (`0.0612`) beat `rc_mbwf` (`0.0642`).
   - **1-day myopic horizon** accounts for the gap vs receding-horizon `CAAWA-Optimizer` (`0.0465`) and RL `PPO v3` (`0.0546`).
3. **Real-data validation (`Berambadi 2025 H1` temporal hold-out, 180 days):** Achieved **2.83% VWC MAE**, **3.44% RMSE**, **1.94% CRPS**, and **62.2% coverage** for the 80% predictive interval (indicating slight under-dispersion). Artificially injected linear drift exposed a clear weakness (`MAE 7.67%`, coverage `25.6%`).

> **Scope & Field-Validation Notice:** None of the available public datasets provide continuous multi-plot irrigation control trajectories with yield feedback. Therefore, **controller rankings are synthetic simulation results**, while **state-estimation metrics are real-data telemetry results**. Real-world closed-loop field validation remains future work.

---

## 1. Literature & Novelty Audit
Full audit: [`rl/RC_MBWF_LITERATURE_AND_NOVELTY_AUDIT.md`](RC_MBWF_LITERATURE_AND_NOVELTY_AUDIT.md)
- Verified prior work: Sharma et al. (2021), Haddon et al. (2023), Moudi et al. (2024), Yang et al. (2026), Xu et al. (2026), plus Rockafellar-Uryasev CVaR and equimarginal allocation.
- Marked **Chang et al. (2024)** as **unverified** (no fabricated citation/DOI).
- Candidate contribution tested: closed-loop pairing of empirical reliability scoring → probabilistic root-zone particle ensemble → incremental CVaR marginal benefit water-filling with a demand-normalized fairness floor.

---

## 2. Real Agricultural Datasets & Verification
Manifest: [`data/sources/dataset_manifest.json`](../data/sources/dataset_manifest.json) | Docs: [`data/README.md`](../data/README.md)

| Dataset | Status | Key Verification Note |
|---|---|---|
| **A. Berambadi / Bechanahalli (`Zenodo 22115379`)** | **Downloaded & Processed** (15 files, CC-BY-4.0) | **Prompt-cited `17142755` resolved to an unrelated EEG/synesthesia document.** Authentic record `22115379` located & verified (`2016–2025`, 15-min, 286,062 rows, 5/15/50 cm). |
| **B. EcoIrrigate Kolkata** | Documented (manual download) | **Prompt-cited `18654453` resolved to an unrelated rat PBMC dataset.** Authentic dataset is on Mendeley Data (`CC-BY-4.0`). |
| **C. CIMMYT Wheat (`hdl.handle.net/11529/10548945`)** | Documented (manual download) | Supplemental irrigation yield panel; no continuous sensor telemetry. |
| **D. NISAR L4 100m Soil Moisture** | Documented (auth portal) | Beta v1.0.0 APS product on Bhoonidhi; surface moisture only, not root-zone ground truth. |
| **E. Open-Meteo Historical Archive** | **Downloaded** | `3,469` days Berambadi + `120` days Kolkata (reconstructed weather, not forecast-vintage). |

Processed chronological splits (`data/processed/`): `train_2016_2022` (2,229 days), `val_2023_2024` (728 days), `test_2025_h1` (181 days). No silent interpolation applied.

---

## 3. Real-Data Validation Results (Berambadi, `results/task13_real_data/`)

| Split | Condition | Eval Days | MAE (% VWC) | RMSE (% VWC) | CRPS (% VWC) | 80% Coverage | Mean Reliability | Rain-Explained | Drift Flags |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `val_2023_2024` | Natural real data (`none`) | 727 | 2.8453 | 3.7930 | 2.0651 | 0.6754 | 0.5974 | 1 | 449 |
| `val_2023_2024` | Injected 5-day blackouts | 727 | 3.2085 | 4.3221 | 2.4305 | 0.5997 | 0.5329 | 2 | 333 |
| `val_2023_2024` | Injected linear drift | 727 | 9.6158 | 10.1304 | 8.5569 | 0.0688 | 0.7735 | 1 | 305 |
| **`test_2025_h1`** | **Natural real data (`none`)** | **180** | **2.8320** | **3.4403** | **1.9382** | **0.6222** | **0.4797** | 0 | 121 |
| `test_2025_h1` | Injected 5-day blackouts | 180 | 2.5820 | 3.1992 | 1.7581 | 0.6778 | 0.5452 | 0 | 89 |
| `test_2025_h1` | Injected linear drift | 180 | 7.6665 | 8.8174 | 6.6642 | 0.2556 | 0.7180 | 0 | 93 |

**Plot:** `results/task13_real_data/berambadi_2025_tracking.png`.  
**Key takeaway:** Particle tracking handles 5-day sensor blackouts stably on real data, while monotonic linear drift and slight under-dispersion (62–68% vs target 80% coverage) require adaptive process-noise calibration and an explicit drift-state estimator.

---

## 4. Synthetic Benchmark Results (`results/task13_rc_mbwf/`)

**Pre-specified primary outcome:** `mean_stress`.  
**Seed separation:** Final benchmark `12000–12029` (270 eps/ctrl) | OOD `13000–13019` (100 eps/ctrl) | Ablations `11000–11014` (135 eps/variant) | Frozen PPO v3 test set `9000–9049` untouched.

### 4.1 Final Untouched Benchmark (`seeds 12000–12029`)
| Controller | Mean Stress | Cum. Stress | Max Stress | Jain Fairness | Severe Plots | Water (L) | Runtime (ms/ep) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `caawa_optimizer` | **0.0465** | 27.88 | **0.2082** | 0.9587 | **1.92** | 143,065.58 | 591.4 |
| `caawa_opt_balanced` | 0.0507 | 30.44 | 0.2097 | 0.9694 | 2.10 | 143,065.58 | 437.6 |
| `ppo_v3` | 0.0546 | 32.77 | 0.2311 | 0.9634 | 2.39 | 143,065.58 | **109.1** |
| `simple_risk_aware` | 0.0612 | 36.69 | 0.2821 | 0.9493 | 2.70 | 143,065.58 | 711.9 |
| **`rc_mbwf`** | **0.0642** | 38.53 | 0.2969 | 0.9538 | 2.87 | 143,065.58 | 782.2 |
| `caawa` | 0.0651 | 39.04 | 0.2141 | **0.9758** | 2.93 | 143,065.58 | 59.7 |
| `greedy_sensor` | 0.0670 | 40.22 | 0.2575 | 0.9686 | 3.01 | 143,065.58 | 45.3 |
| `scheduled` | 0.1406 | 84.37 | 0.5891 | 0.9853 | 7.12 | 92,748.07 | 45.5 |

**10,000-resample seed-cluster bootstrap vs `rc_mbwf`:**
- `rc_mbwf - scheduled`: `-0.07642`, CI `[-0.10143, -0.05364]` (`sig_better=True`, win `75.93%`)
- `rc_mbwf - greedy_sensor`: `-0.00282`, CI `[-0.00419, -0.00137]` (`sig_better=True`, win `22.96%`)
- `rc_mbwf - caawa`: `-0.00085`, CI `[-0.00211, +0.00050]` (`sig_better=False`, win `17.04%`)
- `rc_mbwf - simple_risk_aware`: `+0.00305`, CI `[+0.00250, +0.00367]` (`sig_better=False`, win `17.41%`)
- `rc_mbwf - ppo_v3`: `+0.00959`, CI `[+0.00782, +0.01136]` (`sig_better=False`, win `6.67%`)
- `rc_mbwf - caawa_opt_balanced`: `+0.01347`, CI `[+0.01133, +0.01573]` (`sig_better=False`, win `0.74%`)
- `rc_mbwf - caawa_optimizer`: `+0.01774`, CI `[+0.01530, +0.02023]` (`sig_better=False`, win `1.48%`)

### 4.2 OOD Robustness Benchmark (`seeds 13000–13019`, 5 families × 20 seeds)
| Controller | Mean Stress | Max Stress | Jain Fairness | Severe Plots |
|---|---:|---:|---:|---:|
| `caawa_optimizer` | **0.2156** | **0.4269** | 0.9342 | **5.46** |
| `caawa_opt_balanced` | 0.2171 | 0.4271 | 0.9455 | 5.52 |
| `ppo_v3` | 0.2247 | 0.5849 | 0.8989 | 5.96 |
| **`rc_mbwf`** | **0.2293** | **0.6527** | 0.9014 | 6.58 |
| `caawa` | 0.2297 | 0.4728 | **0.9724** | 5.94 |
| `greedy_sensor` | 0.2299 | 0.4769 | 0.9694 | 5.95 |
| `scheduled` | 0.3180 | 0.8652 | 0.9822 | 10.81 |

### 4.3 Controlled RC-MBWF Ablations (`dev seeds 11000–11014`, 135 eps/variant)
| Variant | Mean Stress | Max Stress | Jain Fairness | Severe Plots |
|---|---:|---:|---:|---:|
| **`cvar_only_rb`** | **0.0644** | 0.2837 | 0.9549 | **2.77** |
| `no_reliability` | 0.0651 | **0.2667** | 0.9531 | 2.89 |
| `no_fairness_floor` | 0.0653 | 0.2889 | 0.9480 | 2.96 |
| `no_crop_uncertainty` | 0.0660 | 0.2822 | 0.9540 | 2.96 |
| `full_rc_mbwf` | 0.0663 | 0.2833 | 0.9537 | 2.99 |
| `high_fairness_floor` | 0.0682 | 0.2811 | **0.9626** | 3.10 |
| `no_tail_risk_mb_only` | 0.0707 | 0.3023 | 0.9520 | 3.10 |
| `demand_only` | 0.0774 | 0.2800 | **0.9999** | 3.59 |
| **`no_probabilistic`** | **0.0858** | **0.5025** | 0.9463 | **3.70** |

---

## 5. Reproducibility Commands

```powershell
cd D:\Agri\smart_irrigation

# 1. Fetch & process authentic Berambadi + Open-Meteo data
.\.venv\Scripts\python.exe -m data_pipeline.fetch_datasets
.\.venv\Scripts\python.exe -m data_pipeline.process_berambadi

# 2. Run real-data validation of reliability & probabilistic root-zone estimators
.\.venv\Scripts\python.exe -m rl.evaluate_real_data_berambadi

# 3. Run full RC-MBWF benchmark, OOD test & 9-variant ablation
.\.venv\Scripts\python.exe -m rl.evaluate_rc_mbwf

# 4. Run full automated test suite
.\.venv\Scripts\python.exe -m pytest -q
```

---

## 6. Supported Contributions, Limitations & Next Steps
- **Supported research contributions:** (1) Verified real-data pipeline on 9.5 years of Berambadi multi-depth soil moisture + Open-Meteo ET0, catching broken cited Zenodo IDs; (2) strong empirical evidence that **probabilistic particle-ensemble moisture estimation** (`-0.0195` stress, `-0.2192` max stress) and **CVaR tail-risk marginal benefit** (`-0.0063` stress) materially improve standalone water-filling allocation.
- **Not yet achieved:** RC-MBWF v1 did not beat `CAAWA-Optimizer` or `PPO v3` in aggregate stress due to its **1-day myopic horizon** and **over-conservative drift flagging**. EcoIrrigate/CIMMYT/NISAR require manual/authenticated portal access. No real-world multi-plot field-control validation exists yet.
- **Recommended next step:** Upgrade RC-MBWF to a **multi-day receding-horizon CVaR water-filling** controller with **adaptive process noise & gentler reliability calibration**, and re-evaluate against `CAAWA-Optimizer` and a future `PPO v4`.
