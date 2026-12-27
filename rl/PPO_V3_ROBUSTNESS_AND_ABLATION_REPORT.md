# Task 12.3: PPO v3 Research-Grade Validation, Robustness Testing & Ablation Report

**Project:** Confidence-Aware Intelligent Water Allocation for Agriculture (`CAAWA`)  
**Frozen Models Preserved:** `models/ppo_irrigation/` (v1), `models/ppo_irrigation_v2/` (v2), `models/ppo_irrigation_v3/` (v3)  
**Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8,187.5 MiB VRAM, CUDA 12.8, PyTorch `2.11.0+cu128`)

---

## Executive Summary

Task 12.3 independently audited, stress-tested, and ablated the frozen `PPO v3` (`fractional_softmax`) controller without modifying `PPO v1`, `v2`, `v3`, or Tasks 1–9 algorithms/benchmarks. Key conclusions:

1. **Implementation integrity verified (61/61 tests passing):** Automated tests confirm `fractional_softmax` satisfies nonnegativity, per-plot demand caps, reservoir conservation, numerical stability under extreme/`NaN`/`±inf` logits, and zero hidden calls to `CAAWAOptimizerStrategy` during inference.
2. **Untouched final test set (`seeds 9000–9049`, 450 paired episodes/controller):** `PPO v3` achieves **0.0543** mean stress and **0.9583** Jain fairness, **statistically significantly outperforming** `ppo_v1`, `ppo_v2`, `scheduled`, `greedy_sensor`, and `caawa` under 10,000-resample **seed-cluster bootstrap**, while still trailing `caawa_opt_balanced` (`0.0498`) and `caawa_optimizer` (`0.0462`).
3. **Win-rate paradox explained:** Against `caawa`, `PPO v3` has a negative mean stress diff (`-0.01204` dev / `-0.01016` final) despite only `26.11%` / `25.33%` episode win rates because it wins **20/20** seeds in Scenario **E** (low rain / high demand) with a massive `-0.1029` mean improvement, while milder scenarios are predominantly ties.
4. **OOD robustness exposes real weaknesses:** Across 5 harsh OOD families (`7000–7019`), `PPO v3` still beats `caawa`, `greedy_sensor`, and `scheduled` overall (`0.2143` vs `0.2219` / `0.2219` / `0.3096`), **but** this gain comes from extreme scarcity (`OOD-A`, where fairness drops to `0.6576`) and delivery faults (`OOD-D`). It **loses** to `caawa`, `greedy_sensor`, and both optimizers under sensor drift/blackouts (`OOD-B`), severe forecast errors (`OOD-C`), and heterogeneous farm shifts (`OOD-E`).
5. **Ablations pinpoint what actually drives PPO v3:** **BC warm-start** (`-0.0184` stress vs `no_bc`) and **`fractional_softmax` water-filling** (`-0.0084` stress, `-0.1234` max stress, `+0.0615` fairness vs `priority_ranking`) dominate performance. **Confidence observations** protect tail plot stress (`+0.0339` max stress when ablated). **Balanced `CAAWA-Optimizer`** is a cleaner BC teacher (`MSE 0.499` vs `0.735`).

> **Scope note:** All results are from synthetic simulations (`SimulationEngine`). They demonstrate algorithmic behavior under controlled assumptions and do **not** constitute real-world agronomic field validation.

---

## 1. Phase 1: Implementation & Invariant Audit

### Automated Tests (`tests/test_rl.py`)
Added two dedicated audit tests and ran the full suite (`.\.venv\Scripts\python.exe -m pytest -q`): **61 passed in 8.32s**.
- `test_fractional_softmax_extreme_logits_and_conservation`: verifies extreme logits (`1000`, `-1000`, `NaN`, `+inf`, `-inf`), zero/partial/surplus budgets, `0 ≤ alloc_i ≤ request_i`, and exact water conservation (`sum(alloc) == min(avail, sum(request))` within tolerance).
- `test_saved_models_load_and_no_expert_called_during_inference`: monkeypatches `CAAWAOptimizerStrategy.allocate` to raise if invoked, confirming saved PPO models run purely via neural-network forward passes.

### Reward Comparability Note (v2 vs. v3)
`PPO v2` and `PPO v3` were trained with **different** `RewardConfig` weights (`v2: w_max=0.80, w_severe=0.60, w_fairness=0.20` vs `v3: w_max=1.25, w_severe=0.80, w_fairness=0.55`). Therefore, raw validation rewards are **not** directly comparable across v2 and v3; all cross-version comparisons use physical metrics (`mean_stress`, `max_plot_stress`, `jains_fairness`, `severe_stress_plots`).

---

## 2. Phase 2: Statistical Audit & Win-Rate Paradox

Script: `rl/audit_ppo_v3_stats.py`  
Source: `results/ppo_v3_evaluation/ppo_v3_individual.csv` (20 seeds `3000–3019` × 9 scenarios = 180 episodes)  
Method: **10,000-resample paired seed-cluster bootstrap** (keeping all 9 scenarios per seed together to respect within-seed correlation).

| Comparison | Mean Diff | Median Diff | 95% Cluster CI | Sig. Better | Win % | Meaningful Win % (`<-0.005`) | Meaningful Loss % (`>+0.005`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ppo_v3 - ppo_v1` | `-0.02048` | `0.00000` | `[-0.03078, -0.01205]` | Yes | 48.33% | 36.11% | 1.11% |
| `ppo_v3 - ppo_v2` | `-0.01266` | `-0.00225` | `[-0.01713, -0.00822]` | Yes | 68.33% | 40.56% | 9.44% |
| `ppo_v3 - scheduled` | `-0.08695` | `-0.03437` | `[-0.12451, -0.05530]` | Yes | 79.44% | 63.33% | 0.00% |
| `ppo_v3 - greedy_sensor` | `-0.01418` | `0.00000` | `[-0.01689, -0.01198]` | Yes | 37.78% | 20.56% | 5.00% |
| `ppo_v3 - caawa` | `-0.01204` | `0.00000` | `[-0.01365, -0.01064]` | Yes | **26.11%** | 14.44% | 7.78% |
| `ppo_v3 - caawa_opt_balanced` | `+0.00307` | `0.00000` | `[+0.00186, +0.00432]` | No | 6.67% | 2.78% | 17.22% |
| `ppo_v3 - caawa_optimizer` | `+0.00695` | `0.00000` | `[+0.00559, +0.00844]` | No | 5.56% | 1.11% | 17.78% |

### Per-Scenario Breakdown: `ppo_v3` vs `caawa`
| Scenario | Mean Diff | Median Diff | Best Win | Worst Loss | Wins | Losses | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (Normal) | `+0.00013` | `0.00000` | `-0.00230` | `+0.00539` | 2 | 3 | 15 |
| B (Severe Shortage) | `-0.00825` | `+0.00033` | `-0.08038` | `+0.03281` | 5 | 11 | 4 |
| C (Moderate Shortage) | `+0.00277` | `0.00000` | `-0.00010` | `+0.02498` | 2 | 8 | 10 |
| D (High Rainfall) | `0.00000` | `0.00000` | `0.00000` | `0.00000` | 0 | 0 | 20 |
| **E (Low Rain / High Demand)** | **`-0.10289`** | **`-0.09471`** | **`-0.14668`** | **`-0.08126`** | **20** | **0** | **0** |
| F (High Sensor Reliability) | `+0.00115` | `0.00000` | `0.00000` | `+0.01403` | 0 | 4 | 16 |
| G (Low Sensor Reliability) | `-0.00092` | `0.00000` | `-0.02347` | `+0.00982` | 9 | 2 | 9 |
| H (Frequent Sensor Failures) | `-0.00042` | `0.00000` | `-0.00704` | `+0.00629` | 8 | 2 | 10 |
| I (Unreliable Forecast) | `+0.00007` | `0.00000` | `-0.00059` | `+0.00202` | 1 | 1 | 18 |

**Explanation:** The `26.11%` episode win rate is mathematically consistent with `-0.01204` mean difference because `PPO v3` dominates Scenario **E** (`20/20` wins, `-0.1029` mean diff) and outperforms under noisy/failing sensors (**G**, **H**), while easy scenarios (**A**, **D**, **F**, **I**) are dominated by exact ties.

---

## 3. Phase 3: Final Untouched Test Set (`seeds 9000–9049`)

Script: `rl/evaluate_final_9000.py` | Manifest: `results/task12_3_validation/final_9000/final_seed_manifest.json`  
**50 never-before-used seeds × 9 scenarios = 450 paired episodes per controller** (3,600 total episodes; zero tuning performed on `9000–9049`).

| Controller | Mean Stress | Cum. Stress | Max Plot Stress | Water (L) | Unmet (L) | Jain Fairness | Severe Plots | Max Consec Severe Days |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `caawa_optimizer` | 0.0462 | 27.7150 | 0.2207 | 144,217.29 | 57,013.01 | 0.9469 | 2.0067 | 2.3711 |
| `caawa_opt_balanced` | 0.0498 | 29.8839 | 0.2161 | 144,217.29 | 57,013.01 | 0.9599 | 2.1356 | 2.2133 |
| **`ppo_v3`** | **0.0543** | **32.5597** | **0.2414** | **144,217.29** | **57,013.01** | **0.9583** | **2.3867** | **2.4244** |
| `caawa` | 0.0644 | 38.6535 | 0.2209 | 144,217.29 | 57,013.01 | 0.9748 | 2.9511 | 2.0867 |
| `greedy_sensor` | 0.0662 | 39.7157 | 0.2594 | 144,217.29 | 57,013.01 | 0.9674 | 3.0178 | 2.2889 |
| `ppo_v2` | 0.0664 | 39.8107 | 0.6031 | 144,217.29 | 57,013.01 | 0.9078 | 3.0333 | 6.2622 |
| `ppo_v1` | 0.0697 | 41.8133 | 0.3740 | 129,946.24 | 71,284.07 | 0.9416 | 3.4311 | 3.2378 |
| `scheduled` | 0.1252 | 75.1055 | 0.6208 | 94,119.70 | 107,110.60 | 0.9863 | 6.6711 | 5.1644 |

**Seed-cluster bootstrap (10,000 resamples):**
- `ppo_v3 - ppo_v1`: `-0.01542`, 95% CI `[-0.01952, -0.01185]` (`sig_better=True`, win `54.44%`)
- `ppo_v3 - ppo_v2`: `-0.01208`, 95% CI `[-0.01460, -0.00957]` (`sig_better=True`, win `69.78%`)
- `ppo_v3 - scheduled`: `-0.07091`, 95% CI `[-0.08612, -0.05684]` (`sig_better=True`, win `83.78%`)
- `ppo_v3 - greedy_sensor`: `-0.01193`, 95% CI `[-0.01288, -0.01104]` (`sig_better=True`, win `38.89%`)
- `ppo_v3 - caawa`: `-0.01016`, 95% CI `[-0.01092, -0.00940]` (`sig_better=True`, win `25.33%`)
- `ppo_v3 - caawa_opt_balanced`: `+0.00446`, 95% CI `[+0.00373, +0.00524]` (`sig_better=False`, win `4.67%`)
- `ppo_v3 - caawa_optimizer`: `+0.00807`, 95% CI `[+0.00731, +0.00888]` (`sig_better=False`, win `6.44%`)

Artifact: `results/task12_3_validation/final_9000/final_9000_comparison.png`

---

## 4. Phase 4: Out-of-Distribution (OOD) Robustness Benchmark

Script: `rl/evaluate_ood_robustness.py` | Seeds: `7000–7019` (20 fresh OOD seeds × 5 families = 100 episodes/controller).

### Overall OOD Results
| Controller | Mean Stress | Max Plot Stress | Jain Fairness | Severe Plots | Water Supplied (L) |
|---|---:|---:|---:|---:|---:|
| `caawa_optimizer` | 0.2065 | 0.4316 | 0.9373 | 5.33 | 141,695.81 |
| `caawa_opt_balanced` | 0.2085 | 0.4161 | 0.9477 | 5.40 | 141,675.41 |
| **`ppo_v3`** | **0.2143** | **0.5342** | **0.9034** | **5.83** | 141,786.82 |
| `caawa` | 0.2219 | 0.4660 | 0.9746 | 5.86 | 141,570.34 |
| `greedy_sensor` | 0.2219 | 0.4612 | 0.9692 | 5.93 | 141,509.66 |
| `scheduled` | 0.3096 | 0.8336 | 0.9862 | 10.31 | 97,290.03 |

### Per-Family OOD Stress (`PPO v3` vs Baselines)
| Family | `caawa_optimizer` | `caawa_opt_balanced` | `ppo_v3` | `caawa` | `greedy_sensor` | `ppo_v3` Fairness | Outcome |
|---|---:|---:|---:|---:|---:|---:|---|
| **OOD-A** Prolonged Heat & Drought | 0.9204 | 0.9296 | 0.9324 | 0.9745 | 0.9746 | **0.6576** | Beats `caawa`/greedy on stress, **severe fairness collapse** |
| **OOD-B** Sensor Drift & Blackouts | 0.0114 | 0.0096 | **0.0163** | 0.0122 | 0.0133 | 0.9604 | **Loses** to all practical controllers |
| **OOD-C** Severe Forecast Errors | 0.0068 | 0.0069 | **0.0152** | 0.0122 | 0.0109 | 0.9813 | **Loses** to all practical controllers (max `0.3731`) |
| **OOD-D** Delivery Shortfall & Delay | 0.0938 | 0.0961 | 0.1026 | 0.1106 | 0.1101 | 0.9259 | Beats `caawa`/greedy, trails optimizers |
| **OOD-E** Heterogeneous Farm Shift | 0.0000 | 0.0000 | **0.0049** | 0.00003 | 0.0009 | 0.9920 | **Loses** to all practical controllers (max `0.2340`) |

Artifact: `results/task12_3_validation/ood_robustness/ood_robustness_comparison.png`

---

## 5. Phase 5: Controlled Ablation Study

Script: `rl/run_ppo_v3_ablations.py` | Checkpoints: `models/ppo_ablations/` (isolated from `ppo_irrigation_v3`)  
Setup: 7 variants, fixed `25,000` PPO timesteps on RTX 4060 CUDA, evaluated on **dev seeds `3000–3014`** × 9 scenarios = 135 paired episodes (never `9000–9049`).

| Variant | Mean Stress | Max Plot Stress | Jain Fairness | Severe Plots | BC Final MSE | Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| **`bc_balanced_teacher`** | **0.0530** | 0.2360 | 0.9487 | 2.33 | **0.4987** | 141.2 |
| `full_v3_ref` | 0.0532 | 0.2295 | 0.9400 | **2.27** | 0.7350 | 152.0 |
| `no_fairness_reward` | 0.0536 | 0.2402 | **0.9563** | 2.33 | 0.7336 | 325.6 |
| `no_max_severe_reward` | 0.0536 | **0.2270** | 0.9510 | 2.32 | 0.7388 | 190.3 |
| `no_sensor_conf_obs` | 0.0547 | **0.2634** | 0.9360 | 2.36 | 0.7523 | 154.3 |
| `priority_ranking_action` | **0.0616** | **0.3528** | **0.8785** | 2.67 | 1.1626 | 305.5 |
| `no_bc` | **0.0716** | **0.3833** | 0.9918 | 3.24 | none | 124.6 |

### Component Impact Summary
1. **BC warm-start (critical):** Removing BC degrades mean stress by `+0.0184 (+34.5%)` and max stress by `+0.1538` within 25k steps.
2. **`fractional_softmax` water-filling (critical):** Replacing it with `priority_ranking` degrades mean stress by `+0.0084 (+15.8%)`, max stress by `+0.1234 (+53.8%)`, and drops fairness from `0.9400` to `0.8785`.
3. **Sensor/forecast confidence observations (tail-protection):** Masking confidence raises max plot stress from `0.2295` to `0.2634` (`+0.0339`), mean stress by `+0.0015`, and lowers fairness.
4. **Teacher choice:** `Balanced CAAWA-Optimizer` achieves a cleaner BC fit (`MSE 0.4987` vs `0.7350`) and slightly outperforms pure `CAAWA-Optimizer` teacher on **both** mean stress (`0.0530` vs `0.0532`) and fairness (`0.9487` vs `0.9400`).
5. **Reward fairness/tail terms (weak at 25k steps):** Dropping `w_fairness` or `w_max_stress + w_severe` produced only `+0.0004` mean-stress change, showing scalar reward penalties alone are insufficient to prevent OOD triage collapse.

Artifact: `results/task12_3_validation/ablations/ablations_comparison.png`

---

## 6. Phase 6: Recommended `PPO v4` Architecture & Training Plan

Directly motivated by the Task 12.3 evidence above:

```mermaid
flowchart LR
    Obs["Per-Plot Obs (N x 12) + Global (G=4)<br/>incl. est_moisture, uncertainty, conf, cap_norm, stage"]
    Enc["Shared Per-Plot MLP Encoder<br/>(Permutation-Equivariant)"]
    Attn["Multi-Head Self-Attention<br/>(Cross-Plot Competition & Fairness Context)"]
    Head["Per-Plot Logit Head + Value Pooling"]
    Guard["Bounded-Temp Softmax Water-Filling<br/>+ Optional Min-Allocation Fairness Floor"]
    Act["Valid Plot Allocations<br/>0 <= a_i <= req_i, sum(a) <= avail"]

    Obs --> Enc --> Attn --> Head --> Guard --> Act
```

### Design Changes for `PPO v4`
1. **Shared per-plot encoder + self-attention (fixes `OOD-E`):** Replaces the flat 224-D MLP so the policy generalizes to staggered growth stages, scaled soil capacities, and different plot counts via permutation equivariance.
2. **Hard/bounded fairness floor inside `fractional_softmax` (fixes `OOD-A`):** Instead of relying on `w_fairness` scalar penalties (shown weak by ablations), add a configurable minimum-allocation fraction or bounded logit temperature so extreme droughts never collapse fairness to `0.65`.
3. **Balanced `CAAWA-Optimizer` BC warm-start (from ablation winner):** Train BC on balanced-optimizer trajectories (lower MSE, higher fairness) plus occasional DAgger corrections on high-error states.
4. **Domain-randomized OOD curriculum (fixes `OOD-B`, `OOD-C`):** Inject multi-day sensor blackout bursts, gradual drift, false-positive rain forecasts with inflated confidence, and delivery efficiency variation during training.
5. **Longer PPO budget + multi-seed training:** Train 3+ independent seeds for `150k–250k` timesteps with validation early stopping on physical metrics (not just reward). Evaluate on a **brand-new** untouched final seed block (`10000–10049`).

---

## 7. Known Limitations
- Single-seed training for `PPO v3` (`seed=303`) and ablation variants (1 seed per variant at 25k steps).
- Synthetic soil water-balance simulator; no real-world lysimeter/field telemetry validation.
- No agronomic yield model; crop stress and fairness metrics are proxies, not economic return.
