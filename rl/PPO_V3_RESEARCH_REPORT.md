# Task 12.2 Research Report: PPO v3 Fractional Water Allocation

## 1. Root Cause Analysis (v1 → v2 → v3)
- **PPO v1 (`direct` action mode):** Unbounded Gaussian noise (`std=1.0`) clipped to `[0, 1]` systematically biased expected actions downward (`E[clip(N(1, 1), 0, 1)] ≈ 0.60`), under-supplying **~10% less water** (`126,320 L` vs `140,234 L`).
- **PPO v2 (`priority_ranking` action mode):** Restored full water utilization (`140,234 L`) and cut mean stress **10.3%** (`0.0759 → 0.0681`), *but* all-or-nothing ranking concentrated water heavily on top-ranked plots, causing **high peak stress (`0.5702`)** and **lower fairness (`0.9102`)**.
- **PPO v3 (`fractional_softmax` action mode):** Uses **iterative demand-capped softmax water-filling** over unbounded neural-network logits `z_i ∈ [-4, 4]`. Smooth, continuous, zero clipping bias, exact budget utilization, and natural partial allocations across competing plots.

## 2. Training Configuration & GPU Evidence
- **Device:** `NVIDIA GeForce RTX 4060 Laptop GPU` (`cuda:0`, `torch 2.11.0+cu128`, `8,187.5 MiB` VRAM)
- **BC Warm-Start:** `150` pure `CAAWA-Optimizer` episodes (`4,500` transitions, centered log-odds targets, `40` epochs on `cuda:0`) — **MSE `1.303127 → 0.625909`**
- **PPO Fine-Tuning:** `60,416` timesteps, `log_std = -1.4` (`std ≈ 0.25`), `lr = 1.2e-4`, `gamma = 0.985`, `ent_coef = 0.001`, duration **`407.5s`**
- **Validation eval reward:** **`-11.81 ± 12.64`** (vs v2's `-22.60 ± 14.70`), `explained_variance` up to **`0.883`**.
- **Saved separately:** `models/ppo_irrigation_v3/best_model/best_model.zip` and `ppo_v3_final.zip` (v1 & v2 untouched).

## 3. Held-Out Evaluation (20 Unseen Seeds `3000–3019` × 9 Scenarios = 180 Paired Episodes)

| Controller | Mean Stress | Cumulative Stress | Max Plot Stress | Water Supplied (L) | Jain's Fairness | Severe Plots |
|---|---:|---:|---:|---:|---:|---:|
| **`caawa_optimizer`** | **0.0485** | **29.10** | 0.2160 | 140,234.14 | 0.9511 | **1.96** |
| **`caawa_opt_balanced`** | 0.0524 | 31.42 | **0.2123** | 140,234.14 | 0.9635 | 2.13 |
| **`ppo_v3`** | **0.0554** | **33.27** | **0.2300** | **140,234.14** | **0.9634** | **2.29** |
| `caawa` | 0.0675 | 40.49 | 0.2207 | 140,234.14 | 0.9750 | 3.03 |
| `ppo_v2` | 0.0681 | 40.86 | 0.5702 | 140,234.14 | 0.9102 | 2.94 |
| `greedy_sensor` | 0.0696 | 41.78 | 0.2617 | 140,234.14 | 0.9679 | 3.12 |
| `ppo_v1` | 0.0759 | 45.55 | 0.3800 | 126,319.85 | 0.9416 | 3.62 |
| `scheduled` | 0.1424 | 85.44 | 0.5725 | 91,262.43 | **0.9770** | 6.88 |

## 4. Paired Bootstrap Comparisons (`ppo_v3 - baseline`)

| Comparison | Mean Diff | 95% CI | Sig. Better | Win % |
|---|---:|---:|:---:|---:|
| vs `ppo_v1` | **-0.02048** | [-0.02578, -0.01520] | **Yes** | 48.33% |
| vs `ppo_v2` | **-0.01266** | [-0.01679, -0.00888] | **Yes** | 68.33% |
| vs `scheduled` | **-0.08695** | [-0.10428, -0.07110] | **Yes** | 79.44% |
| vs `greedy_sensor` | **-0.01418** | [-0.01965, -0.00894] | **Yes** | 37.78% |
| vs `caawa` | **-0.01204** | [-0.01733, -0.00714] | **Yes** | 26.11% |
| vs `caawa_opt_balanced` | +0.00307 | [+0.00189, +0.00436] | No | 6.67% |
| vs `caawa_optimizer` | +0.00695 | [+0.00447, +0.00962] | No | 5.56% |

## 5. Honest Conclusion
- **Research hypothesis strongly supported:** Switching from hard `priority_ranking` to smooth **`fractional_softmax` water-filling** dramatically improved every metric: **−18.6% mean stress**, **−59.7% max plot stress (`0.5702 → 0.2300`)**, **+0.0532 Jain's fairness (`0.9102 → 0.9634`)**, and **−22% severe-stress plots (`2.94 → 2.29`)**.
- **`ppo_v3` statistically significantly outperforms `ppo_v1`, `ppo_v2`, `scheduled`, `greedy_sensor`, and `caawa`**, and closes to within **`0.0031`** of `caawa_opt_balanced` and **`0.0070`** of `caawa_optimizer` on mean stress while matching `caawa_opt_balanced`'s fairness (`0.9634` vs `0.9635`).
- **Limitations:** Does not yet beat the mathematical `CAAWA-Optimizer` (`+0.00695`); trained on synthetic bucket simulation (no field validation yet).
