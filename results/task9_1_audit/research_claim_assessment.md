# Task 9.1: Research Claim Assessment

Claim evaluated:
> "Under information parity in an independent FAO-56-inspired root-zone depletion environment, confidence-aware temporal estimation combined with marginal-benefit receding-horizon optimization reduces crop stress compared with practical predictive water-balance and greedy baselines."

## Verdict by Sub-Claim

| Sub-Claim | Status | Evidence & Caveats |
|---|---|---|
| Independent FAO-56-inspired environment | **Directly supported** | Separate depletion-based engine (`TAW`, `RAW`, `Ks`, `ETc_adj`, SCS runoff, dynamic root depth) in `benchmark/fao56_env.py`. Uses Hargreaves-Samani $ET_0$, not full Penman-Monteith. |
| Information parity among practical controllers | **Largely supported (minor caveats)** | Shared noisy/biased/missing observations, rain forecasts, and dynamic `p_mad` via `FairFAO56AdapterController`. Minor remaining difference: per-crop mean `p_mad` synchronization and optimizer's internal soil percolation parameters. |
| Statistical reliability | **Directly supported** | Even under stricter **10,000-resample two-stage hierarchical cluster bootstrap** (resampling scenarios then seeds), 95% CIs stay strictly below 0 against all practical baselines. |
| Consistent superiority across scenarios | **Supported in aggregate & 9/9 means, uneven magnitude** | `caawa_optimizer` wins mean stress in **9/9 scenarios** against the strongest practical baseline, though gain ranges from tiny in B (`-0.00071`) to large in I (`-0.02255`). |
| Fairness trade-off of `balanced` mode | **Directly supported** | `caawa_opt_balanced` improves Jain's fairness over `caawa_optimizer` in **9/9 scenarios** (`0.8409 → 0.8834` aggregate) while still outperforming `simple_pwb` and `improved_pwb` on mean stress (`0.1098` vs `0.1149` / `0.1153`). |
| Real-world accuracy / yield improvement | **Not yet established** | Synthetic Hargreaves-Samani simulation only; no field data or validated yield model. |
| Algorithmic novelty | **Not claimed** | Marginal-benefit allocation and Kalman-like filtering are established techniques; the contribution is their transparent, reproducible synthesis and benchmarking. |
