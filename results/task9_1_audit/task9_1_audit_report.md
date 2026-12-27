# Task 9.1: Complete Statistical, Scenario-Wise, and Validity Audit Report

**Mode:** Read-only audit (no algorithms, baselines, tests, or Task 9 outputs were modified).

## 1. Held-Out Evaluation Audit
- **Algorithm parameters:** Frozen since Task 6/7 (`CAAWAConfig`, `CAAWAOptimizerConfig`, `MoistureEstimatorConfig`). Zero parameter tuning was performed on seeds `400–449`.
- **Scenario independence caveat:** Seeds `400–449` were never used in Tasks 1–8. However, scenario difficulty parameters (`init_depletion_frac`, `base_supply_l`) were designed during Task 9 to produce non-trivial crop stress across all controllers. Therefore, seed independence is **verified**, while scenario-design independence is **moderate** (standard benchmark engineering, not blind external field data).

## 2. Oracle Controller Interpretation (`oracle_ref`)
- `OracleDepletionController` achieved mean stress **`0.1106`**, slightly *worse* than practical `caawa_optimizer` (`0.1082`).
- **Why?** It uses **true depletion** and **true current-day rainfall**, *but* allocates via an **all-or-nothing threshold ranking heuristic**, not a global optimization solver.
- **Finding:** Calling it a "theoretical upper bound" is **inaccurate**. It should be labeled **`oracle_state_reference`** in future papers/docs.

## 3. Hierarchical Cluster Bootstrap (10,000 Resamples)
Naive paired bootstrap (`2,000` resamples) treats all `450` `(scenario, seed)` pairs as IID. Re-running with a stricter **two-stage hierarchical cluster bootstrap** (resampling scenarios with replacement, then seeds within each scenario):

| Comparison (`caawa_optimizer - base`) | Mean Diff | Cluster 95% CI | Sig. Better | Win % | Loss % |
|---|---:|---:|:---:|---:|---:|
| vs `simple_pwb` | -0.00674 | [-0.01163, -0.00324] | **Yes** | 83.11% | 14.67% |
| vs `improved_pwb` | -0.00716 | [-0.01303, -0.00335] | **Yes** | 84.22% | 13.56% |
| vs `greedy_sensor` | -0.00884 | [-0.01296, -0.00552] | **Yes** | 95.11% | 3.11% |
| vs `caawa` | -0.00966 | [-0.01347, -0.00668] | **Yes** | 98.22% | 1.11% |
| vs `caawa_opt_balanced` | -0.00159 | [-0.00266, -0.00044] | **Yes** | 76.67% | 20.44% |

Cluster CIs are appropriately wider (~2–3×) than naive CIs, yet **all remain strictly below zero**.

## 4. Scenario-Wise Consistency
- `caawa_optimizer` beats the strongest practical baseline on **mean stress in 9/9 scenarios** (`A–I`).
- Effect sizes are largest under combined stress (**I:** `-0.02255`), critical stage shortage (**C:** `-0.00784`), and unequal demand (**H:** `-0.00710`), and smallest in uncertain rainfall (**B:** `-0.00071`) and sensor failure/bias (**F:** `-0.00122`, where `caawa_opt_balanced` actually edged out `caawa_optimizer`).
- `caawa_opt_balanced` improves Jain's fairness over `caawa_optimizer` in **9/9 scenarios**.

## 5. Key Artifacts
- `scenario_wise_comparison.csv`
- `statistical_audit.csv`
- `fairness_stress_tradeoff.csv`
- `controller_information_parity.md`
- `research_claim_assessment.md`
- `task9_1_audit_charts/scenario_wise_stress.png`
- `task9_1_audit_charts/fairness_stress_pareto.png`
