# Phase 1: Literature Review & Novelty Audit — RC-MBWF

**Project:** Confidence-Aware Intelligent Water Allocation for Agriculture (`CAAWA`)  
**Proposed Method Under Audit:** **Reliability-Calibrated Marginal Benefit Water-Filling (RC-MBWF)**  
**Audit Date:** 2026-12-27  
**Status:** Pre-implementation research audit (honest novelty assessment; **no claim of priority without peer-reviewed verification**).

---

## 1. Purpose of This Audit

Before implementing **RC-MBWF**, this audit documents:
1. Established prior work across sensor uncertainty propagation, state estimation/data assimilation, equity-aware irrigation allocation, Monte Carlo risk analysis, CVaR stochastic optimization, and robust RL irrigation.
2. Exact verification status (never fabricating titles, authors, DOIs, or findings).
3. What components of RC-MBWF overlap with established literature vs. what candidate combination remains worth investigating.

---

## 2. Reviewed Prior Work (Verification Status Included)

### 2.1 Sharma, Irmak, & Kukal (2021) — *Sensor Uncertainty Propagation*
- **Citation:** Sharma, K., Irmak, S., & Kukal, M. S. (2021). *"Propagation of Soil Moisture Sensing Uncertainty into Estimation of Total Soil Water, Evapotranspiration and Irrigation Decision-Making."* *Agricultural Water Management*. (Verified via search; exact DOI not fetched in session.)
- **Problem:** How factory vs. site-specific calibration errors in soil-moisture sensors propagate into Total Soil Water (TSW), crop evapotranspiration ($ET_c$), and irrigation triggers.
- **Method & Data:** Field evaluation of 9 sensors (TDR, capacitance, resistance) across silt loam and loamy sand soils, vertical and horizontal orientations, over 2 growing seasons (2017–2018).
- **Uncertainty Representation:** Empirical sensor bias/error relative to reference volumetric water content ($\theta_v$); factory vs. site-specific calibration (SSC).
- **Water Allocation / Fairness:** Single-field irrigation trigger analysis (no multi-plot shared-reservoir allocation, no fairness metric).
- **Key Findings:** SSC improved TSW and $ET_c$ estimates up to 45%/17% (silt loam) and 42%/86% (loamy sand). Uncalibrated sensors caused large $ET_c$ deviations (−14% to −31% silt loam; +14% to −61% loamy sand).
- **Relation to RC-MBWF:** Establishes why **raw sensor readings cannot be treated as ground truth** and justifies site-specific calibration and propagating moisture uncertainty into allocation decisions.

### 2.2 Haddon et al. (2023) — *Linking Sensors & Crop Models*
- **Citation:** Haddon, A., Kechichian, L., Harmand, J., Dejean, C., & Ait-Mouheb, N. (2023). *"Linking soil moisture sensors and crop models for irrigation management."* *Ecological Modelling*, 484, 110470. (Verified via search.)
- **Problem:** Interpreting noisy, spatially heterogeneous soil-moisture sensor signals (especially under drip/localized irrigation) for closed-loop irrigation control.
- **Method & Data:** Decomposes SWC signals into space-dependent hydraulic heterogeneity factors and time-dependent soil-water status using a simplified online-calibrated model; validated on greenhouse lettuce irrigated with reclaimed wastewater.
- **Uncertainty / Allocation / Fairness:** Model-sensor fusion reduces noise and drift sensitivity; single-crop/greenhouse focus without multi-plot scarce-reservoir competition or fairness objectives.
- **Relation to RC-MBWF:** Motivates combining **water-balance dynamics with online sensor fusion** rather than relying solely on raw readings or pure black-box estimation.

### 2.3 Chang et al. (2024) — *Unverified Exact Reference* & Related 2024 Equity Work
- **Verification Status:** **Unverified** — search for `"Chang 2024 uncertain irrigation allocation water distribution equity"` did not return a confirmed exact paper authored by Chang et al. (2024). No title, DOI, or findings are invented for Chang et al.
- **Verified Closely Related 2024 Work — Moudi et al. (2024):** Published in *Water Resources Management* / *Agriculture* (search-verified, exact DOI pending). Proposes a dynamic bi-objective equity framework under inflow/planting/efficiency uncertainty using Improved Particle Swarm Optimization and Fuzzy Goal Programming, minimizing both supply-to-benefit disparity and shortage disparity across users.
- **Relation to RC-MBWF:** Prior art already incorporates **demand-/benefit-normalized equity** in irrigation allocation under uncertainty; RC-MBWF cannot claim fairness normalization alone as novel.

### 2.4 Yang et al. (2026) — *Uncertainty-Aware Dynamic Irrigation Allocation*
- **Citation:** Yang et al. (2026) — UODRA / uncertainty-informed optimization and dynamic regulation framework using Monte Carlo simulation (search-verified thematic reference; exact title/DOI pending direct retrieval).
- **Problem:** Dynamic intra-seasonal irrigation allocation under meteorological, supply-side, demand-side, and operational efficiency uncertainties.
- **Method:** Monte Carlo scenario propagation + fractional programming / Dinkelbach's algorithm + stochastic/chance-constrained programming.
- **Allocation / Risk:** Evaluates downside risk distributions and water-utilization efficiency at regional/basin scale.
- **Relation to RC-MBWF:** Overlaps with **Monte Carlo uncertainty propagation** and **chance/risk-aware allocation**, but operates at basin/regional quota scale rather than plot-level empirical sensor-reliability calibration coupled with fast marginal-benefit water-filling.

### 2.5 Xu et al. (2026) — *PPO Irrigation Under Sensing Disturbances & Execution Errors*
- **Citation:** Xu, Y., et al. (2026). *"Greenhouse irrigation scheduling under sensing disturbances via deep reinforcement learning and AquaCrop."* *Smart Agricultural Technology*. (Verified via search.)
- **Problem:** Sensor noise, drift, bias, and actuation/execution errors degrading RL irrigation policies.
- **Method:** History-stacked LSTM-PPO (`HS-LSTM-PPO`) trained with disturbance-augmented AquaCrop simulations.
- **Key Findings:** Reported ~15% water savings while preserving yield targets under active noise and execution faults vs. standard PPO/rules.
- **Relation to RC-MBWF:** Shows disturbance-aware RL handles sensor faults in single-zone greenhouses, whereas RC-MBWF tests whether an **explicit, mathematically transparent, non-RL** probabilistic water-filling controller outperforms heuristic and PPO baselines in multi-plot shared-reservoir competition.

### 2.6 Stochastic Optimization, CVaR & Equimarginal Allocation (Established Foundations)
- **Rockafellar & Uryasev (2000/2002):** Standard linearizable CVaR formulation minimizing expected tail loss in the worst $\alpha$-quantile scenarios.
- **Classical Equimarginal Water Allocation:** Equalizing marginal benefit $\partial B_i / \partial w_i$ across competing fields under a shared water constraint $\sum_i w_i \le W$ is a foundational result in water-resources economics.
- **Stochastic/CVaR Multi-Field Allocation:** Numerous studies combine stochastic crop-water production functions (e.g., FAO/Stewart models) with CVaR tail-risk penalties to hedge against drought scenarios (well-established prior art).

---

## 3. Novelty Audit Matrix

| Component | Prior Art Status | Potential Contribution in RC-MBWF |
|---|---|---|
| Site-specific sensor calibration & uncertainty propagation | **Established** (Sharma et al. 2021) | Integration into multi-plot real-time allocation |
| Sensor + water-balance fusion | **Established** (Haddon et al. 2023) | Coupled with multi-depth empirical reliability scoring |
| Demand-normalized equity / fairness | **Established** (Moudi et al. 2024; Task 7) | Combined directly with marginal risk-benefit water-filling |
| Monte Carlo / ensemble risk & CVaR | **Established** (Rockafellar-Uryasev; Yang et al. 2026) | Fast plot-level incremental CVaR marginal benefit (`RB_i`) |
| Equimarginal benefit allocation | **Established** (water economics) | Evaluating benefit over **reliability-calibrated posterior root-zone states** |
| **Combined closed-loop RC-MBWF** | **Candidate research hypothesis** | Empirical sensor-reliability scoring → probabilistic root-zone state → joint expected + CVaR marginal benefit water-filling → demand-normalized fairness floor under hard reservoir constraints |

---

## 4. Honest Novelty Conclusions

1. **What CANNOT be claimed as novel:** Individual use of sensor uncertainty propagation, Kalman/water-balance fusion, CVaR tail-risk protection, equimarginal water allocation, or Jain's fairness index.
2. **Candidate contribution to test empirically:** Whether a **unified, explainable, training-free** controller (**RC-MBWF**) that maps **empirically calibrated sensor reliability** into **probabilistic root-zone moisture posteriors** and drives **incremental risk-adjusted marginal-benefit water-filling with a demand-normalized fairness floor** provides measurable improvements in stress, tail risk, and fairness over deterministic heuristics (`CAAWA`, `CAAWA-Optimizer`, `Greedy`) and RL (`PPO v3`).
3. **Unverified items requiring future bibliographic lookup before journal submission:** Exact DOIs for Sharma et al. (2021), Yang et al. (2026), Xu et al. (2026), Moudi et al. (2024), and primary source verification for the referenced Chang et al. (2024) paper.
4. **Potentially overlapping work for deeper future review:** Model Predictive Control with EnKF/particle-filter soil assimilation, distributionally robust optimization (DRO) for multi-field irrigation, and Bayesian Value-of-Information sensor-polling frameworks.
