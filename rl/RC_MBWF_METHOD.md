# RC-MBWF: Reliability-Calibrated Marginal Benefit Water-Filling

**Status:** Standalone research prototype (Task 13 Phase 6)  
**Implementation:** [`rl/rc_mbwf.py`](rc_mbwf.py) | Config: [`rl/rc_mbwf_config.py`](rc_mbwf_config.py)  
**Dependencies:** Zero dependency on PPO inference or `CAAWAOptimizerStrategy`.

---

## 1. Core Idea

When $N$ plots share a limited reservoir $W$, **RC-MBWF** avoids two failure modes seen in Task 12.3:
1. Treating noisy/drifting/missing sensor readings as ground truth.
2. Collapsing fairness during severe droughts (`OOD-A`) or over-concentrating water via hard rank cutoffs (`priority_ranking`).

It combines **four explicit mathematical steps** each day:
1. **Empirical Sensor Reliability Scoring** (`EmpiricalSensorReliabilityEstimator`)
2. **Probabilistic Root-Zone Moisture Posterior** (`ProbabilisticRootZoneEstimator`, $M=31$ quantile-spaced particles)
3. **Demand-Normalized Fairness Floor** (reserves fraction $\gamma \in [0, 1]$ of $W$ proportional to plot requests)
4. **Incremental Risk-Adjusted Marginal Benefit Water-Filling** (allocates remaining budget in packets $\Delta q$ to the plot maximizing combined expected + $\text{CVaR}_\alpha$ marginal loss reduction)

---

## 2. Mathematical Formulation

For each plot $i \in \{1, \dots, N\}$ with soil moisture capacity $C_i$, wilting point $w_i$, crop stress trigger $\tau_i$, growth-stage sensitivity $s_i$, area $A_i$, and irrigation request $r_i \ge 0$:

### 2.1 Loss Function over Posterior Particles
Given moisture particles $\{x_{i,m}\}_{m=1}^M \subset [0, C_i]$ and cumulative water applied $q_i$ (depth $q_i / A_i$):

$$L_{i,m}(q_i) = s_{i,m}^{\text{eff}}\Big(\sigma_i(x_{i,m} + q_i/A_i) + \beta\,\max(0, \sigma_i - \sigma_{\text{sev}})\Big) + \lambda_u\,\frac{r_i - q_i}{r_i}$$

where $\sigma_i(\cdot) \in [0,1]$ is the crop water-stress function, $\beta$ penalizes severe stress beyond $\sigma_{\text{sev}}$, and $s_{i,m}^{\text{eff}}$ optionally incorporates symmetric crop-response uncertainty spread.

### 2.2 Expected & Tail-Risk Marginal Benefit
For an incremental water packet $\Delta q$:

$$MB_i(q_i) = \frac{\mathbb{E}[L_i(q_i)] - \mathbb{E}[L_i(q_i + \Delta q)]}{\Delta q}$$

$$RB_i(q_i) = \frac{\operatorname{CVaR}_\alpha(L_i(q_i)) - \operatorname{CVaR}_\alpha(L_i(q_i + \Delta q))}{\Delta q}$$

Combined risk-adjusted marginal benefit ($\rho \in [0,1]$):

$$\text{Score}_i(q_i) = (1 - \rho)\,MB_i(q_i) + \rho\,RB_i(q_i)$$

### 2.3 Hard Physical Constraints
- $0 \le a_i \le r_i$ for every plot $i$
- $\sum_{i=1}^N a_i \le W$
- Deterministic tie-breaking by `plot_id`
- Exact water conservation up to $\min(W, \sum_i r_i)$

---

## 3. Pseudocode

```text
Inputs: plots[1..N], requests r[1..N], available water W, forecast (rain, conf)
1. For each plot i:
   a. Predict prior particle ensemble X_i from water balance (prev_irr, demand, rain*conf)
   b. Compute empirical reliability rho_i in [0,1] (missing, range, flatline,
      rain-explained vs unexplained jump, rolling bias/drift, cross-depth)
   c. Update posterior particles X_i via precision-weighted Bayesian fusion scaled by rho_i
2. If W <= 0 or sum(r) <= 0: return all zeros
3. If W >= sum(r): return r
4. Reserve fairness floor W_floor = gamma * W; allocate proportional to r_i / sum(r)
5. remaining = W - sum(alloc)
6. While remaining > eps:
   a. For each plot i with headroom r_i - alloc_i > eps:
      compute dq = min(packet_liters, headroom, remaining)
      compute Score_i(alloc_i, dq)
   b. Assign dq to argmax_i Score_i (tie-break by plot_id)
   c. remaining -= dq
7. Distribute any residual zero-score headroom deterministically to conserve water
8. Return alloc
```

---

## 4. Computational Complexity
With $N$ plots, $M$ particles, budget $W$, and packet size $\Delta q$:
$$O\!\left(\frac{W}{\Delta q} \cdot N \cdot M\right)$$
For $N=20, M=31, W \approx 5000\text{ L}, \Delta q = 40\text{ L}$, this executes in **milliseconds per 30-day episode on CPU** with **no GPU training required**.
