# FAO-56 External Benchmark Methodology & Literature References

## 1. Purpose

To prevent circular validation ("same model evaluating itself"), `benchmark/fao56_env.py` implements an **independent FAO-56 root-zone soil-water depletion model** with dynamic root growth, stress-adjusted evapotranspiration ($ET_{c,\text{adj}} = K_s \cdot K_c \cdot ET_0$), SCS curve-number runoff, and deep percolation.

None of the controllers (`MADThresholdController`, `PredictiveWaterBalanceController`, `StandardScheduledController`, `Greedy`, `CAAWA`, `CAAWA-Optimizer`) are given access to ground-truth `depletion_mm` or true future weather.

---

## 2. Mathematical Formulation

1. **Reference Evapotranspiration — Hargreaves-Samani (FAO-56 Eq. 52):**
   $$ET_0 = 0.0023 \cdot (T_{\text{mean}} + 17.8) \cdot (T_{\max} - T_{\min})^{0.5} \cdot (0.408 \cdot R_a)$$
   *Note:* Full FAO-56 Penman-Monteith requires net radiation, relative humidity, and wind speed at 2 m height. Hargreaves-Samani is explicitly documented by FAO-56 for temperature-limited datasets and is **not** claimed to equal Penman-Monteith accuracy.

2. **Total Available Water (FAO-56 Eq. 82):**
   $$TAW = 1000 \cdot (\theta_{FC} - \theta_{WP}) \cdot Z_r(t)$$
   where root depth $Z_r(t)$ increases linearly from $Z_{r,\min}$ to $Z_{r,\max}$ during the development stage.

3. **Management Allowed Depletion & Readily Available Water (FAO-56 Eq. 83, Table 22):**
   $$p = \text{clip}\left(p_{\text{base}} + 0.04 \cdot (5 - ET_c),\; 0.10,\; 0.80\right)$$
   $$RAW = p \cdot TAW$$

4. **Water Stress Coefficient (FAO-56 Eq. 84) & Adjusted ET (Eq. 80):**
   $$K_s = \begin{cases} 1 & D_r \le RAW \\ \frac{TAW - D_r}{TAW - RAW} & RAW < D_r < TAW \\ 0 & D_r \ge TAW \end{cases}, \qquad ET_{c,\text{adj}} = K_s \cdot K_c \cdot ET_0$$

5. **Root-Zone Depletion Balance (FAO-56 Eq. 85 & Eq. 88):**
   $$DP_t = \max\left(0,\; (P_t - RO_t) + I_t - ET_{c,\text{adj},t} - D_{r,t-1}\right)$$
   $$D_{r,t} = \text{clip}\left(D_{r,t-1} - (P_t - RO_t) - I_t + ET_{c,\text{adj},t} + DP_t,\; 0,\; TAW_t\right)$$

6. **Surface Runoff Proxy (SCS Curve Number):**
   $$S = \frac{25400}{CN} - 254, \quad I_a = 0.2S, \quad RO = \begin{cases} 0 & P \le I_a \\ \frac{(P - I_a)^2}{P - I_a + S} & P > I_a \end{cases}$$

---

## 3. Assumptions & Limitations

- Capillary rise $CR = 0$ (assumes deep water table).
- Single-crop $K_c$ curve (not dual $K_{cb} + K_e$ soil evaporation separation).
- Compressed 30-day growth stage cycle for tractable multi-seed benchmarking.
- Yield and water productivity are **not** reported because no field-calibrated yield response dataset is bundled.
- No claims of real-world field accuracy or algorithmic novelty are made without multi-season experimental validation.

---

## 4. Literature References

1. **Allen, R. G., Pereira, L. S., Raes, D., & Smith, M. (1998).** *Crop evapotranspiration — Guidelines for computing crop water requirements.* FAO Irrigation and Drainage Paper No. 56, Food and Agriculture Organization of the United Nations, Rome.
2. **Hargreaves, G. H., & Samani, Z. A. (1985).** *Reference crop evapotranspiration from temperature.* Applied Engineering in Agriculture, 1(2), 96–99.
3. **USDA-NRCS (2004).** *National Engineering Handbook, Part 630: Hydrology, Chapter 10 — Estimation of Direct Runoff from Storm Rainfall* (SCS Curve Number method).
4. **McCarthy, A. C., Hancock, N. H., & Raine, S. R. (2013).** *Advanced process control of irrigation: The current state and an analysis to aid future development.* Irrigation Science, 31(3), 183–192.
5. **Delgoda, D., Malano, H., Saleem, S. K., & Halgamuge, M. N. (2016).** *Irrigation control based on model predictive control (MPC): Formulation of theory and validation using weather forecast data and AQUACROP model.* Environmental Modelling & Software, 78, 40–53.
