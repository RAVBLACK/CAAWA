# Confidence-Aware Intelligent Agricultural Water Allocation

**Task 1: Agricultural Simulation Foundation**

A modular, reproducible Python simulation foundation modeling daily soil water balance across 20 independent agricultural plots. Designed to support future integration of:
1. **Confidence-aware intelligent water allocation algorithms** (implement `AllocationStrategy` in `simulation/irrigation.py`).
2. **Minecraft-based 3D visualization** (consume serialized farm snapshots from `Farm.get_state()` / `Plot.to_dict()`, which include `(grid_row, grid_col)` layout metadata).

> **Disclaimer:** The soil, crop, and weather equations in this foundation are **simplified models** for research prototyping and software engineering. Default parameter values are configurable and **have not been scientifically calibrated or validated** against field trials or official agronomic standards.

---

## Project Structure

```text
smart_irrigation/
├── simulation/
│   ├── __init__.py      # Public package exports
│   ├── config.py        # Configurable dataclasses for soil, crop, weather, and farm parameters
│   ├── soil.py          # SoilType enum and daily soil water-balance equations
│   ├── crops.py         # CropType, GrowthStage, ET_c demand, and stress equations
│   ├── weather.py       # WeatherConditions and seeded synthetic weather generator
│   ├── plot.py          # Plot dataclass (moisture, stress, sensor reading & confidence, grid coords)
│   ├── farm.py          # Farm container (20 plots, reservoir, weather, state snapshots)
│   ├── irrigation.py    # AllocationStrategy ABC and baseline DefaultIrrigationStrategy
│   └── engine.py        # SimulationEngine (daily loop, controls, logging, CSV export)
├── visualization/
│   ├── __init__.py
│   └── plots.py         # Matplotlib charts (kept separate from simulation logic)
├── data/                # Reserved for future datasets
├── results/             # Generated CSV logs and PNG charts
├── tests/
│   ├── __init__.py
│   └── test_simulation.py
├── main.py              # 30-day executable demo
├── requirements.txt
└── README.md
```

---

## Simplified Model Equations

All depths are expressed in **millimetres (mm)** over the plot's effective root zone. Because $1\text{ mm} \times 1\text{ m}^2 = 1\text{ L}$, converting between depth and reservoir volume (litres) is exact via `area_m2`.

1. **Reference Evapotranspiration ($ET_0$, mm/day):**
   $$ET_0 = \max\left(ET_{0,\min},\; a + b \cdot \max(0, T)\right) \times f_{\text{rain}}$$
   where $f_{\text{rain}} = 1$ on dry days and `rain_et0_factor` on rainy days.
2. **Crop Water Demand ($ET_c$, mm/day):**
   $$ET_c = ET_0 \times K_c(\text{stage})$$
3. **Effective Rainfall (mm/day):**
   $$R_{\text{eff}} = R \times \eta_{\text{infiltration}}$$
4. **Daily Soil Water Balance (mm):**
   - $\theta_{\text{in}} = \theta_t + R_{\text{eff}} + I_{\text{mm}}$
   - $ET_{\text{actual}} = \min(\theta_{\text{in}}, ET_c)$
   - $\theta_{\text{after}} = \theta_{\text{in}} - ET_{\text{actual}}$
   - Overflow drainage: $D_{\text{over}} = \max(0, \theta_{\text{after}} - \theta_{\text{cap}})$
   - Percolation drainage: $D_{\text{perc}} = r_{\text{drain}} \cdot \max(0, \min(\theta_{\text{after}}, \theta_{\text{cap}}) - \theta_{\text{drain\_thresh}})$
   - $\theta_{t+1} = \text{clip}(\min(\theta_{\text{after}}, \theta_{\text{cap}}) - D_{\text{perc}},\; 0,\; \theta_{\text{cap}})$
5. **Crop Water Stress ($S \in [0, 1]$):**
   - $0$ if $\theta_{t+1} \ge \theta_{\text{crit}}$
   - $1$ if $\theta_{t+1} \le \theta_{\text{wp}}$
   - Linear interpolation $(\theta_{\text{crit}} - \theta_{t+1}) / (\theta_{\text{crit}} - \theta_{\text{wp}})$ otherwise.
6. **Sensor Reading & Confidence:**
   - Each plot stores a bounded `sensor_confidence` $\in (0, 1]$.
   - Sensor noise standard deviation scales inversely with confidence: $\sigma = \sigma_{\text{base}} \cdot (1 - c) \cdot \theta_{\text{cap}}$.
7. **Default Baseline Irrigation (`DefaultIrrigationStrategy`):**
   - Requests $\max(0, ET_c \cdot A - R_{\text{eff}} \cdot A)$ per plot.
   - Supplies full requests if reservoir allows; otherwise allocates proportionally to request so total supplied $\le$ reservoir available.

*Note on Growth Stages:* Default stage durations in `config.py` are compressed (total 30 days) so the demo visibly transitions across all four growth stages. Full-season durations can be configured via `CropParameters`.

---

## Installation & Execution

```powershell
# From d:\Agri\smart_irrigation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run automated tests
pytest -v

# Run the 30-day demo (exports CSVs and PNG graphs to results/)
python main.py
```

If `python` is not on PATH on Windows, replace `python` with the path to your Python 3.11+ executable (for example, `py -3.13 -m venv .venv`).

---

## Current Limitations (Task 1 Scope)

- Uses simplified bucket water balance and temperature-only $ET_0$ (not full Penman-Monteith FAO-56).
- Baseline irrigation ignores sensor confidence scores (deferred to Task 2).
- No machine learning, reinforcement learning, web UI, or Minecraft integration yet.
- Crop growth stages advance deterministically by elapsed days rather than slowing under severe water stress.
- No multi-season harvest/replanting or economic yield model yet.
