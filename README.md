# Confidence-Aware Intelligent Water Allocation for Agriculture (CAAWA)

A modular agricultural water-allocation research framework featuring:
- A **Python simulation & benchmarking engine** (bucket water balance + independent FAO-56 root-zone depletion benchmark).
- **CAAWA**, **CAAWA-Optimizer** (receding-horizon marginal-benefit MPC), **Temporal Soil Moisture Estimator**, and established baseline controllers.
- A **Minecraft-inspired 3D Browser Digital Twin** built with React, Three.js, React Three Fiber, Drei, Tailwind CSS, and Zustand, complete with a **playable third-person farmer character**.

> **Important Integration Notice:** The **Python research engine** (Tasks 1–9) and **3D web application** (Tasks 11–11.1) are **both working**, but the 3D frontend currently runs on **local mock demonstration data** (`MockSimulationAdapter`, clearly labeled `Mock Demo Data` in the UI). A FastAPI backend client stub (`web_simulation/src/services/fastApiAdapter.ts`) is prepared for future live integration.

---

## 1. Project Overview

### What Problem Does This Solve?
Farmers often manage dozens of plots with different **crops** (wheat, maize), **soil types** (sandy drains quickly; loamy holds water), **growth stages**, and **limited daily water supply**. When irrigation water is scarce, **giving everyone the same amount on a fixed calendar wastes water on wet plots while thirsty plots suffer severe stress**. Real-world soil moisture sensors are also **noisy, biased, or temporarily offline**, and weather forecasts can be **wrong**.

### What Our System Does
1. **Tracks moisture over time** even when sensors drop out or lose reliability (`TemporalMoistureEstimator`).
2. **Accounts for uncertainty** in both sensor readings and rainfall forecasts before deciding where to send water.
3. **Predicts future crop stress** over a short look-ahead horizon (2–3 days) instead of reacting only after plants dry out.
4. **Optimizes water distribution** using marginal-benefit allocation (`CAAWA-Optimizer`) with an explicit, configurable **fairness–stress trade-off** (`Balanced CAAWA-Optimizer`).
5. **Visualizes decisions in 3D** inside a playable voxel-style agricultural digital twin in the browser.

---

## 2. Research Concepts (Plain-Language Guide)

| Term | Simple Meaning | Example |
|---|---|---|
| **Soil Moisture** | How much usable water is stored in the root zone (`0–100%` of capacity). | Sandy soil dries faster than loamy soil after the same hot day. |
| **Crop Water Stress** | A score from `0` (healthy, plenty of water) to `1` (severe wilting). | Maize during mid-season flowering is very sensitive to drought. |
| **Sensor Confidence** | How trustworthy a moisture sensor reading is (`0–100%`). | A failing or noisy sensor might falsely say "wet" (`90%`) when soil is actually dry. |
| **Water Allocation** | Dividing a limited daily reservoir budget across competing plots. | If 20 plots request `8,000 L` total but only `4,500 L` is available, who gets water? |
| **Irrigation Fairness** | How evenly water fulfillment is shared (measured by **Jain's Fairness Index**, `0–1`, higher = more equal). | `1.0` means every plot got the same share of its request. |
| **Predictive Allocation** | Looking ahead 2–3 days using expected crop demand and forecasted rain to prevent stress *before* it hits. | Prioritizing a plot that will hit severe stress tomorrow over one that is fine for 4 days. |

---

## 3. System Architecture

```mermaid
flowchart TB
    subgraph Frontend["3D Web Digital Twin (Implemented — Mock Mode Active)"]
        UI["HUD Dashboard & Plot Inspector\n(React + Tailwind + Zustand)"]
        Scene["3D Voxel Farm & Farmer Character\n(Three.js + React Three Fiber + Drei)"]
        Svc["SimulationAdapter Interface\n(src/services/simulationService.ts)"]
        Mock["MockSimulationAdapter\n(ACTIVE — Demo Data)"]
        ApiStub["FastApiSimulationAdapter\n(READY — Not Connected Yet)"]
    end

    subgraph Backend["Future Integration Layer (Planned)"]
        FastAPI["FastAPI REST / WebSocket Server\n(Planned: api/server.py)"]
    end

    subgraph Research["Python Research Engine (Implemented & Tested — 55 Passing Tests)"]
        Sim["Simulation Engine\n(simulation/engine.py)"]
        FAO["FAO-56 Benchmark\n(benchmark/fao56_env.py)"]
        Est["Temporal Moisture Estimator\n(algorithms/moisture_estimator.py)"]
        Algos["CAAWA · CAAWA-Optimizer · Baselines\n(algorithms/*.py)"]
        Exps["Experiments, Audits & Plots\n(experiments/ · results/)"]
    end

    UI <--> Scene
    UI --> Svc
    Scene --> Svc
    Svc --> Mock
    Svc -.-> ApiStub
    ApiStub -.-> FastAPI
    FastAPI -.-> Sim
    Sim --> Est
    Sim --> Algos
    FAO --> Algos
    Exps --> Sim
    Exps --> FAO
```

*(Note: An earlier experimental Minecraft Java Fabric bridge remains archived in `minecraft_bridge/`, but the project pivoted to the browser-based 3D Digital Twin in `web_simulation/` for ease of use and live interactivity.)*

---

## 4. Research Algorithms

All algorithms live in [algorithms/](file:///d:/Agri/smart_irrigation/algorithms) and [benchmark/](file:///d:/Agri/smart_irrigation/benchmark):

| Controller | How It Decides | Information Used | Strengths | Limitations |
|---|---|---|---|---|
| **Scheduled Irrigation** (`FixedScheduleStrategy`) | Waters plots on a fixed staggered calendar (every 2 days, target volume). | Day counter only. | Simple, predictable, very high fairness (`~0.99`). | Wastes water on wet plots; ignores drought, sensors, and forecasts. |
| **Sensor Greedy** (`GreedyAllocationStrategy`) | Gives water to the plot with the largest immediate moisture deficit first. | Current noisy sensor reading. | Fast, responsive on simple runs. | Noisy/failed sensors mislead it; ignores future stress and crop stage. |
| **CAAWA** (`CAAWAStrategy`) | Computes a weighted priority score combining estimated deficit, uncertainty, predicted stress, crop stage, fairness history, and rainfall risk. | Temporal estimator, sensor confidence, rain forecast & confidence, crop stage, recent fulfillment. | Robust to sensor noise/dropout; strong fairness (`~0.92–0.98`); very fast (`0.4–0.7 ms/day`). | All-or-nothing ranking can over-allocate to top plot past its critical threshold. |
| **CAAWA-Optimizer** (`CAAWAOptimizerStrategy`) | Receding-horizon marginal-benefit MPC: divides water into small packets and gives each packet to the plot with the **highest expected future stress reduction per litre**. | Temporal estimator + 3-point uncertainty quadrature, 3-day rollout, crop vulnerability, rain forecast & confidence. | Lowest mean & cumulative crop stress across both simulators. | Lower Jain's fairness under extreme drought; slower than heuristics (`~12–44 ms/day`). |
| **Balanced CAAWA-Optimizer** (`from_fairness_mode("balanced")`) | Reserves **30%** of daily supply proportionally for equity, then optimizes the remaining **70%** by marginal benefit. | Same as CAAWA-Optimizer + explicit fairness reserve `ρ = 0.30`. | Nearly matches Optimizer's low stress while improving fairness in **9/9 scenarios** and lowering peak plot stress. | Slightly higher mean stress than pure stress-minimization (`+0.0016` in Task 9). |

---

## 5. 3D Digital Twin Interface Guide

The web app in [web_simulation/](file:///d:/Agri/smart_irrigation/web_simulation) displays **20 interactive voxel plots** around a central water reservoir:

- **Top Bar (HUD):**
  - `Mock Demo Data` badge (reminds viewers data is local demo data, not live Python backend output).
  - **Day**, **Reservoir (L)**, **Total Water Used (L)**, **Avg Stress**, **Max Stress**, **Fairness (Jain's Index)**, **Stressed / Irrigated plot counts**, and **Weather (Rain / Temp)**.
- **3D Visual Indicators:**
  - **Soil Color = Moisture:** Light brown (dry `<45%`) → medium brown (`45–69%`) → dark wet soil (`≥70%` with water sheen).
  - **Crop Color & Height = Stress & Growth Stage:** Healthy green → yellow-green (`≥0.25`) → dry straw (`≥0.55`). Maize is taller with yellow tassels; wheat is shorter clusters.
  - **Plot Border = Stress Level:** Green (`<0.25`), amber (`0.25–0.55`), red (`>0.55`), cyan when selected.
  - **Floating Octahedron Beacon:** Pulsing warning above plots with **low sensor confidence (`<45%`)** or **sensor dropout**.
  - **Central Reservoir:** Glass tank with animated water level matching `reservoirLiters / reservoirCapacityLiters`.
  - **Irrigation Canals:** Glowing cyan water pulses animate from the reservoir into every plot actively receiving water.
  - **Front-Edge Priority Bar:** Visualizes each plot's relative allocation priority.
- **Right Panel (Plot Inspector — click any plot):**
  - Shows plot ID, crop, soil, area, growth stage, soil moisture bar, water demand vs. received, current stress, sensor confidence warning, allocation priority score, plain-language reason, and predicted stress **before → after** allocation.
- **Bottom Control Dock:**
  - `Start` / `Pause`, `+1 Day`, `Reset`, speed (`0.5×`–`4×`), **Controller dropdown**, and **`Compare`** drawer (switches controllers side-by-side on the current state).

---

## 6. Player & Camera Controls

All controls below are **implemented and built cleanly**:

| Input | Action |
|---|---|
| `W` `A` `S` `D` / Arrow Keys | Move farmer character relative to camera direction (`3rd Person`) or pan camera (`Free`). |
| `Shift` | Sprint (`11.5 u/s` vs `6.8 u/s` walk) with faster limb animation. |
| `Space` | Jump with gravity and smooth landing (steps cleanly onto plot decks). |
| Mouse Drag | Orbit camera around the player (`3rd Person`) or world (`Free`). |
| Scroll Wheel | Zoom camera distance in/out (`4.5–18 u` in third-person). |
| Click Plot | Select plot and open the Plot Inspector panel. |
| `3rd Person` / `Free` / `Top-Down` / `Reset` | Switch camera presets without conflicts. |

Solid collision prevents walking through the central reservoir tank, trees, or outer valley boundary.

---

## 7. How to Run the Project (Windows PowerShell)

### Prerequisites
- **Node.js 18+** (verified with `v24.19.0`) & **npm**
- **Python 3.11+** (verified with `3.13.15`, virtual environment at `.venv\`)

### A. Run the 3D Browser Digital Twin (Frontend)
```powershell
cd D:\Agri\smart_irrigation\web_simulation
npm install
npm run dev
```
Open **`http://localhost:5173`** in your browser. Press `Ctrl + C` in PowerShell to stop.

### B. Run the Python Research Engine & Automated Tests
```powershell
cd D:\Agri\smart_irrigation

# Run all 55 automated unit & integration tests
.\.venv\Scripts\python.exe -m pytest -v

# Run the 30-day baseline simulation demo (exports CSVs & PNGs to results/)
.\.venv\Scripts\python.exe main.py

# Run major benchmark experiments
.\.venv\Scripts\python.exe -m experiments.compare_caawa_optimizer
.\.venv\Scripts\python.exe -m experiments.optimizer_statistical_validation
.\.venv\Scripts\python.exe -m experiments.task9_challenging_fao56_eval
.\.venv\Scripts\python.exe -m experiments.task9_1_audit
```

### C. Connecting Frontend to Python Backend (Planned)
Currently **no FastAPI server is started or required**. To connect later, add a FastAPI service implementing `/api/simulation/init`, `/step`, `/reset`, and `/allocate`, and swap `MockSimulationAdapter` for `FastApiSimulationAdapter` in `web_simulation/src/store/useFarmStore.ts`.

---

## 8. Verified Research Results (Tasks 1–9.1)

All results below come from **synthetic simulations** (not field trials). **55/55 automated tests pass.**

1. **Temporal Moisture Estimation (Task 5 — Scenario H, 25% sensor dropout):**
   - Reduced dropout moisture error (MAE) by **77.9%** (`30.64 mm → 6.77 mm`) and recovery error by **68.7%** (`17.06 mm → 5.34 mm`), cutting mean crop stress nearly in half (`0.0185 → 0.0094`).
2. **100-Seed Bucket Simulator Validation (Task 7 — 900 paired runs, seeds `200–299`):**
   - `CAAWA-Optimizer` (`0.04862` mean stress) significantly outperformed `CAAWA` (`0.06706`, diff `-0.01843`, 95% CI `[-0.02187, -0.01515]`) and `Sensor Greedy` (`0.06928`, diff `-0.02066`, 95% CI `[-0.02418, -0.01723]`).
   - Even under **severe internal model mismatch**, `CAAWA-Optimizer` (`0.1014`) remained below `CAAWA` (`0.1126`) and `Sensor Greedy` (`0.1155`).
3. **Challenging Fair-Parity FAO-56 Benchmark & Audit (Tasks 9 & 9.1 — 9 scenarios × 50 seeds `400–449` = 450 paired runs):**

| Controller | Mean Stress (`1 - Ks`) | Jain's Fairness | Max Plot Stress | Compute (ms/day) |
|---|---:|---:|---:|---:|
| **`CAAWA-Optimizer`** | **0.1082** | 0.8409 | 0.4949 | 43.64 |
| **`Balanced CAAWA-Optimizer`** | **0.1098** | **0.8834** | 0.4631 | 30.85 |
| `Simple Predictive WB` | 0.1149 | 0.8972 | **0.4552** | 0.05 |
| `Improved Predictive WB` | 0.1153 | 0.8594 | 0.4617 | 0.11 |
| `Sensor Greedy` | 0.1170 | 0.9258 | 0.4906 | 0.19 |
| `CAAWA` | 0.1178 | 0.9175 | 0.5037 | 0.71 |
| `Scheduled` | 0.1558 | **0.9948** | 0.5475 | 0.02 |
| `MAD Threshold` | 0.1836 | 0.8492 | 0.6139 | 0.03 |

- Under a stricter **10,000-resample two-stage hierarchical cluster bootstrap**, `CAAWA-Optimizer` stayed statistically significantly below every practical baseline on mean stress (`9/9` scenario wins, largest in combined severe stress `-0.02255`, smallest in uncertain rainfall `-0.00071`).
- `Balanced CAAWA-Optimizer` improved Jain's fairness over `CAAWA-Optimizer` in **`9/9` scenarios** while still outperforming both Predictive WB baselines on aggregate mean stress.

*See [DEMO_GUIDE.md](file:///d:/Agri/smart_irrigation/DEMO_GUIDE.md) for the 5–7 minute faculty presentation script.*

---

## 9. Limitations & Future Work

- **Frontend uses mock demo data** until a FastAPI backend is added to connect `FastApiSimulationAdapter` to the real Python engine.
- **No field validation or validated yield model:** Synthetic soil-water balance and Hargreaves-Samani $ET_0$ proxy only; no Penman-Monteith full-weather inputs or crop yield predictions are claimed.
- **Oracle reference caveat (Task 9.1):** `OracleDepletionController` (`0.1106` mean stress) is a threshold-ranking state reference, not a globally optimal upper bound.
- **Next steps:** Connect FastAPI + WebSocket live streaming, add real weather/IoT sensor replay, and evaluate multi-season agronomic datasets (e.g., AquaCrop/DSSAT).

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `npm run dev` fails / missing packages | Run `cd D:\Agri\smart_irrigation\web_simulation` then `npm install`. |
| Blank 3D screen | Confirm WebGL is enabled in your browser and check DevTools (`F12` → Console) for errors. |
| "Why does it say Mock Demo Data?" | Intentional! The 3D frontend uses `MockSimulationAdapter` until FastAPI is connected. |
| `WASD` doesn't move the character | Click once on the 3D canvas (not inside a dropdown/select) and ensure **`3rd Person`** mode is active. |
| Camera stuck in Top-Down / weird angle | Click **`Reset`** in the bottom-right camera bar. |
| `pytest` launcher error on Windows | Always run `.\.venv\Scripts\python.exe -m pytest -v`. |
