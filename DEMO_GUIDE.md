# Faculty Demonstration Guide (5–7 Minutes)

A step-by-step script for presenting **Confidence-Aware Intelligent Water Allocation for Agriculture (CAAWA)** using the playable 3D browser digital twin and verified Python research results.

> **Before starting:** Launch the app from `D:\Agri\smart_irrigation\web_simulation` with `npm run dev`, open `http://localhost:5173`, and maximize your browser window. Confirm the amber **`Mock Demo Data`** badge is visible so you are transparent about live vs. demo data.

---

## Minute 0:00–1:00 — Opening & Problem Statement

**What to say:**
> "Traditional farm irrigation often uses fixed schedules or reacts only after crops show stress. That fails when water is limited, plots have different crops and soils, and sensors are noisy or offline. Our project combines a **temporal soil-moisture estimator** with **CAAWA-Optimizer**, a receding-horizon predictive water allocator, validated in Python across two independent simulators and visualized in this 3D voxel digital twin."

**What to show:**
- Start in **`3rd Person`** camera view looking over the farm.
- Briefly walk forward (`W`) and orbit gently (mouse drag) so the audience sees the central reservoir, irrigation canals, 20 plots, and farmer character.

---

## Minute 1:00–2:30 — Tour of the 3D Farm & Visual Indicators

**What to do:**
- Click **`Top-Down`** briefly so the 20-plot symmetric layout (wheat & maize across sandy & loamy soils) is clear, then switch back to **`3rd Person`** and click **`Start`** (`1×` speed).

**What to point out:**
- **Soil color:** Light brown = dry, medium = damp, dark wet brown = high moisture.
- **Crop appearance:** Lush green = healthy, yellow-green = moderate stress, dry straw = severe stress. Taller crops with yellow tops are **maize**; shorter clusters are **wheat**.
- **Plot borders:** Green / amber / red correspond to low / moderate / severe stress.
- **Glowing cyan water pulses:** Show water traveling from the central **Reservoir** along canals strictly into plots currently receiving irrigation.
- **Pulsing warning beacons:** Indicate plots with **low sensor confidence** or simulated **sensor dropouts**.

---

## Minute 2:30–4:00 — Explaining a Single Plot Decision

**What to do:**
- Click **`Pause`**.
- Click a dry plot or a plot with a pulsing warning beacon.

**What to explain (reading the right-hand Plot Inspector):**
- Show **Soil Moisture (%)**, **Water Demand vs. Received (L)**, **Current Stress**, and **Sensor Confidence (%)**.
- Highlight the **Allocation Decision** card:
  - Priority score (`P`), plain-language explanation reason, and **Predicted Stress Before → After**.
  - Explain clearly: *"Instead of blindly trusting a noisy sensor reading, CAAWA blends observations with a temporal moisture estimate and applies a conservative margin."*

---

## Minute 4:00–5:30 — Comparing Controllers

**What to do:**
- Click **`Compare`** in the bottom bar to open the **Controller Comparison** drawer.
- Click through **`Scheduled`**, **`Greedy`**, **`CAAWA`**, **`CAAWA-Optimizer`**, and **`Balanced CAAWA-Optimizer`** while pointing at how the **glowing irrigation pulses and priority bars** shift across plots!

**Key talking points:**
- **Scheduled:** Ignores drought and skips off-cycle plots.
- **Greedy:** Reacts only to immediate noisy readings.
- **CAAWA:** Uses confidence-aware priority scoring + temporal estimation.
- **CAAWA-Optimizer:** Distributes water in small packets toward whichever plot gets the **highest future stress reduction per litre**.
- **Balanced CAAWA-Optimizer:** Reserves **30%** proportionally for equity, then optimizes the rest — protecting both total stress and fairness.

*(Clarify explicitly: "The 3D comparison table uses deterministic browser demo data to illustrate the decision mechanics; our scientific numbers come from our Python benchmark suite.")*

---

## Minute 5:30–6:30 — Verified Research Results & Honest Limitations

**Key verified Python numbers to share:**
- **55/55 automated tests pass** (`pytest`).
- **Sensor dropout resilience (Task 5):** Temporal estimation reduced dropout moisture error by **77.9%** (`30.64 → 6.77 mm`) and cut Scenario H stress nearly in half.
- **100-seed statistical validation (Task 7, 900 paired runs):** `CAAWA-Optimizer` significantly reduced mean crop stress vs. `CAAWA` (`-0.01843`) and `Sensor Greedy` (`-0.02066`), and remained better even under **severe internal model mismatch**.
- **Challenging FAO-56 benchmark (Tasks 9 & 9.1, 450 paired runs, cluster bootstrap):** `CAAWA-Optimizer` won mean stress in **9/9 scenarios** (`0.1082` vs `0.1149–0.1836` for baselines), and `Balanced` improved Jain's fairness in **9/9 scenarios** (`0.8409 → 0.8834`).

**Disclose limitations honestly:**
- "The 3D browser app currently runs on mock demo data; connecting it to Python via FastAPI is the next engineering step."
- "All scientific metrics are from synthetic simulations (simplified bucket + FAO-56 Hargreaves-Samani $ET_0$), with no real-world field trials or validated crop yield predictions yet."

---

## Quick Faculty Q&A Cheat Sheet

- **Q: Is the algorithm better than traditional predictive water balance?**  
  A: In our challenging 9-scenario FAO-56 benchmark (50 seeds each, dynamic `p_mad` parity), `CAAWA-Optimizer` achieved lower mean stress (`0.1082`) than both `Simple PWB` (`0.1149`) and `Improved PWB` (`0.1153`), confirmed via 10,000-resample hierarchical cluster bootstrap.
- **Q: Why is Balanced mode useful?**  
  A: Under severe drought, pure stress-minimization concentrates water on the highest marginal-benefit plots (lower Jain's fairness `0.8409`). Reserving 30% raises fairness to `0.8834` across all 9 scenarios at only `+0.0016` aggregate stress cost.
- **Q: Is the Python engine connected to the 3D scene right now?**  
  A: Not yet — the adapter interface (`FastApiSimulationAdapter`) is built and ready, and the scene currently displays clearly labeled mock demonstration data.
