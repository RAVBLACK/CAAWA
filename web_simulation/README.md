# Smart Irrigation 3D Digital Twin (Browser Prototype)

A Minecraft-inspired **React + Three.js** 3D voxel agricultural digital twin for the **Confidence-Aware Intelligent Water Allocation (CAAWA)** research project.

> **Data Mode Notice:** This prototype currently runs on a clearly labeled **local mock demonstration adapter** (`MockSimulationAdapter`) so the 3D scene and controls work immediately with zero backend setup. It does **not** claim to be connected to the Python research engine yet.

## Features
- **20 interactive voxel agricultural plots** (wheat & maize across sandy & loamy soils) around a central **animated water reservoir** and **irrigation canals**.
- **Visual indicators:** Soil moisture (dry light brown → wet dark brown), crop stress (lush green → yellow → dry straw), growth stage height, low sensor-confidence pulsing warning beacons, animated water pulses traveling along active canals, and per-plot priority bars.
- **Player controls:** `WASD` movement, mouse drag orbit, scroll zoom, click-to-select plots, `Free` / `Top-Down` / `Reset Cam` presets.
- **Compact research HUD:** Simulation day, reservoir volume, consumed water, mean/max stress, Jain's fairness, stressed/irrigated counts, speed selector, playback controls, plot inspector with priority explanation & predicted stress before/after, and a **mock controller comparison drawer** (`Scheduled`, `Greedy`, `CAAWA`, `CAAWA-Optimizer`, `Balanced CAAWA-Optimizer`).

## Quick Start

```powershell
cd D:\Agri\smart_irrigation\web_simulation
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser.

To build for production:

```powershell
npm run build
npm run preview
```

## Connecting the Existing Python Research Engine (Future Phase)

The integration layer is already separated cleanly:

```text
React 3D Frontend (src/services/simulationService.ts)
        │
        ├── MockSimulationAdapter      (active demo data)
        └── FastApiSimulationAdapter   (src/services/fastApiAdapter.ts — ready to wire)
                │  REST / WebSocket (JSON matching src/types/simulation.ts)
                ▼
        FastAPI Backend (future: api/server.py)
                │
                ▼
        Existing Python Engine (simulation/engine.py, algorithms/caawa*.py)
```

To connect Python later:
1. Create a FastAPI server exposing `/api/simulation/init`, `/step`, `/reset`, and `/allocate` returning the `SimulationSnapshot` JSON defined in `src/types/simulation.ts`.
2. Swap `MockSimulationAdapter` with `FastApiSimulationAdapter` in `src/store/useFarmStore.ts`.
3. Zero changes are required inside any 3D scene or UI component.
