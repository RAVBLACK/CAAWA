# Task 14 — Minecraft-Style First-Person 3D Agricultural Research Simulation

A lightweight, presentation-friendly React + Three.js voxel farm connected to the real Python `SimulationEngine` and all **7 research controllers** via FastAPI.

## Architecture
- **Backend (`api/server.py`):** Exposes `/api/health`, `/api/simulation/init`, `/api/simulation/irrigate`, `/api/simulation/step`, `/api/simulation/reset`, and `/api/simulation/allocate` wrapping `SimulationEngine` and the real controllers (`scheduled`, `greedy_sensor`, `caawa`, `caawa_optimizer`, `caawa_opt_balanced`, `ppo_v3`, `rc_mbwf`).
- **Frontend (`web_simulation/`):** React + Vite + TypeScript + React Three Fiber + Drei + Zustand + Tailwind.
- **No silent mock fallback:** By default the app connects to `http://127.0.0.1:8000`. If the Python server is offline, it shows an explicit banner with **Retry Backend** and **Use Mock Demo Mode**.
- **Crop diversity note:** The 20 plots visually display **5 distinct crops** (`wheat`, `maize`, `rice`, `cotton`, `soybean`, 4 plots each) with 3 visible growth stages driven by backend `growthStage`. Underlying physics uses the existing `SimulationEngine` (wheat/maize) without modifying Tasks 1–13.

## Quick Start (Windows PowerShell)

### 1. Start Python Backend
```powershell
cd D:\Agri\smart_irrigation
.\.venv\Scripts\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8000
```

### 2. Start React Frontend (second terminal)
```powershell
cd D:\Agri\smart_irrigation\web_simulation
npm run dev
```
Open `http://localhost:5173`.

## Controls & Demo Workflow
- **First-Person Mode (default):** Click the farm to lock the mouse pointer (`ESC` releases mouse).
  - `W A S D` — Move relative to camera view
  - `Shift` — Sprint
  - `Space` — Jump
  - Crosshair appears while locked; switch freely between **First-Person**, **3rd Person**, and **Free** camera modes.
- **Top Bar:** Project title, live/mock status badge, simulation day, reservoir water, and active controller.
- **Controls:** **Start / Pause**, **Next Day**, **Run Irrigation**, **Reset**, **Controller Select**, and optional **Overview**.
- **Plot Inspector:** Click any plot to view Plot ID, crop type, soil type, moisture, stress, growth stage, sensor confidence, and water allocated today.
