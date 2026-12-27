# Task 16 — Babylon.js 3D Agricultural Farming Game

A Minecraft-inspired **Babylon.js** 3D farming game driven by the real Python `SimulationEngine` (`api/server.py`). Supports seamless **First-Person (FPP)** and **Third-Person (TPP)** gameplay, procedural pixel textures, 5 distinct crop types, dynamic weather/rain particles, animated irrigation channels, and fair comparison between **Traditional Scheduled Irrigation** and **RC-MBWF**.

> Three.js / React Three Fiber are no longer used in the active 3D scene; the entire game world runs on `@babylonjs/core`.

## Architecture
- `web_simulation/src/game/createTextures.ts` — Procedural stylized canvas textures (grass, tilled dry/moist/wet soil, dirt path, stone, wood, roof, leaves, trunk).
- `web_simulation/src/game/buildEnvironment.ts` — Rolling outer terrain, dirt avenues, stone-bordered water reservoir with animated water level, rustic wooden storage shed, outer fence, layered voxel trees, and collision helper.
- `web_simulation/src/game/buildCrops.ts` — 5 distinct multi-part crop builders (**Wheat**, **Maize**, **Rice**, **Cotton**, **Soybean**) across seedling, developing, mature, water-stressed, and severe-drought states driven strictly by backend data.
- `web_simulation/src/game/weatherSystem.ts` — Dynamic smooth transitions for **Sunny**, **Cloudy**, **Rain** (Babylon `ParticleSystem`), and **Drought**.
- `web_simulation/src/game/playerController.ts` — Unified **FPP + TPP** controller with an animated voxel farmer avatar. Toggling `FPP` ↔ `TPP` preserves exact `(x, y, z)` position, yaw, and full simulation state.
- `web_simulation/src/game/BabylonFarmCanvas.tsx` — Mounts the Babylon `Engine`/`Scene` once, handles picking & updates, and disposes resources cleanly.
- `api/server.py` — Unchanged Python FastAPI bridge exposing deterministic weather scenarios (`drought`, `normal`, `rainy`, `mixed`) and real controllers (`scheduled`, `rc_mbwf`, plus research controllers).

## Quick Start (Windows PowerShell)

**Terminal 1 — Python Backend:**
```powershell
cd D:\Agri\smart_irrigation
.\.venv\Scripts\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Babylon.js Frontend:**
```powershell
cd D:\Agri\smart_irrigation\web_simulation
npm run dev
```
Open `http://localhost:5173`.

## Controls
- **FPP Mode:** Click the field to lock mouse (`ESC` releases) · `WASD` move · `Shift` sprint · `Space` jump.
- **TPP Mode:** Drag mouse to orbit · Scroll wheel to zoom · `WASD` move relative to camera · `Shift` sprint · `Space` jump.
- **Toggle:** Click **FPP / TPP** in the bottom bar (preserves player position & farm state).
- **Minimal UI:** Top pill shows `Weather — Day X`; bottom pill has **Start / Pause**, **Next Day**, **Irrigate**, **Traditional / RC-MBWF** switch, **Weather Scenario**, **Reset**, and **FPP / TPP**. Clicking any field opens a compact card (**Crop / Moisture / Health / Water today**).
