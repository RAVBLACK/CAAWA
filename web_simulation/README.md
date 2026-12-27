# Task 15 — Natural First-Person 3D Agricultural Demonstration

A clean, Minecraft-inspired first-person agricultural research farm connected to the real Python `SimulationEngine`. Almost the entire screen is the farm itself, built for faculty presentations comparing **Traditional Scheduled Irrigation** vs. **RC-MBWF** under identical weather.

## What You See
- **20 connected farmland fields** separated by low earthen bunds (no floating plot labels or neon borders).
- **5 distinct crops planted in rows** across 3 visible growth stages driven by backend `growthStage`:
  **Wheat**, **Maize**, **Rice**, **Cotton**, and **Soybean**.
- **Dynamic weather** driven by real backend simulation weather: **Sunny**, **Cloudy**, **Rain** (animated rainfall + darkened soil), and **Drought** (warm dry lighting + yellowing/wilted crops).
- **Minimal UI:**
  - Top-left pill: Weather · Day · Mode (`Traditional` or `RC-MBWF`).
  - Bottom bar: **Start / Pause**, **Next**, **Switch to RC-MBWF / Traditional** (resets identical weather & starting moisture for fair comparison), **Weather Scenario** (`Drought`, `Normal Weather`, `Rainy Period`, `Mixed Demand`), **Reset**, and **Walk / Orbit**.
  - Clicking any field shows a small temporary card: **Crop**, **Moisture** (`Well watered / Moist / Drying / Dry`), **Health** (`Healthy / Growing well / Needs water / Stressed`), and **Water today**. Click elsewhere to close.

## Run in Windows PowerShell

**Terminal 1 — Python Backend:**
```powershell
cd D:\Agri\smart_irrigation
.\.venv\Scripts\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React Frontend:**
```powershell
cd D:\Agri\smart_irrigation\web_simulation
npm run dev
```
Open `http://localhost:5173`. Click the field to enter First-Person mode (`WASD` move · `Shift` sprint · `Space` jump · `ESC` free mouse).

## Quick Presentation Flow
1. Choose **Drought** scenario.
2. Start with **Traditional** and click **Start** (or **Next**) for 5–10 days.
3. Click fields to see plain-language moisture & plant health.
4. Click **Switch to RC-MBWF** (resets identical initial state & weather sequence).
5. Run the same number of days and compare field conditions visually.
