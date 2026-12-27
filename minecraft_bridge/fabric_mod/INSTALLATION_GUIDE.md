# Minecraft 1.21.11 In-Game Integration & Testing Guide

**Compiled Mod JAR:** `D:\Agri\smart_irrigation\minecraft_bridge\fabric_mod\build\libs\smart_irrigation_bridge-0.1.0.jar`  
**Target:** Minecraft Java Edition **1.21.11** | Fabric Loader **0.19.5+** | Fabric API **0.141.6+1.21.11** | Java **21+** (builds cleanly with JDK 25)  
**Status:** Ported to Minecraft 1.21.11. Run `.\gradlew.bat clean build` locally, replace the old JAR in `mods\`, and verify in-game.

---

## 1. Install into an Isolated Fabric 1.21.11 Profile

To avoid modifying any existing worlds or profiles:
1. Run the official **Fabric Installer** (`https://fabricmc.net/use/installer/`):
   - Minecraft Version: **`1.21.11`**
   - Loader Version: **`0.19.5`** (or newer)
   - Keep **Create Profile** checked and click **Install**.
2. Open your mods folder (`Win + R` → `%APPDATA%\.minecraft\mods` → Enter). Create the folder if it does not exist.
3. Copy **both** JARs into `%APPDATA%\.minecraft\mods`:
   - `fabric-api-0.141.6+1.21.11.jar`
   - `D:\Agri\smart_irrigation\minecraft_bridge\fabric_mod\build\libs\smart_irrigation_bridge-0.1.0.jar`
   *(Remove any old 26.3 mod JAR and do NOT copy `smart_irrigation_bridge-0.1.0-sources.jar`.)*

---

## 2. Launch a Safe Creative Superflat Test World

1. Open the Minecraft Launcher and select the **`fabric-loader-0.19.5-1.21.11`** profile.
2. Click **Play**.
3. Go to **Singleplayer → Create New World**:
   - Name: `Irrigation_4Plot_Test`
   - Game Mode: **`Creative`**
   - World Type: **`Superflat`** *(More / World tab)*
4. When the world loads, teleport beside the plot origin:
   ```text
   /tp @s -4 68 -4
   ```

---

## 3. Run the Live Python Bridge Demo

Keep Minecraft open inside `Irrigation_4Plot_Test`. In PowerShell:

```powershell
cd D:\Agri\smart_irrigation
.\.venv\Scripts\python.exe -m minecraft_bridge.live_demo
```

*(For headless testing without Minecraft open, use `.\.venv\Scripts\python.exe -m minecraft_bridge.mock_demo`.)*

---

## 4. Expected Visible Results at `(0, 64, 0)`

- **Four rectangular 5×5 plots** arranged in a 2×2 grid.
- **Crop type:** `wheat` blocks vs `sugar_cane` blocks (visual proxy for maize).
- **Soil moisture (center 3×3 soil):**
  - `farmland`: moisture `≥ 70%`
  - `dirt`: moisture `40–69%`
  - `coarse_dirt`: moisture `< 40%`
- **Crop stress (outer 5×5 border):**
  - `emerald_block` (green): stress `< 0.20`
  - `gold_block` (yellow-gold): stress `0.20–0.50`
  - `redstone_block` (red): stress `> 0.50`
- **Sensor confidence (plot corner marker):**
  - `sea_lantern`: reliable (`≥ 0.50`)
  - `redstone_torch`: low confidence warning (`< 0.50`)
- **Reservoir indicator:** 3×3 glass vertical tank next to the plots whose water column height updates with `reservoir_liters / reservoir_capacity_liters`.
- **Simulation day:** Displayed in the bottom **action-bar HUD** (`Irrigation Twin | Day X | Reservoir: ... L`).

---

## 5. Troubleshooting

| Issue | Likely Cause & Fix |
|---|---|
| **Mod fails to load on launch** | Verify both `fabric-api-0.160.7+26.3.jar` and `smart_irrigation_bridge-0.1.0.jar` are in `%APPDATA%\.minecraft\mods`, and Java 25 is selected. Check `%APPDATA%\.minecraft\logs\latest.log`. |
| **Incorrect Minecraft version error** | Confirm the Launcher profile is **`fabric-loader-0.19.5-26.3`** (not 1.21.x or 26.2). |
| **Connection refused / timeout (`127.0.0.1:47110`)** | Ensure the singleplayer world is fully loaded (not paused at the main menu). Search `latest.log` for `Bridge listening on 127.0.0.1:47110`. |
| **No visual updates** | Teleport to `/tp @s -4 68 -4` to inspect `(0, 64, 0)`. Check that `live_demo` printed `status: ok` acks. (Also note: `wheat` may break on `coarse_dirt` / `dirt` in survival/random-tick updates — expected visual quirk of the 4-plot prototype.) |
| **Safe removal** | Close Minecraft and delete `smart_irrigation_bridge-0.1.0.jar` from `%APPDATA%\.minecraft\mods`. |
