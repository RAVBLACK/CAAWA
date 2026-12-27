# Fabric Java 26.3 Mod Scaffold (4-Plot Prototype)

> **Build status:** Source scaffold only — **not yet compiled or tested inside Minecraft 26.3** because JDK 25, Gradle, and Minecraft 26.3 are not installed in the current environment.

## Target Versions (Verified)
- **Minecraft:** Java Edition `26.3` (*Wilderness Bound*)
- **Fabric Loader:** `0.19.5+`
- **Fabric API:** `0.160.7+26.3`
- **Java:** JDK `25`

## Build & Install Steps
1. Generate a Fabric 26.3 template project from https://fabricmc.net/develop/template/
2. Set in `gradle.properties`:
   - `minecraft_version=26.3`
   - `loader_version=0.19.5`
   - `fabric_api_version=0.160.7+26.3`
3. Copy `src/main/resources/fabric.mod.json` and `src/main/java/org/smartirrigation/bridge/*.java` into the template project.
4. Run `.\gradlew build`.
5. Place the output `.jar` and Fabric API `.jar` into `%APPDATA%\.minecraft\mods\`.
6. Launch Minecraft 26.3, open a singleplayer flat creative world, and run the Python sender:
   ```powershell
   .\.venv\Scripts\python.exe -m minecraft_bridge.mock_demo
   ```

## Block Mapping (4-Plot Prototype)
- **Moisture % → Base Block:**
  - `>= 70%`: Wet `farmland` / `blue_concrete` border
  - `40–69%`: Damp `dirt` / `yellow_concrete` border
  - `< 40%`: Dry `coarse_dirt` / `red_concrete` border
- **Stress → Corner Indicator Wool/Concrete:**
  - `< 0.2`: `lime_concrete`
  - `0.2–0.5`: `yellow_concrete`
  - `> 0.5`: `red_concrete`
- **Crop Type:** `wheat` → `wheat` blocks; `maize` → `sugar_cane` / `bamboo` proxy block (height scales visually)
- **Sensor Confidence:** `< 0.5` places a `tinted_glass` / warning `torch` marker at plot corner
- **Reservoir Tank:** Vertical 3×3 `water` column whose height scales with `reservoir_liters / reservoir_capacity_liters`
