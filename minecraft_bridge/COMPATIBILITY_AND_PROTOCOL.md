# Task 10.0: Minecraft 26.3 Compatibility Report & JSON Bridge Protocol

## 1. Verified Minecraft 26.3 Compatibility

Based on official project sources verified on 2026-12-26:
- **Minecraft version:** Java Edition **26.3** (*Wilderness Bound* game drop)
- **Fabric Loader:** Stable **0.19.5** or newer (`fabricmc.net`)
- **Fabric API:** **0.160.7+26.3** (with newer compatible builds `0.161.0` / `0.163.0` on Modrinth/CurseForge)
- **Java requirement:** **Java 25**
- **Python-native modding:** No established `PyFabric` / `py4mc` ecosystem supports 26.3. **Minescript** supports Fabric/NeoForge scripting on 26.3, while `Fabric Language Python` is a smaller/niche project unsuitable as the primary backbone for scientific research code that depends on NumPy, Pandas, and Matplotlib.

## 2. Architecture Comparison

| Criterion | Option A: Python-Native Mod | Option B: Fabric Java Mod + External Python Bridge *(Recommended)* |
|---|---|---|
| **26.3 Version Compatibility** | Limited / community-maintained | Strong (official Fabric Loader `0.19.5+`, Fabric API `0.160.7+26.3`) |
| **Stability** | Low–Moderate (embedded runtime conflicts) | High (clean JVM ↔ Python separation) |
| **Python Ecosystem Access** | Restricted (NumPy/Pandas often problematic) | Full native Python 3.13+ (`numpy`, `pandas`, `matplotlib`, `pytest`) |
| **Data Exchange Safety** | Direct coupling | Validated newline-delimited JSON over `127.0.0.1` TCP only |
| **Simulation Isolation** | Coupled to Minecraft tick loop | Completely independent; zero changes to CAAWA / optimizer code |
| **Long-Term Maintenance** | Fragile across MC updates | Easy (only thin Java rendering layer updates) |

**Decision:** **Option B (Fabric Java 26.3 visualization mod + Python localhost TCP JSON bridge)**.

## 3. Localhost JSON Communication Protocol (v1.0)

- **Transport:** TCP socket bound strictly to **`127.0.0.1`** (default port **`47110`**) — never bound to `0.0.0.0`.
- **Framing:** UTF-8 newline-delimited JSON (`\n` terminated, max 64 KB per message).
- **Security:** Strict schema validation (rejects unknown keys, negative water, moisture outside `[0, 100]`, stress outside `[0, 1]`, confidence outside `[0, 1]`, or non-numeric values). **No arbitrary code execution or shell/command pass-through.**

### Payload Schema

```json
{
  "protocol_version": "1.0",
  "day": 5,
  "reservoir_liters": 12000.0,
  "reservoir_capacity_liters": 15000.0,
  "plots": [
    {
      "id": 1,
      "crop": "wheat",
      "moisture_pct": 72.0,
      "stress": 0.05,
      "sensor_confidence": 0.90,
      "irrigation_liters": 40.0
    }
  ]
}
```

## 4. Local Environment Status (Verified)

In the current workspace environment:
- `java`: **not found on PATH**
- `javac`: **not found on PATH**
- `gradle`: **not found on PATH**
- `%APPDATA%\.minecraft\versions`: **not found**

**Consequence:** The Python bridge, JSON validator, mock-state sender, simulation snapshot adapter, and loopback TCP receiver are **fully implemented and tested**. The Fabric Java 26.3 mod source scaffold is **provided and documented**, but **has NOT been compiled or visually tested inside Minecraft 26.3** yet.

## 5. Setup Instructions (On User Machine With Java 25 & Minecraft 26.3)

1. Install **JDK 25** (e.g., Eclipse Temurin 25) and verify `java -version` shows `25.x`.
2. Install **Fabric Loader 0.19.5+** for Minecraft **26.3** via the official Fabric installer.
3. Place **Fabric API 0.160.7+26.3** in `%APPDATA%\.minecraft\mods\`.
4. Copy `minecraft_bridge/fabric_mod/` into a Gradle Fabric 26.3 project generated from the official Fabric Example Mod template (`fabricmc.net/develop/template`), update `gradle.properties` to `minecraft_version=26.3`, `loader_version=0.19.5`, `fabric_api_version=0.160.7+26.3`, and run:
   ```powershell
   .\gradlew build
   ```
5. Drop the built `.jar` from `build/libs/` into `%APPDATA%\.minecraft\mods\`.
6. Launch Minecraft 26.3 (singleplayer creative flat world), then run the Python bridge:
   ```powershell
   .\.venv\Scripts\python.exe -m minecraft_bridge.mock_demo
   ```
