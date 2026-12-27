package org.smartirrigation.bridge;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerLifecycleEvents;
import net.fabricmc.fabric.api.event.lifecycle.v1.ServerTickEvents;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerLevel;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.Set;
import java.util.concurrent.ConcurrentLinkedQueue;

/**
 * Localhost-only TCP JSON bridge mod for Minecraft 26.3 (Fabric).
 * Binds strictly to 127.0.0.1:47110, validates incoming v1.0 JSON frames,
 * and queues updates to be applied safely on the main Minecraft server thread.
 *
 * No command execution or arbitrary remote code is permitted.
 */
public class SmartIrrigationBridgeMod implements ModInitializer {
    public static final String MOD_ID = "smart_irrigation_bridge";
    public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);
    public static final int PORT = 47110;
    public static final int MAX_BYTES = 65536;
    private static final Set<String> ALLOWED_CROPS = Set.of("wheat", "maize");

    private final ConcurrentLinkedQueue<JsonObject> pendingUpdates = new ConcurrentLinkedQueue<>();
    private volatile boolean running = false;
    private volatile ServerSocket serverSocket;
    private Thread listenerThread;

    @Override
    public void onInitialize() {
        ServerLifecycleEvents.SERVER_STARTED.register(this::startListener);
        ServerLifecycleEvents.SERVER_STOPPING.register(this::stopListener);
        ServerTickEvents.END_SERVER_TICK.register(this::applyPendingUpdates);
        LOGGER.info("SmartIrrigationBridgeMod initialized (localhost port {})", PORT);
    }

    private void startListener(MinecraftServer server) {
        stopListener(server);
        running = true;
        listenerThread = new Thread(() -> {
            try {
                // Strictly bind to loopback only (127.0.0.1)
                serverSocket = new ServerSocket(PORT, 8, InetAddress.getLoopbackAddress());
                LOGGER.info("Bridge listening on 127.0.0.1:{}", PORT);
                while (running) {
                    try (Socket client = serverSocket.accept()) {
                        client.setSoTimeout(2000);
                        BufferedReader reader = new BufferedReader(
                                new InputStreamReader(client.getInputStream(), StandardCharsets.UTF_8));
                        BufferedWriter writer = new BufferedWriter(
                                new OutputStreamWriter(client.getOutputStream(), StandardCharsets.UTF_8));

                        String line = reader.readLine();
                        if (line == null || line.length() > MAX_BYTES) {
                            sendJson(writer, "{\"status\":\"error\",\"error\":\"invalid_length\"}");
                            continue;
                        }
                        JsonObject obj;
                        try {
                            JsonElement parsed = JsonParser.parseString(line);
                            if (!parsed.isJsonObject()) {
                                sendJson(writer, "{\"status\":\"error\",\"error\":\"root_not_object\"}");
                                continue;
                            }
                            obj = parsed.getAsJsonObject();
                        } catch (Exception parseEx) {
                            sendJson(writer, "{\"status\":\"error\",\"error\":\"malformed_json\"}");
                            continue;
                        }

                        if (!isValidPayload(obj)) {
                            sendJson(writer, "{\"status\":\"error\",\"error\":\"schema_validation_failed\"}");
                            continue;
                        }
                        pendingUpdates.offer(obj);
                        int day = obj.get("day").getAsInt();
                        int count = obj.getAsJsonArray("plots").size();
                        sendJson(writer, "{\"status\":\"ok\",\"day\":" + day + ",\"plots_applied\":" + count + "}");
                    } catch (IOException ex) {
                        if (running) {
                            LOGGER.warn("Bridge client connection error: {}", ex.getMessage());
                        }
                    }
                }
            } catch (IOException ex) {
                if (running) {
                    LOGGER.error("Bridge listener failed: {}", ex.getMessage());
                }
            }
        }, "smart-irrigation-bridge-listener");
        listenerThread.setDaemon(true);
        listenerThread.start();
    }

    private void stopListener(MinecraftServer server) {
        running = false;
        ServerSocket sock = serverSocket;
        serverSocket = null;
        if (sock != null) {
            try {
                sock.close();
            } catch (IOException ignored) {
            }
        }
        if (listenerThread != null) {
            try {
                listenerThread.join(1000);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
            listenerThread = null;
        }
        pendingUpdates.clear();
    }

    private void applyPendingUpdates(MinecraftServer server) {
        ServerLevel overworld = server.overworld();
        if (overworld == null) {
            return;
        }
        JsonObject update;
        while ((update = pendingUpdates.poll()) != null) {
            PlotRenderer.renderSnapshot(overworld, update);
        }
    }

    private static void sendJson(BufferedWriter writer, String jsonLine) throws IOException {
        writer.write(jsonLine);
        writer.write('\n');
        writer.flush();
    }

    private static boolean isFiniteInRange(JsonObject obj, String key, double min, double max) {
        if (!obj.has(key) || !obj.get(key).isJsonPrimitive() || !obj.get(key).getAsJsonPrimitive().isNumber()) {
            return false;
        }
        double val = obj.get(key).getAsDouble();
        return Double.isFinite(val) && val >= min && val <= max;
    }

    private boolean isValidPayload(JsonObject obj) {
        try {
            if (!obj.has("day") || !obj.has("reservoir_liters") || !obj.has("plots")) {
                return false;
            }
            if (!isFiniteInRange(obj, "day", 0, Integer.MAX_VALUE)) {
                return false;
            }
            if (!isFiniteInRange(obj, "reservoir_liters", 0.0, 1e9)) {
                return false;
            }
            if (!obj.get("plots").isJsonArray()) {
                return false;
            }
            JsonArray plots = obj.getAsJsonArray("plots");
            if (plots.isEmpty() || plots.size() > 64) {
                return false;
            }
            for (JsonElement elem : plots) {
                if (!elem.isJsonObject()) {
                    return false;
                }
                JsonObject p = elem.getAsJsonObject();
                if (!p.has("crop") || !p.get("crop").isJsonPrimitive()) {
                    return false;
                }
                if (!ALLOWED_CROPS.contains(p.get("crop").getAsString().toLowerCase())) {
                    return false;
                }
                if (!isFiniteInRange(p, "moisture_pct", 0.0, 100.0)
                        || !isFiniteInRange(p, "stress", 0.0, 1.0)
                        || !isFiniteInRange(p, "sensor_confidence", 0.0, 1.0)
                        || !isFiniteInRange(p, "irrigation_liters", 0.0, 1e8)) {
                    return false;
                }
            }
            return true;
        } catch (RuntimeException ex) {
            return false;
        }
    }
}
