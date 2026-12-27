package org.smartirrigation.bridge;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;

/**
 * Renders the 4-plot prototype and vertical reservoir tank in Minecraft 26.3
 * using native official Mojang mappings (Minecraft 26.1+ unobfuscated API).
 * Origin defaults to (0, 64, 0) in the overworld.
 */
public final class PlotRenderer {
    private static final int ORIGIN_X = 0;
    private static final int ORIGIN_Y = 64;
    private static final int ORIGIN_Z = 0;
    private static final int PLOT_SIZE = 5;
    private static final int GAP = 2;

    private PlotRenderer() {
    }

    public static void renderSnapshot(ServerLevel level, JsonObject snapshot) {
        int day = snapshot.get("day").getAsInt();
        double resLiters = snapshot.get("reservoir_liters").getAsDouble();
        double resCap = snapshot.has("reservoir_capacity_liters")
                ? Math.max(1.0, snapshot.get("reservoir_capacity_liters").getAsDouble())
                : Math.max(1.0, resLiters);

        JsonArray plots = snapshot.getAsJsonArray("plots");
        int limit = Math.min(4, plots.size());
        for (int i = 0; i < limit; i++) {
            JsonObject p = plots.get(i).getAsJsonObject();
            int row = i / 2;
            int col = i % 2;
            int baseX = ORIGIN_X + col * (PLOT_SIZE + GAP);
            int baseZ = ORIGIN_Z + row * (PLOT_SIZE + GAP);
            renderPlot(level, baseX, ORIGIN_Y, baseZ, p);
        }

        renderReservoir(level, ORIGIN_X + 2 * (PLOT_SIZE + GAP) + 2, ORIGIN_Y, ORIGIN_Z, resLiters / resCap);
        Component hud = Component.literal(String.format(
                "Irrigation Twin | Day %d | Reservoir: %.0f / %.0f L", day, resLiters, resCap));
        level.players().forEach(player -> player.displayClientMessage(hud, true));
    }

    private static void renderPlot(ServerLevel level, int baseX, int baseY, int baseZ, JsonObject plot) {
        String crop = plot.get("crop").getAsString();
        double moisturePct = plot.get("moisture_pct").getAsDouble();
        double stress = plot.get("stress").getAsDouble();
        double confidence = plot.get("sensor_confidence").getAsDouble();

        BlockState soilState = moisturePct >= 70.0
                ? Blocks.FARMLAND.defaultBlockState()
                : (moisturePct >= 40.0 ? Blocks.DIRT.defaultBlockState() : Blocks.COARSE_DIRT.defaultBlockState());

        BlockState borderState = stress > 0.50
                ? Blocks.REDSTONE_BLOCK.defaultBlockState()
                : (stress >= 0.20 ? Blocks.GOLD_BLOCK.defaultBlockState() : Blocks.EMERALD_BLOCK.defaultBlockState());

        BlockState cropState = "maize".equalsIgnoreCase(crop)
                ? Blocks.SUGAR_CANE.defaultBlockState()
                : Blocks.WHEAT.defaultBlockState();

        for (int dx = 0; dx < PLOT_SIZE; dx++) {
            for (int dz = 0; dz < PLOT_SIZE; dz++) {
                boolean isBorder = dx == 0 || dz == 0 || dx == PLOT_SIZE - 1 || dz == PLOT_SIZE - 1;
                BlockPos pos = new BlockPos(baseX + dx, baseY, baseZ + dz);
                level.setBlockAndUpdate(pos, isBorder ? borderState : soilState);
                if (!isBorder) {
                    level.setBlockAndUpdate(pos.above(), cropState);
                }
            }
        }

        // Low sensor confidence warning beacon at corner
        BlockPos markerPos = new BlockPos(baseX, baseY + 1, baseZ);
        level.setBlockAndUpdate(markerPos, confidence < 0.50
                ? Blocks.REDSTONE_TORCH.defaultBlockState()
                : Blocks.SEA_LANTERN.defaultBlockState());
    }

    private static void renderReservoir(ServerLevel level, int baseX, int baseY, int baseZ, double frac) {
        int maxH = 8;
        int filledH = Math.max(0, Math.min(maxH, (int) Math.round(frac * maxH)));
        for (int dy = 1; dy <= maxH; dy++) {
            BlockState fill = dy <= filledH ? Blocks.WATER.defaultBlockState() : Blocks.AIR.defaultBlockState();
            for (int dx = 0; dx < 3; dx++) {
                for (int dz = 0; dz < 3; dz++) {
                    boolean wall = dx == 0 || dz == 0 || dx == 2 || dz == 2;
                    level.setBlockAndUpdate(new BlockPos(baseX + dx, baseY + dy, baseZ + dz),
                            wall ? Blocks.GLASS.defaultBlockState() : fill);
                }
            }
        }
    }
}
