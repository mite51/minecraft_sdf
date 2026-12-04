// Procedural 16x16 block textures, so the project needs no asset files.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

#include "blocks.h"
#include "noise.h"

constexpr int TEX_SIZE = 16;

// Returns TEX_COUNT RGBA8 images of TEX_SIZE x TEX_SIZE, back to back. Row 0 is the top.
inline std::vector<uint8_t> generateBlockTextures() {
    std::vector<uint8_t> data((size_t)TEX_COUNT * TEX_SIZE * TEX_SIZE * 4);
    auto put = [&](int layer, int x, int y, float r, float g, float b) {
        auto to8 = [](float v) { return (uint8_t)(v < 0 ? 0 : (v > 1 ? 255 : (int)(v * 255.0f + 0.5f))); };
        uint8_t* p = &data[(((size_t)layer * TEX_SIZE + y) * TEX_SIZE + x) * 4];
        p[0] = to8(r); p[1] = to8(g); p[2] = to8(b); p[3] = 255;
    };
    auto rnd = [](int x, int y, uint32_t seed) { return hash01(x, y, seed); };

    for (int y = 0; y < TEX_SIZE; ++y)
        for (int x = 0; x < TEX_SIZE; ++x) {
            // Dirt (also the base of the grass side).
            float d = 0.82f + 0.30f * rnd(x, y, 1);
            if (rnd(x, y, 2) > 0.90f) d *= 0.72f;
            float dirt[3] = {0.52f * d, 0.37f * d, 0.25f * d};
            put(TEX_DIRT, x, y, dirt[0], dirt[1], dirt[2]);

            // Grass.
            float g = 0.80f + 0.36f * rnd(x, y, 3);
            float grass[3] = {0.33f * g, 0.60f * g, 0.22f * g};
            put(TEX_GRASS_TOP, x, y, grass[0], grass[1], grass[2]);
            int fringe = 2 + (int)(rnd(x, 0, 4) * 3.0f); // ragged edge, 2-4 pixels deep
            if (y < fringe) put(TEX_GRASS_SIDE, x, y, grass[0], grass[1], grass[2]);
            else put(TEX_GRASS_SIDE, x, y, dirt[0], dirt[1], dirt[2]);

            // Stone: grey with soft darker blotches.
            float blotch = 0.5f + 0.5f * perlin2(x * 0.35f, y * 0.35f, 5);
            float s = 0.48f + 0.16f * blotch + 0.08f * rnd(x, y, 6);
            put(TEX_STONE, x, y, s, s, s * 1.03f);

            // Sand.
            float sd = 0.90f + 0.14f * rnd(x, y, 7);
            put(TEX_SAND, x, y, 0.86f * sd, 0.79f * sd, 0.56f * sd);

            // Log: vertical bark streaks on the side, rings on the ends.
            float bark = 0.75f + 0.25f * rnd(x, y / 4, 8) + 0.12f * rnd(x, y, 9);
            if (rnd(x, 0, 10) > 0.7f) bark *= 0.78f;
            put(TEX_LOG_SIDE, x, y, 0.40f * bark, 0.29f * bark, 0.17f * bark);
            float dx = x - 7.5f, dy = y - 7.5f;
            float ring = std::max(std::fabs(dx), std::fabs(dy));
            float rc = (ring > 6.9f) ? 0.55f : (((int)ring % 2) ? 0.92f : 1.08f);
            rc *= 0.94f + 0.10f * rnd(x, y, 11);
            put(TEX_LOG_TOP, x, y, 0.66f * rc, 0.52f * rc, 0.31f * rc);

            // Leaves.
            float l = 0.70f + 0.45f * rnd(x, y, 12);
            if (rnd(x, y, 13) > 0.82f) l *= 0.6f;
            put(TEX_LEAVES, x, y, 0.16f * l, 0.42f * l, 0.14f * l);

            // Planks: four boards with seams.
            float pl = 0.92f + 0.12f * rnd(x, y, 14) + 0.06f * rnd(0, y / 4, 15);
            if (y % 4 == 3) pl *= 0.72f;
            if ((x + (y / 4) * 5) % 16 == 0) pl *= 0.80f;
            put(TEX_PLANKS, x, y, 0.74f * pl, 0.58f * pl, 0.35f * pl);

            // Snow.
            float sn = 0.93f + 0.07f * rnd(x, y, 16);
            put(TEX_SNOW, x, y, 0.94f * sn, 0.96f * sn, 1.0f * sn);

            // Brick: 8x4 bricks, offset every other row.
            int row = y / 4;
            int bx = (x + (row % 2) * 4) % 8;
            bool mortar = (y % 4 == 3) || (bx == 7);
            float br = 0.88f + 0.20f * rnd(x, y, 17) + 0.10f * rnd((x + (row % 2) * 4) / 8, row, 18);
            if (mortar) put(TEX_BRICK, x, y, 0.72f, 0.70f, 0.66f);
            else put(TEX_BRICK, x, y, 0.62f * br, 0.26f * br, 0.20f * br);
        }
    return data;
}
