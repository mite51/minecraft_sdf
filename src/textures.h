// Procedural 16x16 block textures, so the project needs no asset files.
#pragma once
#include <cmath>
#include <cstdint>
#include <vector>

#include "blocks.h"
#include "noise.h"
#include "trees/tree_textures.h"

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

// Classic 16x16 tree textures: the 8 surface layers in TreeTexLayer order,
// then CARDS_COUNT x TREE_CARD_VARIANTS leaf cards (transparent background).
// Leaf layers are light and nearly grey: each tree's tint supplies the hue.
inline std::vector<uint8_t> generateTreeTextures() {
    std::vector<uint8_t> data((size_t)CLASSIC_TREE_LAYER_COUNT * TEX_SIZE * TEX_SIZE * 4);
    auto put = [&](int layer, int x, int y, float r, float g, float b) {
        auto to8 = [](float v) { return (uint8_t)(v < 0 ? 0 : (v > 1 ? 255 : (int)(v * 255.0f + 0.5f))); };
        uint8_t* p = &data[(((size_t)layer * TEX_SIZE + y) * TEX_SIZE + x) * 4];
        p[0] = to8(r); p[1] = to8(g); p[2] = to8(b); p[3] = 255;
    };
    auto rnd = [](int x, int y, uint32_t seed) { return hash01(x, y, seed); };
    for (int y = 0; y < TEX_SIZE; ++y)
        for (int x = 0; x < TEX_SIZE; ++x) {
            // Oak: deep dark furrows between blocky ridges, a little moss.
            float oak = 0.78f + 0.22f * rnd(x, y / 3, 301) + 0.10f * rnd(x, y, 302);
            bool furrow = rnd(x, 0, 303) > 0.62f || (rnd(x, y / 5, 304) > 0.9f);
            if (furrow) oak *= 0.55f;
            if (furrow && rnd(x, y, 305) > 0.7f) put(TREE_TEX_BARK_OAK, x, y, 0.22f, 0.30f, 0.14f);
            else put(TREE_TEX_BARK_OAK, x, y, 0.38f * oak, 0.30f * oak, 0.22f * oak);

            // Birch: chalky white with short dark horizontal slashes.
            float bw = 0.86f + 0.10f * rnd(x, y, 311);
            int row = y / 3;
            bool slash = (y % 3 == 1) && rnd(x / 3, row, 312) > 0.72f;
            bool patch = rnd(x / 4, y / 4, 313) > 0.93f;
            if (slash || patch) put(TREE_TEX_BARK_BIRCH, x, y, 0.16f, 0.15f, 0.14f);
            else put(TREE_TEX_BARK_BIRCH, x, y, 0.92f * bw, 0.90f * bw, 0.84f * bw);

            // Conifer: reddish plates (offset 4x6 bricks) with dark fissures.
            int pr = y / 6;
            int px = (x + (pr % 2) * 2) % 4;
            bool fissure = (y % 6 == 5) || px == 3;
            float cp = 0.82f + 0.25f * rnd((x + (pr % 2) * 2) / 4, pr, 321) + 0.08f * rnd(x, y, 322);
            if (fissure) put(TREE_TEX_BARK_CONIFER, x, y, 0.20f, 0.15f, 0.13f);
            else put(TREE_TEX_BARK_CONIFER, x, y, 0.55f * cp, 0.32f * cp, 0.20f * cp);

            // Smooth: soft grey-olive, faint vertical cracks and a ring mark.
            float sm = 0.90f + 0.10f * rnd(x, y, 331);
            if (rnd(x, y / 6, 332) > 0.88f) sm *= 0.75f;
            if (y == 11) sm *= 0.85f;
            if (rnd(x, y, 333) > 0.95f) put(TREE_TEX_BARK_SMOOTH, x, y, 0.60f, 0.64f, 0.46f);
            else put(TREE_TEX_BARK_SMOOTH, x, y, 0.50f * sm, 0.50f * sm, 0.44f * sm);

            // End grain: rings around the middle, bark at the rim.
            float dx = x - 7.5f, dy = y - 7.5f;
            float r = std::sqrt(dx * dx + dy * dy);
            float rc = (((int)r) % 2 ? 0.92f : 1.06f) * (0.95f + 0.08f * rnd(x, y, 341));
            bool rim = r > 7.0f;
            if (rim) {
                put(TREE_TEX_ENDGRAIN_LIGHT, x, y, 0.46f, 0.44f, 0.40f);
                put(TREE_TEX_ENDGRAIN_CONIFER, x, y, 0.42f, 0.24f, 0.16f);
            } else {
                put(TREE_TEX_ENDGRAIN_LIGHT, x, y, 0.80f * rc, 0.70f * rc, 0.52f * rc);
                put(TREE_TEX_ENDGRAIN_CONIFER, x, y, 0.82f * rc, 0.58f * rc, 0.30f * rc);
            }

            // Canopies: light, almost grey, with dark gaps.
            float l = 0.70f + 0.40f * rnd(x, y, 351);
            if (rnd(x, y, 352) > 0.80f) l *= 0.45f;
            put(TREE_TEX_CANOPY_BROADLEAF, x, y, 0.60f * l, 0.66f * l, 0.56f * l);
            float n = 0.72f + 0.35f * rnd(x, y / 2, 361); // short vertical needle streaks
            if (rnd(x, y, 362) > 0.78f) n *= 0.45f;
            put(TREE_TEX_CANOPY_NEEDLE, x, y, 0.56f * n, 0.64f * n, 0.60f * n);
        }

    // Leaf cards: one pixel-art leaf or needle sprig per variant.
    for (int sheet = 0; sheet < CARDS_COUNT; ++sheet)
        for (int var = 0; var < TREE_CARD_VARIANTS; ++var) {
            int layer = TREE_TEX_CARDS_BROADLEAF + sheet * TREE_CARD_VARIANTS + var;
            uint8_t* img = &data[(size_t)layer * TEX_SIZE * TEX_SIZE * 4];
            auto px = [&](int x, int y, float r, float g, float b) {
                if (x < 0 || y < 0 || x >= TEX_SIZE || y >= TEX_SIZE) return;
                auto to8 = [](float v) { return (uint8_t)(v < 0 ? 0 : (v > 1 ? 255 : (int)(v * 255.0f + 0.5f))); };
                uint8_t* p = img + ((size_t)y * TEX_SIZE + x) * 4;
                p[0] = to8(r); p[1] = to8(g); p[2] = to8(b); p[3] = 255;
            };
            uint32_t seed = 500u + (uint32_t)(sheet * 16 + var);
            if (sheet == CARDS_NEEDLE) {
                // One sprig: a stem with needles angled up both sides.
                for (int y = 1; y < 16; ++y) {
                    px(8, y, 0.42f, 0.36f, 0.26f);
                    if (y < 14 && y % 2 == var % 2) {
                        float sh = 0.85f + 0.3f * rnd(y, var, seed);
                        int len = 2 + (int)((15 - y) * 0.25f);
                        for (int k = 1; k <= len; ++k) {
                            px(8 - k, y - k / 2, 0.58f * sh, 0.66f * sh, 0.62f * sh);
                            px(8 + k, y - k / 2, 0.58f * sh, 0.66f * sh, 0.62f * sh);
                        }
                    }
                }
                continue;
            }
            // One leaf: a pointed oval (birch narrower, maple wider and lobed)
            // with a darker midrib, stem at the bottom.
            float halfW = sheet == CARDS_BIRCH ? 4.0f : (sheet == CARDS_MAPLE ? 6.5f : 5.0f);
            float lr = sheet == CARDS_MAPLE ? 0.80f : 0.62f, lg = sheet == CARDS_MAPLE ? 0.74f : 0.68f, lb = 0.56f;
            int lean = (int)(rnd(var, sheet, 371) * 3.0f) - 1;
            for (int y = 1; y < 14; ++y) {
                float t = (13.0f - (float)y) / 12.0f; // 0 at the base, 1 at the tip
                float w = halfW * std::sin(3.14159f * std::pow(t, 0.8f));
                if (sheet == CARDS_MAPLE) w *= 0.8f + 0.35f * std::fabs(std::sin(t * 9.0f)); // lobes
                int cx = 8 + (lean * (13 - y)) / 13;
                for (int x = 0; x < 16; ++x) {
                    float d = std::fabs((float)x + 0.5f - (float)cx);
                    if (d > w) continue;
                    float sh = (0.88f + 0.2f * rnd(x, y, seed)) * (x < cx ? 1.06f : 0.92f);
                    if (d < 0.6f) sh *= 0.78f; // midrib
                    px(x, y, lr * sh, lg * sh, lb * sh);
                }
            }
            for (int y = 14; y < 16; ++y) px(8, y, 0.42f, 0.36f, 0.26f); // stem
        }
    // Transparent pixels take the layer's average colour so mips don't darken edges.
    for (int layer = TREE_TEX_CARDS_BROADLEAF; layer < CLASSIC_TREE_LAYER_COUNT; ++layer) {
        uint8_t* img = &data[(size_t)layer * TEX_SIZE * TEX_SIZE * 4];
        int sum[3] = {0, 0, 0}, n = 0;
        for (int i = 0; i < TEX_SIZE * TEX_SIZE; ++i)
            if (img[i * 4 + 3]) {
                for (int c = 0; c < 3; ++c) sum[c] += img[i * 4 + c];
                ++n;
            }
        for (int i = 0; i < TEX_SIZE * TEX_SIZE; ++i)
            if (!img[i * 4 + 3] && n)
                for (int c = 0; c < 3; ++c) img[i * 4 + c] = (uint8_t)(sum[c] / n);
    }
    return data;
}

// Block textures followed by the tree textures: the Classic texture array.
inline std::vector<uint8_t> generateClassicTextures() {
    std::vector<uint8_t> data = generateBlockTextures();
    std::vector<uint8_t> trees = generateTreeTextures();
    data.insert(data.end(), trees.begin(), trees.end());
    return data;
}
constexpr int CLASSIC_LAYER_COUNT = TEX_COUNT + CLASSIC_TREE_LAYER_COUNT;
