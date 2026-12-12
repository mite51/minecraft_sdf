#pragma once
#include "world.h"
#include "noise.h"

namespace SourceColumns {
struct RidgePoint {
    float x, z, elevation;
};

// Hand-place the skyline beyond the starting clearing. The same continuous
// surface supplies the silhouettes, snow line, block picking and terrain edits.
SOURCE_HD inline float mountainRange(float x, float z, float base) {
    constexpr RidgePoint crest[] = {{-111, -388, 58}, {-88, -392, 86}, {-73, -383, 72}, {-57, -391, 96},
                                           {-44, -381, 78},  {-31, -385, 88}, {-20, -394, 99}, {-5, -386, 77},
                                           {7, -382, 89},    {18, -377, 76},  {34, -388, 96},  {52, -380, 72},
                                           {77, -386, 56}};
    if (x <= crest[0].x || x >= crest[(sizeof(crest) / sizeof(crest[0])) - 1].x || z < -435 || z > -321)
        return base;
    size_t i = 1;
    while (x > crest[i].x)
        ++i;
    const auto &left = crest[i - 1];
    const auto &right = crest[i];
    float t = (x - left.x) / (right.x - left.x);
    float ridgeZ = lerpf(left.z, right.z, t) + 2.2f * perlin2(x * .08f, 3, 181);
    float flank = z - ridgeZ;
    float width = flank > 0 ? 48.f : 39.f;
    // Broad ribs project down the flanks, fading out at the base and summit.
    float u = std::abs(flank) / width;
    if (u >= 1)
        return base;
    float ribs = fbm2(x * .11f, z * .055f, 3, 157);
    float falloff = (1 - u) * (1 - u) * (1 + u);
    float ends = smoothstepf(-111, -91, x) * (1 - smoothstepf(57, 77, x));
    float summit = lerpf(left.elevation, right.elevation, t) + 1.8f * perlin2(x * .17f, z * .14f, 167);
    return base + ends * falloff * std::max(0.f, summit - base) * (1 + 1.25f * u * ribs);
}

SOURCE_HD inline float sampleHeight(float x, float z, bool &mountain) {
    float continent = fbm2(x * 0.0022f, z * 0.0022f, 3, 11);
    float hills = fbm2(x * 0.009f, z * 0.009f, 4, 23);
    float knolls = fbm2(x * 0.024f, z * 0.024f, 3, 29);
    float detail = fbm2(x * 0.06f, z * 0.06f, 2, 37);
    float mountainMask = smoothstepf(-0.05f, 0.40f, fbm2(x * 0.0021f + 40.0f, z * 0.0021f - 17.0f, 2, 53));
    float ridge = 1.0f - std::fabs(fbm2(x * 0.0065f, z * 0.0065f, 4, 71));
    ridge = ridge * ridge * ridge;
    float h =
        47.0f + continent * 18.0f + hills * 13.0f + knolls * 4.5f + detail * 0.8f + mountainMask * ridge * 50.0f;
    float height = mountainRange(x, z, h);
    mountain = height > h;
    return clampf(height, 4.0f, (float)CHUNK_HEIGHT - 12.0f);
}

struct SurfaceInfo {
    int topY;
    uint8_t block;
};

// Picks which block level carries the heightmap for a column, given the four
// corner heights, and what that block is made of.
SOURCE_HD inline SurfaceInfo surfaceFromCorners(const float H[4], bool allowRaise, bool mountain) {
    float mn = std::min(std::min(H[0], H[1]), std::min(H[2], H[3]));
    float mx = std::max(std::max(H[0], H[1]), std::max(H[2], H[3]));
    float avg = (H[0] + H[1] + H[2] + H[3]) * 0.25f;
    // Lowest level that keeps the lowest corner at least MIN_BLOCK_HEIGHT thick...
    int byMin = (int)std::floor(mn - MIN_BLOCK_HEIGHT);
    // ...but never so low that the highest corner would exceed the allowed top.
    int byMax = (int)std::ceil(mx - (allowRaise ? 1.0f : 0.0f)) - 1;
    float slope = mx - mn;
    // Allow steep procedural alpine cliffs (not just the hand-placed skyline) to span continuously
    // without tearing into clamped 2-block sawtooth steps.
    bool continuousSteep = mountain || (slope > 1.8f);
    SurfaceInfo s;
    s.topY = std::max(1, std::min(continuousSteep && allowRaise ? byMin : std::max(byMin, byMax), CHUNK_HEIGHT - 2));
    if (avg < 38.0f)
        s.block = SAND;
    else if (mountain && avg > 87.0f && slope < 2.2f)
        s.block = SNOW;
    else if (slope > 1.5f)
        s.block = STONE;
    else if (avg > 94.0f)
        s.block = SNOW;
    else if (avg > 82.0f || slope > 1.15f)
        s.block = STONE;
    else
        s.block = GRASS;
    return s;
}


struct ColumnMaterial {
    int16_t top;
    uint8_t subsurface, finish;
    bool steep;
    SOURCE_HD uint8_t blockAt(int y) const {
        if (y > top) return AIR;
        return y >= top - 3 ? subsurface : uint8_t(STONE);
    }
};

SOURCE_HD inline ColumnMaterial classifyColumn(const float heights[4], bool allowRaise, bool mountain) {
    auto surface = surfaceFromCorners(heights, allowRaise, mountain);
    const float low = std::min(std::min(heights[0], heights[1]), std::min(heights[2], heights[3]));
    const float high = std::max(std::max(heights[0], heights[1]), std::max(heights[2], heights[3]));
    return {int16_t(surface.topY), uint8_t(surface.block == GRASS ? DIRT : surface.block == SNOW ? STONE : surface.block),
            uint8_t(surface.block == GRASS ? 1 : surface.block == SNOW ? 2 : 0), mountain || high - low > 1.8f};
}

SOURCE_HD inline float woodland(float x, float z) {
    return smoothstepf(0.0f, 0.32f, fbm2(x * 0.0065f, z * 0.0065f, 2, 131));
}
SOURCE_HD inline SurfaceInfo surfaceAt(int wx, int wz, bool allowRaise) {
    float H[4];
    bool mountain = false;
    for (int i = 0; i < 4; ++i) {
        bool raised;
        H[i] = sampleHeight(float(wx + (i & 1)), float(wz + (i >> 1)), raised);
        mountain |= raised;
    }
    return surfaceFromCorners(H, allowRaise, mountain);
}

SOURCE_HD inline int floorDiv(int a, int b) { return (a >= 0) ? a / b : -((-a + b - 1) / b); }

template<class Grid>
SOURCE_HD void plantTrees(Grid &c, bool allowRaise) {
    const int CELL = 6;
    int x0 = c.cx * CHUNK_SIZE, z0 = c.cz * CHUNK_SIZE;
    int gx0 = floorDiv(x0 - 3, CELL), gx1 = floorDiv(x0 + CHUNK_SIZE + 3, CELL);
    int gz0 = floorDiv(z0 - 3, CELL), gz1 = floorDiv(z0 + CHUNK_SIZE + 3, CELL);
    auto put = [&](int wx, int y, int wz, uint8_t b, bool replace) {
        int lx = wx - x0, lz = wz - z0;
        if (lx < 0 || lx >= CHUNK_SIZE || lz < 0 || lz >= CHUNK_SIZE || y < 0 || y >= CHUNK_HEIGHT)
            return;
        if (replace || c.get(lx, y, lz) == AIR)
            c.set(lx, y, lz, b);
    };
    for (int gz = gz0; gz <= gz1; ++gz)
        for (int gx = gx0; gx <= gx1; ++gx) {
            uint32_t h = hash2i(gx, gz, 977);
            int tx = gx * CELL + 1 + (int)(h % 4), tz = gz * CELL + 1 + (int)((h >> 8) % 4);
            float forest = woodland((float)tx, (float)tz);
            if ((float)((h >> 16) & 0xFF) / 255.0f > 0.03f + 0.38f * forest)
                continue;
            SurfaceInfo s = surfaceAt(tx, tz, allowRaise);
            if (s.block != GRASS)
                continue;
            int trunk = 4 + (int)((h >> 24) % 3);
            int base = s.topY + 1;
            for (int dy = trunk - 2; dy <= trunk + 1; ++dy) {
                int r = (dy <= trunk - 1) ? 2 : 1;
                for (int dz = -r; dz <= r; ++dz)
                    for (int dx = -r; dx <= r; ++dx) {
                        if (std::abs(dx) == r && std::abs(dz) == r &&
                            (r == 1 ? dy == trunk + 1 : (hash2i(tx + dx, tz + dz + dy * 31, 5) & 1)))
                            continue;
                        put(tx + dx, base + dy, tz + dz, LEAVES, false);
                    }
            }
            for (int dy = 0; dy < trunk; ++dy)
                put(tx, base + dy, tz, LOG, true);
        }
}

}
