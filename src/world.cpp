#include "world.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <atomic>

#include "noise.h"
#include "trees/tree_placement.h"
#include "trees/tree_voxelize.h"

// ---------------------------------------------------------------- terrain --

namespace {
struct RidgePoint {
    float x, z, elevation;
};

// Hand-place the skyline beyond the starting clearing. The same continuous
// surface supplies the silhouettes, snow line, block picking and terrain edits.
float mountainRange(float x, float z, float base) {
    static constexpr RidgePoint crest[] = {{-111, -388, 58}, {-88, -392, 86}, {-73, -383, 72}, {-57, -391, 96},
                                           {-44, -381, 78},  {-31, -385, 88}, {-20, -394, 99}, {-5, -386, 77},
                                           {7, -382, 89},    {18, -377, 76},  {34, -388, 96},  {52, -380, 72},
                                           {77, -386, 56}};
    if (x <= crest[0].x || x >= crest[std::size(crest) - 1].x || z < -435 || z > -321)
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

float sampleHeight(float x, float z, bool &mountain) {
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
SurfaceInfo surfaceFromCorners(const float H[4], bool allowRaise, bool mountain) {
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

SurfaceInfo surfaceAt(int wx, int wz, bool allowRaise) {
    float H[4];
    bool mountain = false;
    for (int i = 0; i < 4; ++i) {
        bool raised;
        H[i] = sampleHeight(float(wx + (i & 1)), float(wz + (i >> 1)), raised);
        mountain |= raised;
    }
    return surfaceFromCorners(H, allowRaise, mountain);
}

inline int floorDiv(int a, int b) { return (a >= 0) ? a / b : -((-a + b - 1) / b); }

void plantTrees(Chunk &c, bool allowRaise) {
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
            float forest = forestDensity((float)tx, (float)tz);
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

} // namespace

float terrainHeight(float x, float z) {
    bool mountain;
    return sampleHeight(x, z, mountain);
}

int grassTopY(int wx, int wz, bool allowRaise) {
    SurfaceInfo s = surfaceAt(wx, wz, allowRaise);
    return s.block == GRASS ? s.topY : -1;
}

float forestDensity(float x, float z) {
    // Large woodlands separated by open plains (about half the map is open).
    return smoothstepf(0.0f, 0.32f, fbm2(x * 0.0065f, z * 0.0065f, 2, 131));
}

// ------------------------------------------------------------------ world --

Chunk *World::find(int cx, int cz) const {
    auto it = chunks.find(chunkKey(cx, cz));
    return it == chunks.end() ? nullptr : it->second.get();
}

Chunk *World::generate(int cx, int cz) {
    if (Chunk *existing = find(cx, cz))
        return existing;
    auto owned = std::make_unique<Chunk>();
    Chunk &c = *owned;
    static std::atomic<uint64_t> nextIdentity{1};
    c.identity = nextIdentity.fetch_add(1, std::memory_order_relaxed);
    c.cx = cx;
    c.cz = cz;
    c.blocks.assign((size_t)CHUNK_SIZE * CHUNK_SIZE * CHUNK_HEIGHT, AIR);

    int x0 = cx * CHUNK_SIZE, z0 = cz * CHUNK_SIZE;
    bool rangeCorner[CORNERS * CORNERS];
    for (int z = 0; z < CORNERS; ++z)
        for (int x = 0; x < CORNERS; ++x)
            c.cornerH[z * CORNERS + x] = sampleHeight(float(x0 + x), float(z0 + z), rangeCorner[z * CORNERS + x]);

    for (int z = 0; z < CHUNK_SIZE; ++z)
        for (int x = 0; x < CHUNK_SIZE; ++x) {
            float H[4] = {c.cornerH[z * CORNERS + x], c.cornerH[z * CORNERS + x + 1],
                          c.cornerH[(z + 1) * CORNERS + x], c.cornerH[(z + 1) * CORNERS + x + 1]};
            float mnH = std::min(std::min(H[0], H[1]), std::min(H[2], H[3]));
            float mxH = std::max(std::max(H[0], H[1]), std::max(H[2], H[3]));
            int k = z * CORNERS + x;
            bool mountain =
                rangeCorner[k] || rangeCorner[k + 1] || rangeCorner[k + CORNERS] || rangeCorner[k + CORNERS + 1];
            c.mountain[z * CHUNK_SIZE + x] = mountain || ((mxH - mnH) > 1.8f);
            SurfaceInfo s = surfaceFromCorners(H, settings.allowRaise, mountain);
            uint8_t sub = (s.block == GRASS) ? (uint8_t)DIRT : (s.block == SNOW ? (uint8_t)STONE : s.block);
            for (int y = 0; y <= s.topY; ++y) {
                uint8_t b = STONE;
                if (y == s.topY)
                    b = sub;
                else if (y >= s.topY - 3)
                    b = sub;
                c.set(x, y, z, b);
            }
            c.finish[z * CHUNK_SIZE + x] = s.block == GRASS ? 1 : (s.block == SNOW ? 2 : 0);
            c.shapedY[z * CHUNK_SIZE + x] = (int16_t)s.topY;
        }

    if (settings.legacyTrees) {
        plantTrees(c, settings.allowRaise);
    } else {
        // Every tree rooted within TREE_REACH of this chunk may reach into it.
        std::vector<PlacedTree> placed;
        placeTrees(x0 - TREE_REACH, z0 - TREE_REACH, x0 + CHUNK_SIZE + TREE_REACH, z0 + CHUNK_SIZE + TREE_REACH,
                   settings.allowRaise, trees, placed);
        for (const PlacedTree& p : placed) {
            const TreeSkeleton& t = trees.get(p.key);
            if (t.boundsMax.x < (float)x0 || t.boundsMin.x >= (float)(x0 + CHUNK_SIZE) ||
                t.boundsMax.z < (float)z0 || t.boundsMin.z >= (float)(z0 + CHUNK_SIZE))
                continue;
            voxelizeTree(t, c);
            c.treeKeys.push_back(p.key);
        }
    }

    Chunk *raw = owned.get();
    chunks[chunkKey(cx, cz)] = std::move(owned);
    return raw;
}

uint8_t World::getBlock(int x, int y, int z) const {
    if (y < 0 || y >= CHUNK_HEIGHT)
        return AIR;
    Chunk *c = find(x >> 4, z >> 4);
    return c ? c->get(x & 15, y, z & 15) : (uint8_t)AIR;
}

ColumnShape World::columnShape(int x, int z) const {
    ColumnShape s;
    if (!settings.smoothing)
        return s;
    Chunk *c = find(x >> 4, z >> 4);
    if (!c)
        return s;
    int lx = x & 15, lz = z & 15;
    int sy = c->shapedY[lz * CHUNK_SIZE + lx];
    if (sy < 0)
        return s;
    float H[4], target[4];
    for (int i = 0; i < 4; ++i) {
        int ox = i & 1, oz = i >> 1;
        H[i] = c->cornerH[(lz + oz) * CORNERS + lx + ox];
        // The (up to) four columns that share this lattice corner.
        float lower = 0, upper = float(CHUNK_HEIGHT);
        for (int qz = z + oz - 1; qz <= z + oz; ++qz)
            for (int qx = x + ox - 1; qx <= x + ox; ++qx) {
                const Chunk *neighbor = find(qx >> 4, qz >> 4);
                if (!neighbor)
                    continue;
                int column = (qz & 15) * CHUNK_SIZE + (qx & 15);
                int floor = neighbor->shapedY[column];
                if (floor < 0)
                    continue;
                lower = std::max(lower, float(floor));
                if (!settings.allowRaise || !neighbor->mountain[column])
                    upper = std::min(upper, floor + settings.maxTop());
            }
        target[i] = clampf(H[i], std::min(lower, upper), std::max(lower, upper));
    }
    // A mountain column may span several block levels on a steep face.
    // Both sides of an edge still resolve the identical world-space corner.
    float limit =
        settings.allowRaise && c->mountain[lz * CHUNK_SIZE + lx] ? float(CHUNK_HEIGHT - sy) : settings.maxTop();
    computeShape(target, H, sy, limit, s);
    return s;
}

void World::blockTopHeights(int x, int y, int z, float out[4]) const {
    const ColumnShape shape = columnShape(x, z);
    for (int i = 0; i < 4; ++i)
        out[i] = shape.shapedY == y ? shape.h[i] : 1.f;
}
