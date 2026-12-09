#include "tree_placement.h"

#include <algorithm>
#include <cmath>

#include "../noise.h"
#include "../world.h"

namespace {

constexpr int TREE_CELL = 7;
constexpr int BUSH_CELL = 4;
// The old generator used 6-block cells; scale the chance per 7-block cell so
// the number of trees per area stays about the same after spacing thins them.
constexpr float TREE_DENSITY_SCALE = 1.75f;
constexpr float GIANT_SPACING = 1.6f;

inline int floorDiv(int a, int b) { return (a >= 0) ? a / b : -((-a + b - 1) / b); }

float bandFit(float v, const TreeRange& r, float soft) {
    return smoothstepf(r.lo - soft, r.lo + soft, v) * (1.0f - smoothstepf(r.hi - soft, r.hi + soft, v));
}

float gauss(float v, float centre, float width) {
    float d = (v - centre) / std::max(width, 1e-3f);
    return std::exp(-d * d);
}

struct Candidate {
    int x = 0, z = 0, groundY = 0;
    uint8_t species = 0;
    uint32_t seed = 0;
    float priority = 0;
    float spacing = 0;
    bool giant = false;
};

// The tree cell (gx, gz) offers at most one candidate, before spacing.
bool treeCandidate(int gx, int gz, bool allowRaise, Candidate& c) {
    uint32_t h = hash2i(gx, gz, 977);
    c.x = gx * TREE_CELL + 1 + (int)(h % 5);
    c.z = gz * TREE_CELL + 1 + (int)((h >> 8) % 5);
    float forest = forestDensity((float)c.x, (float)c.z);
    if ((float)((h >> 16) & 0xFF) / 255.0f > (0.03f + 0.38f * forest) * TREE_DENSITY_SCALE)
        return false;
    int top = grassTopY(c.x, c.z, allowRaise);
    if (top < 0)
        return false;
    c.groundY = top + 1;

    TreeBiome b = sampleTreeBiome(c.x, c.z, c.groundY);
    // Squaring the suitabilities lets the best-suited species dominate, so
    // forests read as oak woods, birch groves or maple stands rather than an
    // even mix.
    float scores[TREE_SPECIES_COUNT] = {};
    float total = 0, raw = 0;
    for (int s = 0; s < TREE_SPECIES_COUNT; ++s) {
        if (treeSpecies(s).form == TreeForm::Bush) continue;
        float v = treeSuitability(s, b);
        raw += v;
        scores[s] = v * v;
        total += scores[s];
    }
    if (raw < 0.02f) // nothing wants to grow here
        return false;
    float pick = hash01(gx, gz, 1601) * total;
    int chosen = -1;
    for (int s = 0; s < TREE_SPECIES_COUNT; ++s) {
        if (scores[s] <= 0) continue;
        chosen = s;
        if (pick < scores[s]) break;
        pick -= scores[s];
    }
    c.species = (uint8_t)chosen;
    c.seed = hash2i(gx, gz, 1777);
    c.priority = hash01(gx, gz, 1789);
    c.giant = treeRollsGiant(c.species, c.seed);
    c.spacing = treeSpecies(c.species).minSpacing * (c.giant ? GIANT_SPACING : 1.0f);
    return true;
}

// A candidate survives unless a nearby candidate with higher priority sits
// closer than either tree's spacing. Neighbours are judged as candidates (not
// survivors), so the rule never recurses and every chunk agrees on it.
bool treeSurvives(int gx, int gz, const Candidate& c, bool allowRaise) {
    const int r = 2; // spacing <= ~10 blocks needs two cells of neighbours
    for (int dz = -r; dz <= r; ++dz)
        for (int dx = -r; dx <= r; ++dx) {
            if (!dx && !dz) continue;
            Candidate o;
            if (!treeCandidate(gx + dx, gz + dz, allowRaise, o)) continue;
            float need = std::max(c.spacing, o.spacing);
            float ddx = (float)(o.x - c.x), ddz = (float)(o.z - c.z);
            if (ddx * ddx + ddz * ddz >= need * need) continue;
            if (o.priority > c.priority || (o.priority == c.priority && (dz > 0 || (dz == 0 && dx > 0))))
                return false;
        }
    return true;
}

} // namespace

TreeBiome sampleTreeBiome(int wx, int wz, int groundY) {
    TreeBiome b;
    float x = (float)wx, z = (float)wz;
    b.temperature = clampf(0.55f + 0.45f * fbm2(x * 0.0035f + 11.0f, z * 0.0035f - 7.0f, 2, 401) -
                               ((float)groundY - 55.0f) * 0.014f,
                           0.0f, 1.0f);
    b.moisture = clampf(0.5f + 0.55f * fbm2(x * 0.005f, z * 0.005f, 2, 409), 0.0f, 1.0f);
    b.forest = forestDensity(x, z);
    b.groundY = groundY;
    return b;
}

float treeSuitability(int species, const TreeBiome& b) {
    const TreeSpecies& sp = treeSpecies(species);
    return sp.weight * gauss(b.temperature, sp.temperature, sp.temperatureWidth) *
           gauss(b.moisture, sp.moisture, sp.moistureWidth) * bandFit((float)b.groundY, sp.altitude, 3.0f);
}

void placeTrees(int x0, int z0, int x1, int z1, bool allowRaise, TreeCache& cache, std::vector<PlacedTree>& out) {
    // Trees: gather a margin wider than the area so bushes near the edge can
    // still see the crowns of trees rooted outside it.
    struct Kept {
        Candidate c;
        float crown; // horizontal crown radius
    };
    std::vector<Kept> trees;
    const int m = TREE_REACH;
    int gx0 = floorDiv(x0 - m - 6, TREE_CELL), gx1 = floorDiv(x1 + m, TREE_CELL);
    int gz0 = floorDiv(z0 - m - 6, TREE_CELL), gz1 = floorDiv(z1 + m, TREE_CELL);
    for (int gz = gz0; gz <= gz1; ++gz)
        for (int gx = gx0; gx <= gx1; ++gx) {
            Candidate c;
            if (!treeCandidate(gx, gz, allowRaise, c)) continue;
            if (c.x < x0 - m || c.x >= x1 + m || c.z < z0 - m || c.z >= z1 + m) continue;
            if (!treeSurvives(gx, gz, c, allowRaise)) continue;
            TreeKey key{c.species, c.seed, c.x, c.groundY, c.z};
            const TreeSkeleton& t = cache.get(key);
            float crown = 0.5f * std::min(t.boundsMax.x - t.boundsMin.x, t.boundsMax.z - t.boundsMin.z);
            trees.push_back({c, crown});
            if (c.x >= x0 && c.x < x1 && c.z >= z0 && c.z < z1) out.push_back({key, c.giant});
        }

    // Bushes: favour forest edges and clearings, stay out of tree crowns.
    int bx0 = floorDiv(x0, BUSH_CELL), bx1 = floorDiv(x1 - 1, BUSH_CELL);
    int bz0 = floorDiv(z0, BUSH_CELL), bz1 = floorDiv(z1 - 1, BUSH_CELL);
    for (int bz = bz0; bz <= bz1; ++bz)
        for (int bx = bx0; bx <= bx1; ++bx) {
            uint32_t h = hash2i(bx, bz, 1531);
            int x = bx * BUSH_CELL + (int)(h % BUSH_CELL);
            int z = bz * BUSH_CELL + (int)((h >> 8) % BUSH_CELL);
            if (x < x0 || x >= x1 || z < z0 || z >= z1) continue;
            float forest = forestDensity((float)x, (float)z);
            float edge = (forest - 0.3f) / 0.15f;
            float chance = 0.01f + 0.16f * std::exp(-edge * edge);
            if ((float)((h >> 16) & 0xFF) / 255.0f > chance) continue;
            int top = grassTopY(x, z, allowRaise);
            if (top < 0) continue;
            TreeBiome b = sampleTreeBiome(x, z, top + 1);
            if (hash01(bx, bz, 1543) > std::min(1.0f, treeSuitability(TREE_BUSH, b) * 1.5f)) continue;
            bool shaded = false;
            for (const Kept& k : trees) {
                float dx = (float)(k.c.x - x), dz = (float)(k.c.z - z);
                float r = k.crown * 0.8f + 0.5f;
                if (dx * dx + dz * dz < r * r) {
                    shaded = true;
                    break;
                }
            }
            if (!shaded) out.push_back({TreeKey{TREE_BUSH, hash2i(bx, bz, 1553), x, top + 1, z}, false});
        }
}
