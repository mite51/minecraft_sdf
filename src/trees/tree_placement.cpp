#include "tree_placement.h"

#include <algorithm>
#include <cmath>

#include "../noise.h"
#include "../world.h"

namespace {

constexpr int TREE_CELL = 7;
constexpr int UNDER_CELL = 4;
constexpr int BUSH_CELL = 4;
// The old generator used 6-block cells; scale the chance per 7-block cell so
// the number of trees per area stays about the same after spacing thins them.
constexpr float TREE_DENSITY_SCALE = 1.75f;
// Understory candidates may stand this close to a main tree's trunk, as a
// fraction of its crown radius (they grow up under the crown's edge).
constexpr float UNDER_CROWN_FRACTION = 0.7f;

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
    uint8_t age = AGE_ADULT;
};

// Each species grows in its own stands: a low-frequency patch map per
// species, multiplied by its climate suitability. Stands overlap freely.
float standField(int species, float x, float z) {
    float n = fbm2(x * 0.0075f + 37.1f * (float)species, z * 0.0075f - 19.3f * (float)species, 2, 700u + 13u * (uint32_t)species);
    return smoothstepf(-0.15f, 0.35f, n);
}

// Where a candidate stands: which species, and how deep inside a forest stand
// (0 = open plain or the very edge, 1 = the heart of a stand).
struct Stand {
    int species = -1;
    float depth = 0;
};

Stand standAt(int x, int z, int groundY, float pick01) {
    TreeBiome b = sampleTreeBiome(x, z, groundY);
    float scores[TREE_SPECIES_COUNT] = {};
    float total = 0, best = 0, climateTotal = 0;
    float climate[TREE_SPECIES_COUNT] = {};
    for (int s = 0; s < TREE_SPECIES_COUNT; ++s) {
        if (treeSpecies(s).form == TreeForm::Bush) continue;
        climate[s] = treeSuitability(s, b);
        climateTotal += climate[s];
        float v = climate[s] * standField(s, (float)x, (float)z);
        best = std::max(best, v);
        scores[s] = v * v; // the strongest stand dominates
        total += scores[s];
    }
    Stand st;
    if (climateTotal < 0.02f) return st; // nothing wants to grow here
    if (total < 1e-6f) {
        // Outside every stand: a lone tree takes the best climate fit.
        for (int s = 0; s < TREE_SPECIES_COUNT; ++s) scores[s] = climate[s] * climate[s];
        total = 0;
        for (float v : scores) total += v;
    }
    float pick = pick01 * total;
    for (int s = 0; s < TREE_SPECIES_COUNT; ++s) {
        if (scores[s] <= 0) continue;
        st.species = s;
        if (pick < scores[s]) break;
        pick -= scores[s];
    }
    st.depth = b.forest * smoothstepf(0.03f, 0.45f, best);
    return st;
}

// Chance a 7-block cell keeps its main-layer candidate: rare lone trees on the
// plains, rising to (nearly) every cell in a stand's heart.
float mainChance(float depth) { return depth < 0.04f ? 0.012f : 0.12f + 0.88f * smoothstepf(0.04f, 0.6f, depth); }

// The tree cell (gx, gz) offers at most one candidate, before spacing.
bool treeCandidate(int gx, int gz, bool allowRaise, Candidate& c) {
    uint32_t h = hash2i(gx, gz, 977);
    c.x = gx * TREE_CELL + 1 + (int)(h % 5);
    c.z = gz * TREE_CELL + 1 + (int)((h >> 8) % 5);
    float roll = (float)((h >> 16) & 0xFF) / 255.0f;
    float forest = forestDensity((float)c.x, (float)c.z);
    if (roll > mainChance(forest)) return false; // cheap early out: depth <= forest
    int top = grassTopY(c.x, c.z, allowRaise);
    if (top < 0) return false;
    c.groundY = top + 1;
    Stand st = standAt(c.x, c.z, c.groundY, hash01(gx, gz, 1601));
    if (st.species < 0 || roll > mainChance(st.depth)) return false;
    c.species = (uint8_t)st.species;
    c.seed = hash2i(gx, gz, 1777);
    c.priority = hash01(gx, gz, 1789);
    // Edges are young, hearts are old: large trees only well inside a stand.
    float a = hash01(gx, gz, 1801);
    float d = st.depth;
    float large = treeSpecies(st.species).largeChance * 3.0f * smoothstepf(0.45f, 0.95f, d);
    float young = 0.08f + 0.62f * (1.0f - smoothstepf(0.1f, 0.6f, d));
    c.age = a < large ? AGE_LARGE : (a < large + young ? AGE_YOUNG : AGE_ADULT);
    c.spacing = treeSpacing(c.species, c.age) * lerpf(1.05f, 0.85f, d); // denser deeper in
    return true;
}

// The understory cell (ux, uz) offers at most one sapling / young tree; only
// inside stands, most of all toward their edges where they spread.
bool underCandidate(int ux, int uz, bool allowRaise, Candidate& c) {
    uint32_t h = hash2i(ux, uz, 2011);
    c.x = ux * UNDER_CELL + (int)(h % UNDER_CELL);
    c.z = uz * UNDER_CELL + (int)((h >> 8) % UNDER_CELL);
    float roll = (float)((h >> 16) & 0xFF) / 255.0f;
    auto chance = [](float d) { return d < 0.04f ? 0.0f : 0.06f + 0.28f * std::sin(3.14159f * std::min(1.0f, d * 1.4f)) + 0.08f * d; };
    if (roll > chance(forestDensity((float)c.x, (float)c.z)) + 0.1f) return false;
    int top = grassTopY(c.x, c.z, allowRaise);
    if (top < 0) return false;
    c.groundY = top + 1;
    Stand st = standAt(c.x, c.z, c.groundY, hash01(ux, uz, 2017));
    if (st.species < 0 || roll > chance(st.depth)) return false;
    c.species = (uint8_t)st.species;
    c.seed = hash2i(ux, uz, 2027);
    c.priority = hash01(ux, uz, 2029);
    c.age = hash01(ux, uz, 2039) < 0.35f + 0.35f * (1.0f - st.depth) ? AGE_SAPLING : AGE_YOUNG;
    c.spacing = treeSpacing(c.species, c.age);
    return true;
}

bool underSurvives(int ux, int uz, const Candidate& c, bool allowRaise) {
    for (int dz = -1; dz <= 1; ++dz)
        for (int dx = -1; dx <= 1; ++dx) {
            if (!dx && !dz) continue;
            Candidate o;
            if (!underCandidate(ux + dx, uz + dz, allowRaise, o)) continue;
            float need = std::max(c.spacing, o.spacing);
            float ddx = (float)(o.x - c.x), ddz = (float)(o.z - c.z);
            if (ddx * ddx + ddz * ddz >= need * need) continue;
            if (o.priority > c.priority || (o.priority == c.priority && (dz > 0 || (dz == 0 && dx > 0))))
                return false;
        }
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

float treeSpacing(int species, int age) {
    static const float scale[AGE_COUNT] = {0.35f, 0.6f, 1.0f, 1.6f};
    return treeSpecies(species).minSpacing * scale[(age >= 0 && age < AGE_COUNT) ? age : AGE_ADULT];
}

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
    // Main trees are gathered TREE_REACH further out than the bushes and
    // understory need, so every chunk judges an understory candidate against
    // the same set of crowns.
    std::vector<Kept> trees;
    const int m = TREE_REACH;
    const int mm = 2 * TREE_REACH;
    int gx0 = floorDiv(x0 - mm - 6, TREE_CELL), gx1 = floorDiv(x1 + mm, TREE_CELL);
    int gz0 = floorDiv(z0 - mm - 6, TREE_CELL), gz1 = floorDiv(z1 + mm, TREE_CELL);
    for (int gz = gz0; gz <= gz1; ++gz)
        for (int gx = gx0; gx <= gx1; ++gx) {
            Candidate c;
            if (!treeCandidate(gx, gz, allowRaise, c)) continue;
            if (c.x < x0 - mm || c.x >= x1 + mm || c.z < z0 - mm || c.z >= z1 + mm) continue;
            if (!treeSurvives(gx, gz, c, allowRaise)) continue;
            TreeKey key{c.species, c.seed, c.x, c.groundY, c.z, c.age};
            const TreeSkeleton& t = cache.placementShape(key);
            float crown = 0.5f * std::min(t.boundsMax.x - t.boundsMin.x, t.boundsMax.z - t.boundsMin.z);
            trees.push_back({c, crown});
            if (c.x >= x0 && c.x < x1 && c.z >= z0 && c.z < z1) out.push_back({key});
        }
    const size_t mainCount = trees.size();

    // Understory: saplings and young trees in the gaps between crowns.
    int ux0 = floorDiv(x0 - m, UNDER_CELL), ux1 = floorDiv(x1 + m - 1, UNDER_CELL);
    int uz0 = floorDiv(z0 - m, UNDER_CELL), uz1 = floorDiv(z1 + m - 1, UNDER_CELL);
    for (int uz = uz0; uz <= uz1; ++uz)
        for (int ux = ux0; ux <= ux1; ++ux) {
            Candidate c;
            if (!underCandidate(ux, uz, allowRaise, c)) continue;
            if (c.x < x0 - m || c.x >= x1 + m || c.z < z0 - m || c.z >= z1 + m) continue;
            bool blocked = false;
            for (size_t i = 0; i < mainCount && !blocked; ++i) {
                const Kept& k = trees[i];
                float dx = (float)(k.c.x - c.x), dz = (float)(k.c.z - c.z);
                float r = std::max(k.crown * UNDER_CROWN_FRACTION, std::max(k.c.spacing, c.spacing));
                blocked = dx * dx + dz * dz < r * r;
            }
            if (blocked || !underSurvives(ux, uz, c, allowRaise)) continue;
            TreeKey key{c.species, c.seed, c.x, c.groundY, c.z, c.age};
            const TreeSkeleton& t = cache.placementShape(key);
            float crown = 0.5f * std::min(t.boundsMax.x - t.boundsMin.x, t.boundsMax.z - t.boundsMin.z);
            trees.push_back({c, crown});
            if (c.x >= x0 && c.x < x1 && c.z >= z0 && c.z < z1) out.push_back({key});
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
            // Bushes gather along forest edges and dot the plains.
            float forest = forestDensity((float)x, (float)z);
            float edge = (forest - 0.15f) / 0.15f;
            float chance = 0.02f + 0.16f * std::exp(-edge * edge);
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
            if (!shaded) out.push_back({TreeKey{TREE_BUSH, hash2i(bx, bz, 1553), x, top + 1, z, AGE_ADULT}});
        }
}
