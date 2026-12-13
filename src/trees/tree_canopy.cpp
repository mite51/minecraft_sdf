// Canopy surface mesher (see emitTreeCanopy in tree_mesher.h).
#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "../world.h"
#include "../noise.h"
#include "tree_mesher.h"
#include "tree_textures.h"
#include "tree_voxelize.h"

namespace {

// Grid spacing (blocks). 2/3 keeps clumps round while costing about half the
// triangles of a half-block grid. CHUNK_SIZE must be a whole number of steps
// so every chunk's grid lines up with its neighbours'.
constexpr float kStep = 2.0f / 3.0f;
constexpr int kStepsPerChunk = 24;
constexpr int kNodeMargin = 2;  // grid nodes sampled beyond the chunk on each side
constexpr int kVoxMargin = 2;   // leaf voxels read beyond the chunk on each side
constexpr float kOccWeight = 0.7f, kClumpWeight = 0.3f;
constexpr float kCardChance = 0.40f; // per owned surface cell

inline int8_t packNorm(float v) { return (int8_t)std::lround(clampf(v, -1.0f, 1.0f) * 127.0f); }

// Material and tint of the tree that owns a stretch of canopy.
struct CanopyLook {
    uint8_t layer = TREE_TEX_CANOPY_BROADLEAF;
    uint8_t cardLayer = TREE_TEX_CARDS_BROADLEAF;
    uint8_t tint[3] = {128, 128, 128};
};

inline uint32_t cellHash(int x, int y, int z, uint32_t salt) {
    uint32_t h = salt * 0x9E3779B1u ^ (uint32_t)x * 0x85EBCA6Bu;
    h = (h << 13 | h >> 19) ^ (uint32_t)y * 0xC2B2AE35u;
    h = (h << 11 | h >> 21) ^ (uint32_t)z * 0x27D4EB2Fu;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return h;
}
inline float cellRand(int x, int y, int z, uint32_t salt) { return (float)(cellHash(x, y, z, salt) >> 8) / 16777216.0f; }

inline Vertex leafVert(const Vec3& p, const Vec3& n, const CanopyLook& look) {
    Vertex v{};
    v.pos[0] = p.x;
    v.pos[1] = p.y;
    v.pos[2] = p.z;
    v.normal[0] = packNorm(n.x);
    v.normal[1] = packNorm(n.y);
    v.normal[2] = packNorm(n.z);
    v.blend[0] = look.tint[0];
    v.blend[1] = look.tint[1];
    v.blend[2] = look.tint[2];
    v.layers[0] = look.layer;
    v.layers[1] = FINISH_TREE;
    return v;
}

// Fast block access to the 3x3 chunks around the one being meshed.
struct Neighbourhood {
    const Chunk* c[3][3] = {};
    int cx, cz;
    Neighbourhood(const World& w, const Chunk& centre) : cx(centre.cx), cz(centre.cz) {
        for (int dz = -1; dz <= 1; ++dz)
            for (int dx = -1; dx <= 1; ++dx) c[dz + 1][dx + 1] = w.find(cx + dx, cz + dz);
    }
    uint8_t get(int x, int y, int z) const {
        if (y < 0 || y >= CHUNK_HEIGHT) return AIR;
        int dx = (x >> 4) - cx, dz = (z >> 4) - cz;
        if (dx < -1 || dx > 1 || dz < -1 || dz > 1) return AIR;
        const Chunk* ch = c[dz + 1][dx + 1];
        return ch ? ch->get(x & 15, y, z & 15) : (uint8_t)AIR;
    }
};

static_assert(kStepsPerChunk * 2 == CHUNK_SIZE * 3, "kStep must tile a chunk exactly");

} // namespace

static void meshCanopyField(int NX, int NY, int NZ, int giBase, int gjBase, int gkBase,
                            float step, int margin, Vec3 origin, const std::vector<float>& D,
                            const std::vector<float>& clump, const std::vector<int16_t>& owner,
                            const std::vector<CanopyLook>& looks,
                            std::vector<Vertex>& verts, std::vector<uint32_t>& idx, CanopyMeshStats* stats);

void emitTreeCanopy(const World& world, const Chunk& chunk, const std::function<bool(float, float, float)>* skip,
                    std::vector<Vertex>& verts, std::vector<uint32_t>& idx, CanopyMeshStats* stats) {
    if (world.trees.prefabs) return; // the forest pass owns these cells, including edited crowns
    const int x0 = chunk.cx * CHUNK_SIZE, z0 = chunk.cz * CHUNK_SIZE;
    Neighbourhood nb(world, chunk);

    // ---- 1. leaf occupancy around the chunk --------------------------------
    const int vx0 = x0 - kVoxMargin, vz0 = z0 - kVoxMargin;
    const int VX = CHUNK_SIZE + 2 * kVoxMargin, VZ = VX;
    int ymin = CHUNK_HEIGHT, ymax = -1;
    for (int y = 0; y < CHUNK_HEIGHT; ++y)
        for (int z = 0; z < VZ; ++z)
            for (int x = 0; x < VX; ++x)
                if (nb.get(vx0 + x, y, vz0 + z) == TREE_LEAF) {
                    ymin = std::min(ymin, y);
                    ymax = std::max(ymax, y);
                }
    if (ymax < 0) return;
    // Only bother if this chunk's own columns (plus the one-voxel rim its
    // grid edges can see) hold leaves.
    bool any = false;
    for (int y = ymin; y <= ymax && !any; ++y)
        for (int z = -1; z <= CHUNK_SIZE && !any; ++z)
            for (int x = -1; x <= CHUNK_SIZE && !any; ++x) any = nb.get(x0 + x, y, z0 + z) == TREE_LEAF;
    if (!any) return;

    const int vy0 = ymin - 2;
    const int VY = (ymax + 2) - vy0 + 1;
    std::vector<uint8_t> occ((size_t)VX * VY * VZ, 0);
    auto occAt = [&](int x, int y, int z) -> uint8_t& { return occ[((size_t)(y * VZ + z)) * VX + x]; };
    for (int y = 0; y < VY; ++y)
        for (int z = 0; z < VZ; ++z)
            for (int x = 0; x < VX; ++x) {
                int wx = vx0 + x, wy = vy0 + y, wz = vz0 + z;
                if (nb.get(wx, wy, wz) != TREE_LEAF) continue;
                if (skip && (*skip)((float)wx + 0.5f, (float)wy + 0.5f, (float)wz + 0.5f)) continue;
                occAt(x, y, z) = 1;
            }

    // Generated crowns use volumetric sprays. Keep the surface fallback for unowned leaf blocks.
    std::vector<TreeKey> keys;
    for (auto& row : nb.c)
        for (const Chunk* ch : row) {
            if (!ch) continue;
            for (const TreeKey& k : ch->treeKeys)
                if (std::find(keys.begin(), keys.end(), k) == keys.end()) keys.push_back(k);
        }
    constexpr uint8_t generatedLeaf = 2;
    const Vec3 sun = worldSunDirection();
    for (const TreeKey& key : keys) {
        const TreeSkeleton& t = world.trees.get(key);
        forEachTreeLeaf(t, vx0, vy0, vz0, vx0 + VX - 1, vy0 + VY - 1, vz0 + VZ - 1,
                        [&](int x, int y, int z) {
                            uint8_t& voxel = occAt(x - vx0, y - vy0, z - vz0);
                            if (voxel) voxel |= generatedLeaf;
                        });
    }
    for (const TreeKey& key : chunk.treeKeys) {
        const TreeSkeleton& t = world.trees.get(key);
        const auto& species = treeSpecies(t.species);
        const bool needles = species.leafCards == CARDS_NEEDLE;
        const bool fineLeaves = t.species == TREE_BIRCH || t.species == TREE_BUSH;
        const size_t treeSlot = &key - chunk.treeKeys.data();
        const unsigned ownerTag = key.canopyPrototypeSpecies() && treeSlot < 65535
                                      ? (unsigned)treeSlot + 1 : 0;
        const float tintGain = needles ? LEAF_TINT_GAIN : 1.0f;
        const float density = needles ? 18.0f : (t.species == TREE_ASH ? 22.0f : 32.0f);
        const int densityScale = needles ? 1 : 2;
        for (const TreeClump& cl : t.clumps) {
            if (cl.center.x + cl.radii.x < x0 || cl.center.x - cl.radii.x >= x0 + CHUNK_SIZE ||
                cl.center.z + cl.radii.z < z0 || cl.center.z - cl.radii.z >= z0 + CHUNK_SIZE) continue;
            // A spiral distributes shoots around the twig tip without a grid.
            // Stagger their depth so gaps reveal leaves behind the outer layer.
            const int count = densityScale * std::max(14, (int)std::ceil(density * cl.radii.x * cl.radii.z));
            float phase = 6.2831853f * cellRand(0, 0, 0, cl.seed);
            for (int s = 0; s < count; ++s) {
                float elevation = 1.0f - 2.0f * (s + 0.5f) / count;
                float angle = phase + s * 2.3999632f;
                float ring = std::sqrt(1.0f - elevation * elevation);
                Vec3 radial(ring * std::cos(angle), elevation, ring * std::sin(angle));
                float depth = 0.40f + 0.58f * cellRand(s, 1, 0, cl.seed);
                Vec3 anchor = cl.center + Vec3(radial.x * cl.radii.x, radial.y * cl.radii.y, radial.z * cl.radii.z) * depth;
                int x = floorToInt(anchor.x), y = floorToInt(anchor.y), z = floorToInt(anchor.z);
                if (x < x0 || x >= x0 + CHUNK_SIZE || z < z0 || z >= z0 + CHUNK_SIZE ||
                    y < vy0 || y >= vy0 + VY || !(occAt(x - vx0, y - vy0, z - vz0) & generatedLeaf)) continue;
                // The nearest point on the actual curved limb sets the petiole side.
                const TreeSegment& limb = t.segments[cl.segment];
                Vec3 away = anchor - t.node(limb, 0).p;
                for (uint32_t j = 1; j < limb.nodeCount; ++j) {
                    Vec3 a = t.node(limb, j - 1).p;
                    Vec3 span = t.node(limb, j).p - a;
                    float u = clampf(dot(anchor - a, span) / std::max(1e-8f, dot(span, span)), 0, 1);
                    Vec3 offset = (anchor - a) - span * u;
                    if (dot(offset, offset) < dot(away, away)) away = offset;
                }
                // Midrib (texture up) points up, tilted out away from the limb
                // with a little random swing. The blade faces out of the clump
                // with only a slight lean toward the sun, so leaves don't all
                // share one world-space orientation.
                Vec3 awayH(away.x, 0.0f, away.z);
                if (dot(awayH, awayH) < 1e-6f) awayH = Vec3(radial.x, 0.0f, radial.z);
                if (dot(awayH, awayH) < 1e-6f) awayH = Vec3(std::cos(angle), 0.0f, std::sin(angle));
                awayH = normalize(awayH);
                float swingA = 6.2831853f * cellRand(s, 4, 0, cl.seed);
                Vec3 swing(std::cos(swingA), 0.0f, std::sin(swingA));
                // Oak leaves hang: tips point down and out instead of up and out.
                // Others point up and out, about 40 degrees above horizontal on average.
                const float tipUp = t.species == TREE_OAK ? -1.0f : 0.55f;
                Vec3 along = normalize(Vec3(0, tipUp, 0) + awayH * (0.30f + 0.45f * cellRand(s, 5, 0, cl.seed)) + swing * 0.25f);
                Vec3 facing = radial + sun * (0.15f + 0.15f * cellRand(s, 2, 0, cl.seed)) + swing * 0.35f;
                Vec3 normal = facing - along * dot(facing, along);
                if (dot(normal, normal) < 1e-6f) normal = cross(along, swing);
                normal = normalize(normal);
                if (needles) {
                    Vec3 axis = t.node(limb, limb.nodeCount - 1).p - t.node(limb, 0).p;
                    // A vertical limb (the leading shoot) has no outward direction of its
                    // own: its needles splay out from the clump instead.
                    Vec3 axisH(axis.x, 0, axis.z), radialH(radial.x, 0, radial.z);
                    if (dot(axisH, axisH) < 0.04f * dot(axis, axis))
                        axisH = dot(radialH, radialH) > 1e-6f ? radialH : Vec3(std::cos(angle), 0, std::sin(angle));
                    Vec3 outward = normalize(axisH) + radial * 0.55f;
                    float lift = t.species == TREE_SPRUCE ? -0.32f : 0.16f;
                    if (limb.level == 0) {
                        outward = Vec3(std::cos(angle), 0, std::sin(angle));
                        lift = 0.65f + 0.5f * elevation;
                    }
                    along = normalize(Vec3(outward.x, lift, outward.z));
                    normal = normalize(Vec3(0, 1, 0) - along * along.y);
                }
                Vec3 across = cross(along, normal);
                float size = (fineLeaves ? 0.76f : 1.0f) * (0.93f + 0.36f * cellRand(s, 3, 0, cl.seed));
                Vec3 base = anchor - Vec3((float)x0, 0, (float)z0) - along * (0.5f * size);
                float light = clampf(0.08f + 0.18f * elevation + 0.85f * depth, 0.0f, 1.0f);
                CanopyLook look;
                look.layer = treeCardLayer(species.leafCards);
                look.tint[0] = encodeTreeTint(t.leafTint[0] * tintGain * lerpf(0.77f, 1.26f, light));
                look.tint[1] = encodeTreeTint(t.leafTint[1] * tintGain * lerpf(0.79f, 1.14f, light));
                look.tint[2] = encodeTreeTint(t.leafTint[2] * tintGain * lerpf(0.85f, 1.00f, light));
                const bool mirrored = cellRand(s, 6, 0, cl.seed) < 0.5f;
                uint32_t start = (uint32_t)verts.size();
                for (int corner = 0; corner < 4; ++corner) {
                    bool right = corner == 1 || corner == 2, tip = corner >= 2;
                    Vec3 p = base + across * ((right ? 0.5f : -0.5f) * size);
                    if (tip) p += along * size;
                    // Light the clump as an ellipsoid, independent of the card plane.
                    Vec3 offset = p + Vec3((float)x0, 0, (float)z0) - cl.center;
                    Vec3 gradient(offset.x / (cl.radii.x * cl.radii.x), offset.y / (cl.radii.y * cl.radii.y),
                                  offset.z / (cl.radii.z * cl.radii.z));
                    Vertex v = leafVert(p, normalize(gradient), look);
                    v.uv[0] = (right != mirrored) ? 1.0f : 0.0f;
                    v.uv[1] = tip ? 0.0f : 1.0f;
                    v.layers[3] = (uint8_t)((s + cl.seed) & 3u);
                    v.layers[2] = t.species == TREE_OAK ? 1 : (needles ? 0 : 4); // Dedicated lobed oak spray in the high-resolution packs.
                    // The renderer uses these spare bytes to group near-card index ranges.
                    v.blend[3] = (uint8_t)ownerTag;
                    v.normal[3] = (int8_t)(ownerTag >> 8);
                    verts.push_back(v);
                }
                idx.insert(idx.end(), {start, start + 1, start + 2, start, start + 2, start + 3});
                if (stats) { ++stats->cards; if (t.species == TREE_OAK) ++stats->oakCards; }
            }
        }
    }
    for (uint8_t& voxel : occ) if (voxel == (1 | generatedLeaf)) voxel = 0;
    if (std::none_of(occ.begin(), occ.end(), [](uint8_t v) { return v != 0; })) return;

    // ---- 2. sample grid, aligned to world multiples of kStep ----------------
    const int giBase = chunk.cx * kStepsPerChunk - kNodeMargin, gkBase = chunk.cz * kStepsPerChunk - kNodeMargin;
    const int gjBase = (int)std::floor(((float)ymin - 1.0f) / kStep);
    // Evaluate shared nodes from the same integer index on both sides of a seam.
    auto gridX = [&](int i) { return (giBase + i) * kStep; };
    auto gridY = [&](int j) { return (gjBase + j) * kStep; };
    auto gridZ = [&](int k) { return (gkBase + k) * kStep; };
    const float gx0 = gridX(0), gy0 = gridY(0), gz0 = gridZ(0);
    const int NX = kStepsPerChunk + 2 * kNodeMargin + 1, NZ = NX;
    const int NY = (int)std::ceil(((float)(ymax + 2) - gy0) / kStep) + 1;
    auto nodeIndex = [&](int i, int j, int k) { return ((size_t)j * NZ + k) * NX + i; };
    std::vector<float> clump((size_t)NX * NY * NZ, -0.5f);
    std::vector<int16_t> owner((size_t)NX * NY * NZ, -1); // index into looks
    std::vector<CanopyLook> looks;

    // Clump field from every tree that may reach this neighbourhood.
    const float gx1 = gx0 + (NX - 1) * kStep, gy1 = gy0 + (NY - 1) * kStep, gz1 = gz0 + (NZ - 1) * kStep;
    for (const TreeKey& key : keys) {
        const TreeSkeleton& t = world.trees.get(key);
        CanopyLook look;
        look.layer = treeCanopyLayer(treeSpecies(t.species).canopyTex);
        look.cardLayer = treeCardLayer(treeSpecies(t.species).leafCards);
        for (int c = 0; c < 3; ++c) look.tint[c] = encodeTreeTint(t.leafTint[c] * LEAF_TINT_GAIN);
        looks.push_back(look);
        const int16_t lookIndex = (int16_t)(looks.size() - 1);
        if (t.boundsMax.x < gx0 || t.boundsMin.x > gx1 || t.boundsMax.z < gz0 || t.boundsMin.z > gz1 ||
            t.boundsMax.y < gy0 || t.boundsMin.y > gy1)
            continue;
        for (const TreeClump& cl : t.clumps) {
            int i0 = std::max(0, (int)std::floor((cl.center.x - cl.radii.x - 0.5f - gx0) / kStep));
            int i1 = std::min(NX - 1, (int)std::ceil((cl.center.x + cl.radii.x + 0.5f - gx0) / kStep));
            int j0 = std::max(0, (int)std::floor((cl.center.y - cl.radii.y - 0.5f - gy0) / kStep));
            int j1 = std::min(NY - 1, (int)std::ceil((cl.center.y + cl.radii.y + 0.5f - gy0) / kStep));
            int k0 = std::max(0, (int)std::floor((cl.center.z - cl.radii.z - 0.5f - gz0) / kStep));
            int k1 = std::min(NZ - 1, (int)std::ceil((cl.center.z + cl.radii.z + 0.5f - gz0) / kStep));
            for (int j = j0; j <= j1; ++j)
                for (int k = k0; k <= k1; ++k)
                    for (int i = i0; i <= i1; ++i) {
                        float dx = (gridX(i) - cl.center.x) / cl.radii.x;
                        float dy = (gridY(j) - cl.center.y) / cl.radii.y;
                        float dz = (gridZ(k) - cl.center.z) / cl.radii.z;
                        float f = 1.0f - std::sqrt(dx * dx + dy * dy + dz * dz);
                        size_t n = nodeIndex(i, j, k);
                        if (f > clump[n] || owner[n] < 0) {
                            if (f > clump[n]) clump[n] = f;
                            owner[n] = lookIndex;
                        }
                    }
        }
    }

    // Density = blended occupancy (trilinear over voxel centres) + clump shape.
    std::vector<float> D((size_t)NX * NY * NZ);
    for (int j = 0; j < NY; ++j)
        for (int k = 0; k < NZ; ++k)
            for (int i = 0; i < NX; ++i) {
                float px = gridX(i) - 0.5f - (float)vx0;
                float py = gridY(j) - 0.5f - (float)vy0;
                float pz = gridZ(k) - 0.5f - (float)vz0;
                int bx = (int)std::floor(px), by = (int)std::floor(py), bz = (int)std::floor(pz);
                float fx = px - (float)bx, fy = py - (float)by, fz = pz - (float)bz;
                float o = 0;
                for (int c = 0; c < 8; ++c) {
                    int ox = bx + (c & 1), oy = by + ((c >> 1) & 1), oz = bz + ((c >> 2) & 1);
                    if (ox < 0 || oy < 0 || oz < 0 || ox >= VX || oy >= VY || oz >= VZ) continue;
                    if (!occAt(ox, oy, oz)) continue;
                    o += ((c & 1) ? fx : 1 - fx) * (((c >> 1) & 1) ? fy : 1 - fy) * (((c >> 2) & 1) ? fz : 1 - fz);
                }
                size_t n = nodeIndex(i, j, k);
                D[n] = kOccWeight * (o - 0.5f) + kClumpWeight * clampf(clump[n], -0.5f, 0.5f);
            }

    meshCanopyField(NX, NY, NZ, giBase, gjBase, gkBase, kStep, kNodeMargin,
                    Vec3((float)x0, 0, (float)z0), D, clump, owner, looks, verts, idx, stats);
}

static void meshCanopyField(int NX, int NY, int NZ, int giBase, int gjBase, int gkBase,
                            float step, int margin, Vec3 origin, const std::vector<float>& D,
                            const std::vector<float>& clump, const std::vector<int16_t>& owner,
                            const std::vector<CanopyLook>& looks,
                            std::vector<Vertex>& verts, std::vector<uint32_t>& idx, CanopyMeshStats* stats) {
    auto nodeIndex = [&](int i, int j, int k) { return ((size_t)j * NZ + k) * NX + i; };
    auto gridX = [&](int i) { return (giBase + i) * step; };
    auto gridY = [&](int j) { return (gjBase + j) * step; };
    auto gridZ = [&](int k) { return (gkBase + k) * step; };
    // ---- 3. surface nets --------------------------------------------------
    auto dens = [&](int i, int j, int k) { return D[nodeIndex(i, j, k)]; };
    auto grad = [&](int i, int j, int k) {
        int ia = std::max(i - 1, 0), ib = std::min(i + 1, NX - 1);
        int ja = std::max(j - 1, 0), jb = std::min(j + 1, NY - 1);
        int ka = std::max(k - 1, 0), kb = std::min(k + 1, NZ - 1);
        return Vec3(dens(ib, j, k) - dens(ia, j, k), dens(i, jb, k) - dens(i, ja, k), dens(i, j, kb) - dens(i, j, ka));
    };
    const CanopyLook fallbackLook = looks.empty() ? CanopyLook{} : looks[0];

    std::unordered_map<size_t, uint32_t> cellVertex;
    std::vector<int16_t> vertexLook; // per emitted canopy vertex (offset by firstVertex)
    const uint32_t firstVertex = (uint32_t)verts.size();
    static const int corner[8][3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}, {1, 1, 1}};
    static const int edges[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};

    // Vertex of cell (i, j, k) (cell spans nodes i..i+1 etc.), made on demand.
    auto vertexOf = [&](int i, int j, int k) -> uint32_t {
        size_t key = nodeIndex(i, j, k);
        auto it = cellVertex.find(key);
        if (it != cellVertex.end()) return it->second;
        float d[8];
        for (int c = 0; c < 8; ++c) d[c] = dens(i + corner[c][0], j + corner[c][1], k + corner[c][2]);
        Vec3 sum;
        int cnt = 0;
        for (auto& e : edges) {
            float a = d[e[0]], b = d[e[1]];
            if ((a > 0) == (b > 0)) continue;
            float t = a / (a - b);
            Vec3 pa((float)corner[e[0]][0], (float)corner[e[0]][1], (float)corner[e[0]][2]);
            Vec3 pb((float)corner[e[1]][0], (float)corner[e[1]][1], (float)corner[e[1]][2]);
            sum += pa + (pb - pa) * t;
            ++cnt;
        }
        Vec3 local = cnt ? sum * (1.0f / (float)cnt) : Vec3(0.5f, 0.5f, 0.5f);
        Vec3 g;
        for (int c = 0; c < 8; ++c) {
            float w = (corner[c][0] ? local.x : 1 - local.x) * (corner[c][1] ? local.y : 1 - local.y) *
                      (corner[c][2] ? local.z : 1 - local.z);
            g += grad(i + corner[c][0], j + corner[c][1], k + corner[c][2]) * w;
        }
        Vec3 p = Vec3(gridX(i), gridY(j), gridZ(k)) + local * step;
        // The cell corner deepest inside a clump decides whose leaves these are.
        int16_t who = -1;
        float best = -1e9f;
        for (int c = 0; c < 8; ++c) {
            size_t n = nodeIndex(i + corner[c][0], j + corner[c][1], k + corner[c][2]);
            if (owner[n] >= 0 && clump[n] > best) {
                best = clump[n];
                who = owner[n];
            }
        }
        uint32_t v = (uint32_t)verts.size();
        Vec3 normal = normalize(g * -1.0f);
        CanopyLook look = who >= 0 ? looks[who] : fallbackLook;
        // Colour whole sprays together. World coordinates keep the patches continuous
        // across chunk edges, and upward-facing leaves catch a warmer sky tint.
        float patch = perlin2(p.x * 0.44f + p.y * 0.19f, p.z * 0.44f - p.y * 0.23f, 173u);
        float exposure = clampf(0.51f + 0.30f * normal.y + 0.42f * patch, 0.0f, 1.0f);
        look.tint[0] = (uint8_t)std::lround(look.tint[0] * lerpf(0.66f, 1.10f, exposure));
        look.tint[1] = (uint8_t)std::lround(look.tint[1] * lerpf(0.76f, 1.04f, exposure));
        look.tint[2] = (uint8_t)std::lround(look.tint[2] * lerpf(0.91f, 1.00f, exposure));
        verts.push_back(leafVert(p - origin, normal, look));
        vertexLook.push_back(who);
        cellVertex.emplace(key, v);
        if (stats) ++stats->vertices;
        return v;
    };

    // Grid edges whose start node lies inside this chunk's columns belong to it.
    const int iOwn0 = margin, iOwn1 = NX - margin - 1, kOwn1 = NZ - margin - 1; // [iOwn0, iOwn1)
    for (int j = 1; j < NY - 1; ++j)
        for (int k = iOwn0; k < kOwn1; ++k)
            for (int i = iOwn0; i < iOwn1; ++i) {
                float d0 = dens(i, j, k);
                for (int axis = 0; axis < 3; ++axis) {
                    int ni = i + (axis == 0), nj = j + (axis == 1), nk = k + (axis == 2);
                    if (nj >= NY) continue;
                    float d1 = dens(ni, nj, nk);
                    if ((d0 > 0) == (d1 > 0)) continue;
                    // The four cells around the edge.
                    int c[4][3];
                    if (axis == 0) {
                        int t[4][3] = {{i, j - 1, k - 1}, {i, j, k - 1}, {i, j, k}, {i, j - 1, k}};
                        std::copy(&t[0][0], &t[0][0] + 12, &c[0][0]);
                    } else if (axis == 1) {
                        int t[4][3] = {{i - 1, j, k - 1}, {i, j, k - 1}, {i, j, k}, {i - 1, j, k}};
                        std::copy(&t[0][0], &t[0][0] + 12, &c[0][0]);
                    } else {
                        int t[4][3] = {{i - 1, j - 1, k}, {i, j - 1, k}, {i, j, k}, {i - 1, j, k}};
                        std::copy(&t[0][0], &t[0][0] + 12, &c[0][0]);
                    }
                    uint32_t q[4];
                    for (int n = 0; n < 4; ++n) q[n] = vertexOf(c[n][0], c[n][1], c[n][2]);
                    // Front faces wind so that cross(b - a, c - a) points out of the leaves.
                    Vec3 out((float)(axis == 0), (float)(axis == 1), (float)(axis == 2));
                    if (d0 <= 0) out = out * -1.0f; // inside is at the far end of the edge
                    auto P = [&](uint32_t v) { return Vec3(verts[v].pos[0], verts[v].pos[1], verts[v].pos[2]); };
                    Vec3 nrm = cross(P(q[1]) - P(q[0]), P(q[2]) - P(q[0]));
                    if (dot(nrm, out) > 0) idx.insert(idx.end(), {q[0], q[1], q[2], q[0], q[2], q[3]});
                    else idx.insert(idx.end(), {q[0], q[2], q[1], q[0], q[3], q[2]});
                    if (stats) ++stats->quads;
                }
            }

    // ---- 4. leaf cards ------------------------------------------------------
    // Cells are owned by the chunk holding their min corner, so each cell's
    // card is made exactly once; the hash uses world grid indices so a
    // remesh, or the neighbour's view of the same cell, agrees.
    std::vector<uint32_t> cardIdx;
    for (const auto& kv : cellVertex) {
        size_t key = kv.first;
        int i = (int)(key % NX), k = (int)((key / NX) % NZ), j = (int)(key / ((size_t)NX * NZ));
        if (i < iOwn0 || i >= iOwn1 || k < iOwn0 || k >= kOwn1) continue;
        int gi = giBase + i, gj = gjBase + j, gk = gkBase + k;
        if (cellRand(gi, gj, gk, 1u) >= kCardChance) continue;
        const uint32_t sv = kv.second;
        int16_t who = vertexLook[sv - firstVertex];
        CanopyLook look = who >= 0 ? looks[who] : fallbackLook;
        const Vertex& src = verts[sv];
        std::copy_n(src.blend, 3, look.tint);
        Vec3 p(src.pos[0], src.pos[1], src.pos[2]);
        Vec3 n = normalize(Vec3(src.normal[0], src.normal[1], src.normal[2]));
        bool needles = look.cardLayer == TREE_TEX_CARDS_NEEDLE;

        float size = (needles ? 0.88f : 0.76f) + 0.34f * cellRand(gi, gj, gk, 2u);
        Vec3 up, across;
        if (needles) {
            // Sprays droop outward and lie nearly flat, like branch tips.
            Vec3 h(n.x, 0.0f, n.z);
            if (length(h) < 0.2f) {
                float a = 6.2831853f * cellRand(gi, gj, gk, 3u);
                h = Vec3(std::cos(a), 0.0f, std::sin(a));
            }
            h = normalize(h);
            up = normalize(h * 0.92f + Vec3(0.0f, -0.25f - 0.25f * cellRand(gi, gj, gk, 4u), 0.0f));
            across = normalize(cross(Vec3(0, 1, 0), h));
        } else {
            // Random direction in the surface, then tilted 35-70 degrees out of it.
            Vec3 e1 = std::fabs(n.y) < 0.9f ? normalize(cross(n, Vec3(0, 1, 0))) : normalize(cross(n, Vec3(1, 0, 0)));
            Vec3 e2 = cross(n, e1);
            float a = 6.2831853f * cellRand(gi, gj, gk, 3u);
            Vec3 b = e1 * std::cos(a) + e2 * std::sin(a);
            float tilt = 0.61f + 0.61f * cellRand(gi, gj, gk, 4u);
            up = normalize(b * std::cos(tilt) + n * std::sin(tilt));
            across = normalize(cross(n, b));
        }
        Vec3 base = p - n * 0.05f;
        Vec3 c0 = base - across * (0.5f * size), c1 = base + across * (0.5f * size);
        Vec3 c2 = c1 + up * size, c3 = c0 + up * size;
        uint8_t variant = (uint8_t)(cellHash(gi, gj, gk, 5u) & 3u);
        bool mirror = (cellHash(gi, gj, gk, 6u) & 4u) != 0;
        auto card = [&](const Vec3& q, float u, float v) {
            Vertex cv = leafVert(q, n, look);
            cv.layers[0] = look.cardLayer;
            cv.layers[3] = variant;
            cv.uv[0] = mirror ? 1.0f - u : u;
            cv.uv[1] = v;
            return cv;
        };
        uint32_t b0 = (uint32_t)verts.size();
        verts.push_back(card(c0, 0.0f, 1.0f)); // texture row 0 is the top of the sprite
        verts.push_back(card(c1, 1.0f, 1.0f));
        verts.push_back(card(c2, 1.0f, 0.0f));
        verts.push_back(card(c3, 0.0f, 0.0f));
        cardIdx.insert(cardIdx.end(), {b0, b0 + 1, b0 + 2, b0, b0 + 2, b0 + 3});
        if (stats) ++stats->cards;
    }
    idx.insert(idx.end(), cardIdx.begin(), cardIdx.end());
}

void buildLeafClumpMesh(bool spruce, unsigned variant, std::vector<Vertex>& verts, std::vector<uint32_t>& idx) {
    const int cards = spruce ? 24 : 96;
    const uint32_t seed = 7351u + variant * 1013u;
    float phase = cellRand(0, 0, 0, seed) * 6.2831853f;
    // Interleave latitude bands: the sparse prefix keeps cards at every height.
    for (int i = 0; i < cards; ++i) {
        int s = (i % (cards / 3)) * 3 + i / (cards / 3);
        float y = 1 - 2 * (s + 0.5f) / cards;
        float angle = phase + s * 2.3999632f + .3f * cellRand(s, 1, 0, seed);
        float ring = std::sqrt(1 - y*y);
        Vec3 radial(ring * std::cos(angle), y, ring * std::sin(angle));
        float depth = .53f + .42f * cellRand(s, 2, 0, seed);
        Vec3 center = radial * depth;
        Vec3 blade = spruce ? normalize(Vec3(1 + .55f*radial.x, -.35f, radial.z)) :
                              normalize(Vec3(radial.x, -.95f, radial.z));
        Vec3 face = spruce ? Vec3(0,1,0) : radial + Vec3(.15f,.22f,.13f);
        Vec3 side = normalize(cross(blade, face));
        float size = (spruce ? .98f : .79f) * (.86f + .28f*cellRand(s, 3, 0, seed));
        CanopyLook look;
        look.layer = spruce ? TREE_TEX_CARDS_NEEDLE : TREE_TEX_CARDS_BROADLEAF;
        float exposure = clampf(.1f + .18f*y + .82f*depth, 0, 1);
        look.tint[0] = encodeTreeTint(lerpf(.77f, 1.26f, exposure));
        look.tint[1] = encodeTreeTint(lerpf(.79f, 1.14f, exposure));
        look.tint[2] = encodeTreeTint(lerpf(.85f, 1.00f, exposure));
        uint32_t base = (uint32_t)verts.size();
        for (int k = 0; k < 4; ++k) {
            bool right = k == 1 || k == 2, tip = k >= 2;
            Vec3 p = center + (side*(right ? .5f : -.5f) + blade*(tip ? .5f : -.5f))*size;
            Vertex v = leafVert(p, normalize(p), look);
            v.uv[0] = right ? 1.f : 0.f;
            v.uv[1] = tip ? 0.f : 1.f;
            v.layers[2] = spruce ? 0 : 1;
            v.layers[3] = (s + variant) % TREE_CARD_VARIANTS;
            verts.push_back(v);
        }
        idx.insert(idx.end(), {base,base+1,base+2,base,base+2,base+3});
    }
}
