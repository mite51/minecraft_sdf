#include "world.h"
#include "source_columns.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <atomic>

#include "noise.h"
#include "trees/tree_placement.h"
#include "trees/forest_library.h"
#include "trees/tree_voxelize.h"

// ---------------------------------------------------------------- terrain --

using namespace SourceColumns;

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
    return woodland(x, z);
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
            int k = z * CORNERS + x;
            bool mountain = rangeCorner[k] || rangeCorner[k+1] || rangeCorner[k+CORNERS] || rangeCorner[k+CORNERS+1];
            auto column = classifyColumn(H, settings.allowRaise, mountain);
            c.mountain[z * CHUNK_SIZE + x] = column.steep;
            for (int y = 0; y <= column.top; ++y) c.set(x, y, z, column.blockAt(y));
            c.finish[z * CHUNK_SIZE + x] = column.finish;
            c.shapedY[z * CHUNK_SIZE + x] = column.top;
        }

    if (settings.legacyTrees) {
        plantTrees(c, settings.allowRaise);
    } else {
        // Every tree rooted within TREE_REACH of this chunk may reach into it.
        std::vector<PlacedTree> placed;
        placeTrees(x0 - TREE_REACH, z0 - TREE_REACH, x0 + CHUNK_SIZE + TREE_REACH, z0 + CHUNK_SIZE + TREE_REACH,
                   settings.allowRaise, trees, placed);
        for (const PlacedTree& p : placed) {
            if (trees.prefabs) {
                const auto& bake = (*trees.prefabs)[TreePrefabs::slot(p.key)];
                auto box = TreePrefabs::bounds(p.key, bake.skeleton);
                if (box.hi.x < x0 || box.lo.x >= x0 + 16 || box.hi.z < z0 || box.lo.z >= z0 + 16) continue;
                c.prefabTrees.push_back(p.key);
                for (auto cell : bake.cells) {
                    auto pos = TreePrefabs::placedCell(p.key.x, p.key.y, p.key.z, TreePrefabs::turns(p.key), cell);
                    int x = pos.x - x0, y = pos.y, z = pos.z - z0;
                    if (unsigned(x) >= 16 || unsigned(z) >= 16 || unsigned(y) >= CHUNK_HEIGHT) continue;
                    auto base = c.get(x, y, z);
                    if (base == AIR || (base == TREE_LEAF && cell.material == TREE_WOOD)) c.set(x, y, z, cell.material);
                }
                continue;
            }
            const TreeSkeleton& t = trees.get(p.key);
            if (t.boundsMax.x < (float)x0 || t.boundsMin.x >= (float)(x0 + CHUNK_SIZE) ||
                t.boundsMax.z < (float)z0 || t.boundsMin.z >= (float)(z0 + CHUNK_SIZE))
                continue;
            voxelizeTree(t, c);
            c.treeKeys.push_back(p.key);
        }
    }

    return insertGenerated(std::move(owned));
}

Chunk* World::insertGenerated(std::unique_ptr<Chunk> owned) {
    if (auto* existing = find(owned->cx, owned->cz)) return existing;
    static std::atomic<uint64_t> nextIdentity{1};
    owned->identity = nextIdentity.fetch_add(1, std::memory_order_relaxed);
    Chunk* raw = owned.get();
    chunks.emplace(chunkKey(raw->cx, raw->cz), std::move(owned));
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
