// Voxel world + the per-column heightmap that shapes the topmost terrain block.
//
// Data model
//   * blocks      : ordinary voxel grid, one byte per cell.
//   * cornerH     : the continuous terrain height sampled on the lattice of
//                   block corners (17x17 per chunk, shared values on borders).
//   * shapedY     : per column, the Y of the one block whose top face follows
//                   the heightmap (-1 = none, e.g. after it has been mined).
//
// Columns agree on shared corner heights. Steep alpine caps can span several
// block levels. Generated vegetation fits to the resulting ground surface.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "blocks.h"
#include "trees/tree_cache.h"
#include "vecmath.h"

constexpr int CHUNK_SIZE = 16;
constexpr int CHUNK_HEIGHT = 128;
constexpr int CORNERS = CHUNK_SIZE + 1;
inline Vec3 worldSunDirection() { return normalize(Vec3(0.45f, 0.80f, 0.32f)); }
// Lowest a heightmapped top vertex may drop, as a fraction of the block.
// 0 = all the way down to the block's floor.
constexpr float MIN_BLOCK_HEIGHT = 0.0f;

struct TerrainSettings {
    bool smoothing = true;   // apply the heightmap at all (mesh-only switch)
    // true : a shaped block's top may also rise up to one block above normal,
    //        which keeps the surface continuous across whole-number heights.
    // false: strict "shorter only" - tops only ever move down.
    bool allowRaise = true;  // changing this requires regenerating the world
    // Use the original fixed-shape LOG/LEAVES trees instead of the species
    // trees (A/B comparisons; changing it requires regenerating the world).
    bool legacyTrees = false;
    float maxTop() const { return allowRaise ? 2.0f : 1.0f; }
};

// Corner order everywhere: 0=(x,z) 1=(x+1,z) 2=(x,z+1) 3=(x+1,z+1).
struct ColumnShape {
    int shapedY = -1;
    float h[4] = {1, 1, 1, 1};      // top heights relative to shapedY
    bool clamped[4] = {false, false, false, false};
};

// target[] = agreed world-space height of each corner, H[] = true terrain height.
inline void computeShape(const float target[4], const float H[4], int shapedY, float maxTop, ColumnShape& out) {
    out.shapedY = shapedY;
    for (int i = 0; i < 4; ++i) {
        float c = clampf(target[i] - (float)shapedY, MIN_BLOCK_HEIGHT, maxTop);
        out.h[i] = c;
        out.clamped[i] = std::fabs(c - (H[i] - (float)shapedY)) > 1e-4f;
    }
}

struct Mesh; // renderer-side GPU mesh

struct Chunk {
    int cx = 0, cz = 0;
    std::vector<uint8_t> blocks;            // [(y * 16 + z) * 16 + x]
    float cornerH[CORNERS * CORNERS];       // [z * 17 + x], world-space height
    int16_t shapedY[CHUNK_SIZE * CHUNK_SIZE];
    bool mountain[CHUNK_SIZE * CHUNK_SIZE] = {};
    uint8_t finish[CHUNK_SIZE * CHUNK_SIZE] = {};
    bool dirty = true;                      // needs (re)meshing
    bool urgent = false;                    // edited by the player: remesh this frame
    std::vector<TreeKey> treeKeys;          // generated trees that reach into this chunk (for the bark mesher)
    std::vector<TreeKey> prefabTrees;       // references to whole instances, including roots in other chunks
    Mesh* mesh = nullptr;
    bool pendingTreeMesh = false; // base terrain is ready before its tree mesh
    bool terrainResident = false; // represented by a shared 64-block GPU mesh
    uint64_t revision = 1; // changes to the CPU source data, separate from mesh invalidation
    uint64_t identity = 0; // distinguishes unload/reload at the same coordinates

    uint8_t get(int x, int y, int z) const { return blocks[(y * CHUNK_SIZE + z) * CHUNK_SIZE + x]; }
    void set(int x, int y, int z, uint8_t b) {
        auto& cell = blocks[(y * CHUNK_SIZE + z) * CHUNK_SIZE + x];
        if (cell != b) { cell = b; ++revision; }
    }
};

// The continuous terrain surface (pure function of position).
float terrainHeight(float x, float z);
// Y of the heightmapped top block in column (wx, wz) if it is grass, else -1.
// Trees and bushes only grow where this is >= 0.
int grassTopY(int wx, int wz, bool allowRaise);
// 0..1 woodland density (low-frequency noise); drives how many trees grow.
float forestDensity(float x, float z);

class World {
public:
    TerrainSettings settings;
    std::unordered_map<uint64_t, std::unique_ptr<Chunk>> chunks;

    Chunk* find(int cx, int cz) const;
    Chunk* generate(int cx, int cz); // creates the chunk if missing

    Chunk* insertGenerated(std::unique_ptr<Chunk> chunk);

    uint8_t getBlock(int x, int y, int z) const;
    // Shape of the heightmapped block in column (x,z); shapedY = -1 if there is
    // none or smoothing is switched off.
    ColumnShape columnShape(int x, int z) const;
    // Top-corner heights (relative to y) of the block as it is drawn.
    void blockTopHeights(int x, int y, int z, float out[4]) const;

    // Tree skeletons shared by generation, meshing and felling (const users
    // such as the mesher may still fill the cache).
    mutable TreeCache trees;

};

inline uint64_t chunkKey(int cx, int cz) {
    return ((uint64_t)(uint32_t)cx << 32) | (uint64_t)(uint32_t)cz;
}
