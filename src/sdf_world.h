#pragma once

#include "blocks.h"
#include "vecmath.h"
#include "mesh/ChunkSDFEngine.h"
#include "sdf/SDFTypes.cuh"
#include "vertex.h"
#include "world.h"

#include <filesystem>
#include <map>
#include <optional>
#include <utility>
#include <vector>

struct MinedTreeBlock {
    TreeKey instance;
    uint8_t material;
    bool inferred = false; // Older saves only recorded the edited world cell.
};

struct VoxelEdit {
    int x = 0, y = 0, z = 0;
    uint8_t material = AIR;
    int afterPrimId = 0; // chronological order relative to SDF primitives
    std::optional<MinedTreeBlock> minedTree;
};

// Serialized values identify how generated trees must be reconstructed.
enum class TreeLayout { Unspecified=-1, Procedural=0, BlockTrees=1, CanopyPrototypes=2, PrefabsV1=3 };
struct SDFState {
    TreeLayout treeLayout = TreeLayout::Unspecified;
    bool hasTreeEdit(Vec3 boundsMin, Vec3 boundsMax) const;
    std::vector<SDFPrimitive> primitives;
    std::map<std::pair<int, int>, Finish> terrainPaint; // (wx, wz) -> Finish override
    std::vector<VoxelEdit> voxelEdits;
    std::vector<VoxelEdit> minedBlocksFor(const TreeKey& instance) const;
    bool inferOldTreeEdits = false;
};

struct SDFPick {
    bool hit = false;
    Vec3 position{};
    Vec3 normal{};
    int primId = 0;       // >0 = SDF primitive authored ID, 0 = terrain/voxel
    int cutterId = 0;     // >0 if aiming through/hitting a cutter primitive
    uint8_t material = AIR;
    int cellX = 0, cellY = 0, cellZ = 0;
};

struct CameraView {
    Vec3 eye;
    Vec3 target;
};

inline CameraView hillsideView(float floorHeight) {
    return {{20.5f, floorHeight + 3.4f, -290.5f}, {16.0f, floorHeight + 1.8f, -298.5f}};
}

// Create a default-sized SDFPrimitive of the given type at world position
SDFPrimitive makeDefaultSDF(PrimitiveType type, Vec3 pos, uint8_t material,
                            OperationType op = SDF_UNION, float blend = 0.35f,
                            Finish finish = Finish::Bare);

// Return approximate local half-extents of a primitive (used for handles, placement, wireframe cage)
Vec3 primitiveHalfExtents(const SDFPrimitive& p);
// Resize primitive along local axis (0=X, 1=Y, 2=Z) to a new half-extent
void setPrimitiveHalfExtent(SDFPrimitive& p, int axis, float halfExt);

bool saveSDFState(const SDFState& state, const std::filesystem::path& path);
bool loadSDFState(SDFState& state, const std::filesystem::path& path);

class SDFLandscape {
public:
    World terrain;
    SDFState state;
    uint64_t treeEditRevision = 0;
    bool prefabCellHidden(int x,int y,int z,uint8_t original) const;
    std::optional<TreeKey> pointedTree(const SDFPick& hit) const;
    bool legacyEditsTouchTrees(const SDFState& saved) const;
    ChunkSDFEngine engine;
    RefinementParams refineParams;

    void setState(SDFState next);
    void updatePrimitive(const SDFPrimitive& prim);
    void removePrimitive(int id);
    void setTerrainPaint(int wx, int wz, Finish f);
    void mineBlock(const SDFPick& hit);
    void setVoxelEdit(int bx, int by, int bz, uint8_t mat);

    void invalidateBounds(float minX, float minZ, float maxX, float maxZ, bool urgent = true);
    void invalidateAllSDFChunks();

    bool isSDFChunk(int cx, int cz) const;
    void prepareTerrainChunk(Chunk& c) { applyStateToWorldChunk(c); }
    const SDFPrimitive* findPrimitive(int id) const;
    SDFPrimitive* findPrimitive(int id);

    // Build chunk mesh (CPU TerrainMesh for ordinary chunks, GPU ChunkSDFEngine + trees for SDF chunks)
    void mesh(const Chunk& chunk, std::vector<Vertex>& outVerts, std::vector<uint32_t>& outIndices,
              bool computeMetrics = false);

    // Unified raymarch + voxel picking (also picks subtracted cutters when selectCut is true)
    SDFPick pick(Vec3 origin, Vec3 dir, float range, bool selectCut, bool loadedOnly = false);

    // Telemetry from most recent SDF chunk build
    int totalSDFChunks() const { return (int)m_byChunk.size(); }
    float lastSdfBuildMs() const { return m_lastBuildMs; }
    int lastSdfTris() const { return m_lastTris; }

private:
    void applyVoxelEdit(VoxelEdit edit);
    void rebuildIndex();
    void applyStateToWorldChunk(Chunk& c);
    TerrainChunkUpload buildTerrainUpload(int cx, int cz, bool generateMissing = true);
    std::vector<VoxelOpGPU> collectVoxelOps(int cx, int cz) const;
    std::vector<SDFPrimitive> collectChunkPrimitives(int cx, int cz) const;

    // Chunk (cx, cz) -> indices into state.primitives overlapping that chunk (with 1.5-block margin)
    std::map<std::pair<int, int>, std::vector<int>> m_byChunk;
    float m_lastBuildMs = 0.0f;
    int   m_lastTris = 0;
};
