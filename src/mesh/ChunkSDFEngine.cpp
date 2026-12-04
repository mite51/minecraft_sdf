#include <cuda_runtime.h>
#include "ChunkSDFEngine.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

static inline void checkCuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        std::cerr << "[MineCraftSDF CUDA] " << msg << ": " << cudaGetErrorString(err) << std::endl;
    }
}

extern "C" void cudaQueryCubTempBytes(int maxItems, int maxHalfEdges, size_t* outBytes);
extern "C" void launchStage1ScoutAndExtract(
    CoarseGridGPU& g, AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene,
    const RefinementParams& params,
    int& outActiveBlocks, int& outVerts, int& outTris, int& outEdges,
    float& outScoutMs, float& outExtractMs, float& outBuildEdgesMs);
extern "C" void launchStage2And3Refine(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, const RefinementParams& params,
    KernelTimings& timings);
extern "C" void launchAdaptiveFlexiPolish(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, const RefinementParams& params, float& outPolishMs);
extern "C" void launchStage4VulkanExport(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, const VulkanExportBuffersGPU& outBufs,
    const RefinementParams& params, unsigned int& outRenderVertCount, float& outExportMs);
extern "C" void launchStage5Metrics(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, bool verifyTopo,
    MeshQualityMetrics& outMetrics, float& outMetricsMs);

namespace {

struct ClipVert {
    float   pos[3];
    float   n[3];
    float   uv[2];
    float   blend[4];
    uint8_t layers[4];
    int8_t  isTerrain;
    uint8_t feature;
};

inline ClipVert fromExport(const ExportVertexGPU& ev) {
    ClipVert c{};
    c.pos[0] = ev.pos[0]; c.pos[1] = ev.pos[1]; c.pos[2] = ev.pos[2];
    c.n[0] = ev.normal[0] / 127.0f;
    c.n[1] = ev.normal[1] / 127.0f;
    c.n[2] = ev.normal[2] / 127.0f;
    c.uv[0] = ev.uv[0]; c.uv[1] = ev.uv[1];
    for (int i = 0; i < 4; ++i) {
        c.blend[i] = (float)ev.blend[i];
        c.layers[i] = ev.layers[i];
    }
    c.isTerrain = (ev.normal[3] & 1) ? 1 : 0;
    c.feature = (uint8_t)((ev.normal[3] >> 1) & 3);
    return c;
}

inline ClipVert lerpClipVert(const ClipVert& a, const ClipVert& b, float t) {
    ClipVert r{};
    for (int i = 0; i < 3; ++i) {
        r.pos[i] = a.pos[i] + (b.pos[i] - a.pos[i]) * t;
        r.n[i]   = a.n[i]   + (b.n[i]   - a.n[i])   * t;
    }
    float nl = std::sqrt(r.n[0]*r.n[0] + r.n[1]*r.n[1] + r.n[2]*r.n[2]);
    if (nl > 1e-6f) { r.n[0] /= nl; r.n[1] /= nl; r.n[2] /= nl; }
    r.uv[0] = a.uv[0] + (b.uv[0] - a.uv[0]) * t;
    r.uv[1] = a.uv[1] + (b.uv[1] - a.uv[1]) * t;
    for (int i = 0; i < 4; ++i) {
        r.blend[i] = a.blend[i] + (b.blend[i] - a.blend[i]) * t;
        r.layers[i] = a.layers[i];
    }
    r.isTerrain = (a.isTerrain && b.isTerrain) ? 1 : 0;
    r.feature = (t < 0.5f) ? a.feature : b.feature;
    return r;
}

inline int8_t packFeatureTag(uint8_t f) {
    // 0 -> 0 (SMOOTH), 1 -> 32 (CREASE), 2 -> 64 (CORNER), 3 -> 96 (MAT_SEAM)
    return (int8_t)((f & 3u) * 32u);
}

inline Vertex toVulkanVertex(const ClipVert& c) {
    Vertex v{};
    v.pos[0] = c.pos[0];
    v.pos[1] = c.pos[1];
    v.pos[2] = c.pos[2];

    v.normal[0] = (int8_t)std::lround(std::clamp(c.n[0], -1.0f, 1.0f) * 127.0f);
    v.normal[1] = (int8_t)std::lround(std::clamp(c.n[1], -1.0f, 1.0f) * 127.0f);
    v.normal[2] = (int8_t)std::lround(std::clamp(c.n[2], -1.0f, 1.0f) * 127.0f);
    v.normal[3] = packFeatureTag(c.feature);

    v.uv[0] = c.uv[0];
    v.uv[1] = c.uv[1];
    for (int i = 0; i < 4; ++i) {
        v.blend[i] = (uint8_t)std::lround(std::clamp(c.blend[i], 0.0f, 255.0f));
        v.layers[i] = c.layers[i];
    }
    return v;
}

// Clip convex polygon (max 7 verts) against plane: sign * (pos[axis] - bound) >= 0
int clipPolyPlane(const ClipVert* in, int inCount, ClipVert* out, int axis, float bound, float sign) {
    if (inCount < 3) return 0;
    int outCount = 0;
    auto eval = [&](const ClipVert& v) { return sign * (v.pos[axis] - bound); };

    ClipVert prev = in[inCount - 1];
    float dPrev = eval(prev);
    bool inPrev = (dPrev >= -1e-6f);

    for (int i = 0; i < inCount; ++i) {
        const ClipVert& curr = in[i];
        float dCurr = eval(curr);
        bool inCurr = (dCurr >= -1e-6f);

        if (inCurr != inPrev) {
            float denom = dPrev - dCurr;
            float t = (std::fabs(denom) > 1e-9f) ? std::clamp(dPrev / denom, 0.0f, 1.0f) : 0.5f;
            ClipVert inter = lerpClipVert(prev, curr, t);
            inter.pos[axis] = bound;
            out[outCount++] = inter;
        }
        if (inCurr) {
            out[outCount++] = curr;
        }
        prev = curr;
        dPrev = dCurr;
        inPrev = inCurr;
    }
    return outCount;
}

} // namespace

ChunkSDFEngine::ChunkSDFEngine() = default;

ChunkSDFEngine::~ChunkSDFEngine() {
    freeAll();
}

void ChunkSDFEngine::freeMeshBuffers() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(m_mesh.d_vPos); f(m_mesh.d_vNormal); f(m_mesh.d_vPrimID); f(m_mesh.d_vFeature);
    f(m_mesh.d_tVerts); f(m_mesh.d_tEdges); f(m_mesh.d_tAlive);
    f(m_mesh.d_eV0); f(m_mesh.d_eV1); f(m_mesh.d_eT0); f(m_mesh.d_eT1);
    f(m_mesh.d_eError); f(m_mesh.d_eSplitPos); f(m_mesh.d_eFlags);
    f(m_mesh.d_triVote); f(m_mesh.d_vertVote);
    f(m_mesh.d_edgeConfirm); f(m_mesh.d_edgeScan); f(m_mesh.d_flipGain);
    f(m_mesh.d_vQefA); f(m_mesh.d_vQefB); f(m_mesh.d_vRelaxSum);
    f(m_mesh.d_vWeightSum); f(m_mesh.d_vRelaxCount);
    f(m_mesh.d_vMinNormalDot); f(m_mesh.d_vMaxEdgeLen);
    f(m_mesh.d_edgeHashKeys);
    f(m_mesh.d_halfEdgeKeysIn); f(m_mesh.d_halfEdgeKeysOut);
    f(m_mesh.d_halfEdgeValsIn); f(m_mesh.d_halfEdgeValsOut);
    f(m_mesh.d_heIsHead); f(m_mesh.d_heEdgeIds);
    f(m_mesh.d_cubTemp);
    f(d_exportVerts);
    m_mesh.maxVerts = m_mesh.maxTris = m_mesh.maxEdges = 0;
    m_mesh.cubTempBytes = 0;
    m_maxExportVerts = 0;
}

void ChunkSDFEngine::freeAll() {
    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };

    f(m_grid.d_activeBlocks); f(m_grid.d_activeBlockCount); f(m_grid.d_blockToActiveId);
    f(m_grid.d_cornerMasks); f(m_grid.d_cellEdgeCompMask);
    f(m_grid.d_cellCounts); f(m_grid.d_cellVertexOffsets);
    f(m_grid.d_quadCounts); f(m_grid.d_quadOffsets);
    m_grid.allocBlocks = m_grid.allocActiveBlocks = 0;

    freeMeshBuffers();

    f(d_cornerH); f(d_colMat); f(d_colFinish); f(d_shapedY);
    f(d_voxelOps); f(d_primitives);
    m_voxelOpsCap = m_primsCap = 0;
    m_initialized = false;
}

void ChunkSDFEngine::ensureAllocated(int reqVerts, int reqTris) {
    if (m_initialized && reqVerts <= m_mesh.maxVerts && reqTris <= m_mesh.maxTris) return;

    freeMeshBuffers();

    const int maxVerts = std::max(reqVerts, 250000);
    const int maxTris  = std::max(reqTris,  500000);
    const int maxEdges = (maxTris * 3) / 2 + 32768;

    m_mesh.maxVerts = maxVerts;
    m_mesh.maxTris  = maxTris;
    m_mesh.maxEdges = maxEdges;

    int hashCap = 1;
    while (hashCap < maxEdges * 3) hashCap <<= 1;
    m_mesh.edgeHashCapacity = hashCap;

    int maxHalfEdges = maxTris * 3;
    int maxScanItems = std::max({maxEdges, maxHalfEdges, 2048 * SDF_BLOCK_SIZE_CUBED});
    cudaQueryCubTempBytes(maxScanItems, maxHalfEdges, &m_mesh.cubTempBytes);
    m_mesh.cubTempBytes = std::max(m_mesh.cubTempBytes, (size_t)(32 * 1024 * 1024));

    checkCuda(cudaMalloc(&m_mesh.d_vPos, (size_t)maxVerts * sizeof(float3)), "d_vPos");
    checkCuda(cudaMalloc(&m_mesh.d_vNormal, (size_t)maxVerts * sizeof(float3)), "d_vNormal");
    checkCuda(cudaMalloc(&m_mesh.d_vPrimID, (size_t)maxVerts * sizeof(int)), "d_vPrimID");
    checkCuda(cudaMalloc(&m_mesh.d_vFeature, (size_t)maxVerts * sizeof(uint8_t)), "d_vFeature");

    checkCuda(cudaMalloc(&m_mesh.d_tVerts, (size_t)maxTris * sizeof(int3)), "d_tVerts");
    checkCuda(cudaMalloc(&m_mesh.d_tEdges, (size_t)maxTris * sizeof(int3)), "d_tEdges");
    checkCuda(cudaMalloc(&m_mesh.d_tAlive, (size_t)maxTris * sizeof(uint8_t)), "d_tAlive");

    checkCuda(cudaMalloc(&m_mesh.d_eV0, (size_t)maxEdges * sizeof(int)), "d_eV0");
    checkCuda(cudaMalloc(&m_mesh.d_eV1, (size_t)maxEdges * sizeof(int)), "d_eV1");
    checkCuda(cudaMalloc(&m_mesh.d_eT0, (size_t)maxEdges * sizeof(int)), "d_eT0");
    checkCuda(cudaMalloc(&m_mesh.d_eT1, (size_t)maxEdges * sizeof(int)), "d_eT1");
    checkCuda(cudaMalloc(&m_mesh.d_eError, (size_t)maxEdges * sizeof(float)), "d_eError");
    checkCuda(cudaMalloc(&m_mesh.d_eSplitPos, (size_t)maxEdges * sizeof(float3)), "d_eSplitPos");
    checkCuda(cudaMalloc(&m_mesh.d_eFlags, (size_t)maxEdges * sizeof(uint8_t)), "d_eFlags");

    checkCuda(cudaMalloc(&m_mesh.d_triVote, (size_t)maxTris * sizeof(int)), "d_triVote");
    checkCuda(cudaMalloc(&m_mesh.d_vertVote, (size_t)maxVerts * sizeof(int)), "d_vertVote");
    checkCuda(cudaMalloc(&m_mesh.d_edgeConfirm, (size_t)maxEdges * sizeof(unsigned int)), "d_edgeConfirm");
    checkCuda(cudaMalloc(&m_mesh.d_edgeScan, (size_t)maxEdges * sizeof(unsigned int)), "d_edgeScan");
    checkCuda(cudaMalloc(&m_mesh.d_flipGain, (size_t)maxEdges * sizeof(float)), "d_flipGain");

    checkCuda(cudaMalloc(&m_mesh.d_vQefA, (size_t)maxVerts * 6 * sizeof(float)), "d_vQefA");
    checkCuda(cudaMalloc(&m_mesh.d_vQefB, (size_t)maxVerts * 3 * sizeof(float)), "d_vQefB");
    checkCuda(cudaMalloc(&m_mesh.d_vRelaxSum, (size_t)maxVerts * 3 * sizeof(float)), "d_vRelaxSum");
    checkCuda(cudaMalloc(&m_mesh.d_vWeightSum, (size_t)maxVerts * sizeof(float)), "d_vWeightSum");
    checkCuda(cudaMalloc(&m_mesh.d_vRelaxCount, (size_t)maxVerts * sizeof(float)), "d_vRelaxCount");
    checkCuda(cudaMalloc(&m_mesh.d_vMinNormalDot, (size_t)maxVerts * sizeof(float)), "d_vMinNormalDot");
    checkCuda(cudaMalloc(&m_mesh.d_vMaxEdgeLen, (size_t)maxVerts * sizeof(float)), "d_vMaxEdgeLen");

    checkCuda(cudaMalloc(&m_mesh.d_edgeHashKeys, (size_t)hashCap * sizeof(uint64_t)), "d_edgeHashKeys");

    checkCuda(cudaMalloc(&m_mesh.d_halfEdgeKeysIn,  (size_t)maxHalfEdges * sizeof(uint64_t)), "heKeysIn");
    checkCuda(cudaMalloc(&m_mesh.d_halfEdgeKeysOut, (size_t)maxHalfEdges * sizeof(uint64_t)), "heKeysOut");
    checkCuda(cudaMalloc(&m_mesh.d_halfEdgeValsIn,  (size_t)maxHalfEdges * sizeof(uint32_t)), "heValsIn");
    checkCuda(cudaMalloc(&m_mesh.d_halfEdgeValsOut, (size_t)maxHalfEdges * sizeof(uint32_t)), "heValsOut");
    checkCuda(cudaMalloc(&m_mesh.d_heIsHead,  (size_t)maxHalfEdges * sizeof(unsigned int)), "heIsHead");
    checkCuda(cudaMalloc(&m_mesh.d_heEdgeIds, (size_t)maxHalfEdges * sizeof(unsigned int)), "heEdgeIds");

    checkCuda(cudaMalloc(&m_mesh.d_cubTemp, m_mesh.cubTempBytes), "d_cubTemp");

    m_maxExportVerts = (unsigned int)(maxTris * 3);
    checkCuda(cudaMalloc(&d_exportVerts, (size_t)m_maxExportVerts * sizeof(ExportVertexGPU)), "d_exportVerts");

    if (!m_initialized) {
        checkCuda(cudaMalloc(&d_cornerH,   TERRAIN_GRID_CORNERS * TERRAIN_GRID_CORNERS * sizeof(float)), "d_cornerH");
        checkCuda(cudaMalloc(&d_colMat,    TERRAIN_GRID_COLS * TERRAIN_GRID_COLS * sizeof(uint8_t)), "d_colMat");
        checkCuda(cudaMalloc(&d_colFinish, TERRAIN_GRID_COLS * TERRAIN_GRID_COLS * sizeof(uint8_t)), "d_colFinish");
        checkCuda(cudaMalloc(&d_shapedY,   TERRAIN_GRID_COLS * TERRAIN_GRID_COLS * sizeof(int16_t)), "d_shapedY");
        ensureGridCapacity(4096, 2048);
    }
    m_initialized = true;
}

void ChunkSDFEngine::ensureGridCapacity(int reqBlocks, int reqActiveBlocks) {
    if (reqBlocks <= m_grid.allocBlocks && reqActiveBlocks <= m_grid.allocActiveBlocks) return;

    auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    f(m_grid.d_activeBlocks); f(m_grid.d_activeBlockCount); f(m_grid.d_blockToActiveId);
    f(m_grid.d_cornerMasks); f(m_grid.d_cellEdgeCompMask);
    f(m_grid.d_cellCounts); f(m_grid.d_cellVertexOffsets);
    f(m_grid.d_quadCounts); f(m_grid.d_quadOffsets);

    m_grid.allocBlocks = std::max(reqBlocks, 4096);
    m_grid.allocActiveBlocks = std::max(reqActiveBlocks, 2048);
    int packedCells = m_grid.allocActiveBlocks * SDF_BLOCK_SIZE_CUBED;

    size_t reqCub = 0;
    cudaQueryCubTempBytes(packedCells, m_mesh.maxTris * 3, &reqCub);
    if (reqCub > m_mesh.cubTempBytes) {
        if (m_mesh.d_cubTemp) cudaFree(m_mesh.d_cubTemp);
        m_mesh.cubTempBytes = reqCub;
        checkCuda(cudaMalloc(&m_mesh.d_cubTemp, m_mesh.cubTempBytes), "d_cubTemp grow");
    }

    checkCuda(cudaMalloc(&m_grid.d_activeBlocks, m_grid.allocActiveBlocks * sizeof(int)), "d_activeBlocks");
    checkCuda(cudaMalloc(&m_grid.d_activeBlockCount, sizeof(int)), "d_activeBlockCount");
    checkCuda(cudaMalloc(&m_grid.d_blockToActiveId, m_grid.allocBlocks * sizeof(int)), "d_blockToActiveId");
    checkCuda(cudaMalloc(&m_grid.d_cornerMasks, packedCells * sizeof(unsigned char)), "d_cornerMasks");
    checkCuda(cudaMalloc(&m_grid.d_cellEdgeCompMask, packedCells * sizeof(uint32_t)), "d_cellEdgeCompMask");
    checkCuda(cudaMalloc(&m_grid.d_cellCounts, packedCells * sizeof(unsigned int)), "d_cellCounts");
    checkCuda(cudaMalloc(&m_grid.d_cellVertexOffsets, packedCells * sizeof(unsigned int)), "d_cellVertexOffsets");
    checkCuda(cudaMalloc(&m_grid.d_quadCounts, packedCells * sizeof(unsigned int)), "d_quadCounts");
    checkCuda(cudaMalloc(&m_grid.d_quadOffsets, packedCells * sizeof(unsigned int)), "d_quadOffsets");
}

void ChunkSDFEngine::meshChunk(
    const TerrainChunkUpload& terrain,
    float yMin, float yMax,
    const std::vector<VoxelOpGPU>& voxelOps,
    const std::vector<SDFPrimitive>& primitives,
    const RefinementParams& params,
    std::vector<Vertex>& outVerts,
    std::vector<uint32_t>& outIndices,
    bool computeMetrics)
{
    outVerts.clear();
    outIndices.clear();
    m_timings = KernelTimings();
    m_metrics = MeshQualityMetrics();

    float cellSize = std::clamp(params.coarseCellSize, 0.05f, 1.0f);
    // Automatically grow GPU mesh buffers when using ultra-fine coarse grids (down to 0.05 blk)
    int reqTris = (cellSize < 0.12f) ? 1600000 : ((cellSize < 0.22f) ? 800000 : 500000);
    int reqVerts = reqTris / 2;
    ensureAllocated(reqVerts, reqTris);

    // Pad horizontally by >= 3 coarse cells (clamped to [0.20, 1.0] blocks) and snap grid origin to
    // exact world-space multiples of cellSize so neighboring SDF chunks share an identical voxel lattice
    // across chunk borders (preventing coplanar wall splits/holes along boundaries like z=-304).
    float halo = std::clamp(3.0f * cellSize, 0.20f, 1.0f);
    float ox = (float)terrain.chunkOriginX;
    float oz = (float)terrain.chunkOriginZ;
    float gridMinX = std::floor((ox - halo) / cellSize) * cellSize;
    float gridMinY = std::floor(yMin / cellSize) * cellSize;
    float gridMinZ = std::floor((oz - halo) / cellSize) * cellSize;
    float gridMaxX = ox + 16.0f + halo;
    float gridMaxY = std::max(gridMinY + 4.0f, yMax);
    float gridMaxZ = oz + 16.0f + halo;

    m_grid.cellSize = cellSize;
    m_grid.origin = make_float3(gridMinX, gridMinY, gridMinZ);
    m_grid.width  = (unsigned int)std::ceil((gridMaxX - gridMinX) / cellSize) + 2;
    m_grid.height = (unsigned int)std::ceil((gridMaxY - gridMinY) / cellSize) + 2;
    m_grid.depth  = (unsigned int)std::ceil((gridMaxZ - gridMinZ) / cellSize) + 2;

    m_grid.blocksDim = make_int3(
        (int)((m_grid.width  + SDF_BLOCK_SIZE - 1) / SDF_BLOCK_SIZE),
        (int)((m_grid.height + SDF_BLOCK_SIZE - 1) / SDF_BLOCK_SIZE),
        (int)((m_grid.depth  + SDF_BLOCK_SIZE - 1) / SDF_BLOCK_SIZE)
    );
    m_grid.maxBlocks = m_grid.blocksDim.x * m_grid.blocksDim.y * m_grid.blocksDim.z;
    m_grid.maxActiveBlocks = std::min(m_grid.maxBlocks, 32768);
    ensureGridCapacity(m_grid.maxBlocks, m_grid.maxActiveBlocks);

    // Upload terrain heightfield
    if (terrain.enabled) {
        checkCuda(cudaMemcpy(d_cornerH, terrain.cornerH, sizeof(terrain.cornerH), cudaMemcpyHostToDevice), "cpy cornerH");
        checkCuda(cudaMemcpy(d_colMat, terrain.colMat, sizeof(terrain.colMat), cudaMemcpyHostToDevice), "cpy colMat");
        checkCuda(cudaMemcpy(d_colFinish, terrain.colFinish, sizeof(terrain.colFinish), cudaMemcpyHostToDevice), "cpy colFinish");
        checkCuda(cudaMemcpy(d_shapedY, terrain.shapedY, sizeof(terrain.shapedY), cudaMemcpyHostToDevice), "cpy shapedY");
    }

    // Upload voxel ops
    if (!voxelOps.empty()) {
        if (voxelOps.size() > m_voxelOpsCap) {
            if (d_voxelOps) cudaFree(d_voxelOps);
            m_voxelOpsCap = std::max(voxelOps.size() * 2, (size_t)64);
            checkCuda(cudaMalloc(&d_voxelOps, m_voxelOpsCap * sizeof(VoxelOpGPU)), "d_voxelOps");
        }
        checkCuda(cudaMemcpy(d_voxelOps, voxelOps.data(), voxelOps.size() * sizeof(VoxelOpGPU), cudaMemcpyHostToDevice), "cpy voxelOps");
    }

    // Upload active primitives
    if (!primitives.empty()) {
        if (primitives.size() > m_primsCap) {
            if (d_primitives) cudaFree(d_primitives);
            m_primsCap = std::max(primitives.size() * 2, (size_t)64);
            checkCuda(cudaMalloc(&d_primitives, m_primsCap * sizeof(SDFPrimitive)), "d_primitives");
        }
        checkCuda(cudaMemcpy(d_primitives, primitives.data(), primitives.size() * sizeof(SDFPrimitive), cudaMemcpyHostToDevice), "cpy prims");
    }

    SDFSceneGPU scene{};
    scene.terrain.chunkOriginX = terrain.chunkOriginX;
    scene.terrain.chunkOriginZ = terrain.chunkOriginZ;
    scene.terrain.enabled      = terrain.enabled ? 1 : 0;
    scene.terrain.d_cornerH    = d_cornerH;
    scene.terrain.d_colMat     = d_colMat;
    scene.terrain.d_colFinish  = d_colFinish;
    scene.terrain.d_shapedY    = d_shapedY;
    scene.d_voxelOps           = voxelOps.empty() ? nullptr : d_voxelOps;
    scene.numVoxelOps          = (unsigned int)voxelOps.size();
    scene.d_primitives         = primitives.empty() ? nullptr : d_primitives;
    scene.numPrimitives        = (unsigned int)primitives.size();
    scene.time                 = 0.0f;

    int activeBlocks = 0;
    launchStage1ScoutAndExtract(
        m_grid, m_mesh, scene, params,
        activeBlocks, m_mesh.numVerts, m_mesh.numTris, m_mesh.numEdges,
        m_timings.scoutMs, m_timings.coarseExtractMs, m_timings.buildEdgesMs);
    checkCuda(cudaGetLastError(), "after Stage1");

    if (m_mesh.numTris > 0) {
        launchStage2And3Refine(m_mesh, scene, params, m_timings);
        if (params.useFlexiAdamPolish && params.polishSteps > 0) {
            launchAdaptiveFlexiPolish(m_mesh, scene, params, m_timings.polishMs);
        }
    }

    VulkanExportBuffersGPU outBufs{};
    outBufs.d_outVerts   = d_exportVerts;
    outBufs.maxOutVerts  = m_maxExportVerts;
    outBufs.chunkOriginX = ox;
    outBufs.chunkOriginZ = oz;

    unsigned int exportVertCount = 0;
    launchStage4VulkanExport(m_mesh, scene, outBufs, params, exportVertCount, m_timings.exportMs);

    if (computeMetrics && m_mesh.numTris > 0) {
        launchStage5Metrics(m_mesh, scene, !params.useFlatCollapse, m_metrics, m_timings.metricsMs);
    }
    m_metrics.activeBlocks = activeBlocks;
    m_timings.totalMs = m_timings.scoutMs + m_timings.coarseExtractMs + m_timings.buildEdgesMs
                      + m_timings.evalEdgesMs + m_timings.splitMs + m_timings.flipMs
                      + m_timings.ohtakeSnapMs + m_timings.collapseMs + m_timings.polishMs
                      + m_timings.exportMs;

    if (exportVertCount < 3) return;

    m_hostExportScratch.resize(exportVertCount);
    checkCuda(cudaMemcpy(m_hostExportScratch.data(), d_exportVerts,
                         exportVertCount * sizeof(ExportVertexGPU), cudaMemcpyDeviceToHost),
              "cpy exportVerts D2H");

    // Fast 4-plane Sutherland-Hodgman chunk clip ([-0.015, 16.015]) + inward-normal boundary skirts.
    // One uniform tiny overlap (1.5 cm) for ALL triangles keeps coplanar vertical walls right on a chunk
    // border (like z=-304) completely intact without clipping holes, guarantees adjacent SDF & terrain
    // triangles share identical clipped vertices, and inward-normal skirts seal cross-chunk T-junctions.
    const size_t numTris = exportVertCount / 3;
    outVerts.reserve(exportVertCount + 2048);
    outIndices.reserve(exportVertCount + 3072);

    const float loBound = -0.015f;
    const float hiBound = 16.015f;
    const float borderEps = 1e-4f;
    const float skirtDepth = 0.16f;

    for (size_t t = 0; t < numTris; ++t) {
        const ExportVertexGPU& e0 = m_hostExportScratch[t * 3 + 0];
        const ExportVertexGPU& e1 = m_hostExportScratch[t * 3 + 1];
        const ExportVertexGPU& e2 = m_hostExportScratch[t * 3 + 2];

        float minX = std::min({e0.pos[0], e1.pos[0], e2.pos[0]});
        float maxX = std::max({e0.pos[0], e1.pos[0], e2.pos[0]});
        float minZ = std::min({e0.pos[2], e1.pos[2], e2.pos[2]});
        float maxZ = std::max({e0.pos[2], e1.pos[2], e2.pos[2]});

        // Fast path (>92% of triangles): strictly inside bounds and not touching any chunk border
        if (minX > loBound + borderEps && maxX < hiBound - borderEps &&
            minZ > loBound + borderEps && maxZ < hiBound - borderEps) {
            uint32_t base = (uint32_t)outVerts.size();
            Vertex v0{}, v1{}, v2{};
            std::memcpy(&v0, &e0, sizeof(Vertex)); v0.normal[3] = packFeatureTag((uint8_t)((e0.normal[3] >> 1) & 3));
            std::memcpy(&v1, &e1, sizeof(Vertex)); v1.normal[3] = packFeatureTag((uint8_t)((e1.normal[3] >> 1) & 3));
            std::memcpy(&v2, &e2, sizeof(Vertex)); v2.normal[3] = packFeatureTag((uint8_t)((e2.normal[3] >> 1) & 3));
            outVerts.push_back(v0);
            outVerts.push_back(v1);
            outVerts.push_back(v2);
            outIndices.push_back(base + 0);
            outIndices.push_back(base + 1);
            outIndices.push_back(base + 2);
            continue;
        }

        // Completely outside
        if (maxX <= loBound || minX >= hiBound || maxZ <= loBound || minZ >= hiBound) continue;

        // Compute outward face normal from original unclipped triangle (well-conditioned even for tiny clipped corners)
        float u0 = e1.pos[0] - e0.pos[0], u1 = e1.pos[1] - e0.pos[1], u2 = e1.pos[2] - e0.pos[2];
        float w0 = e2.pos[0] - e0.pos[0], w1 = e2.pos[1] - e0.pos[1], w2 = e2.pos[2] - e0.pos[2];
        float fn[3] = { u1 * w2 - u2 * w1, u2 * w0 - u0 * w2, u0 * w1 - u1 * w0 };
        float fnLen = std::sqrt(fn[0] * fn[0] + fn[1] * fn[1] + fn[2] * fn[2]);
        if (fnLen > 1e-8f) { fn[0] /= fnLen; fn[1] /= fnLen; fn[2] /= fnLen; }

        // Clip boundary-touching/straddling triangle against exact [0, 16] x [0, 16]
        ClipVert bufA[12], bufB[12];
        bufA[0] = fromExport(e0);
        bufA[1] = fromExport(e1);
        bufA[2] = fromExport(e2);
        int cnt = 3;
        cnt = clipPolyPlane(bufA, cnt, bufB, 0, loBound,  1.0f);
        cnt = clipPolyPlane(bufB, cnt, bufA, 0, hiBound, -1.0f);
        cnt = clipPolyPlane(bufA, cnt, bufB, 2, loBound,  1.0f);
        cnt = clipPolyPlane(bufB, cnt, bufA, 2, hiBound, -1.0f);

        if (cnt < 3) continue;

        uint32_t base = (uint32_t)outVerts.size();
        for (int i = 0; i < cnt; ++i) {
            outVerts.push_back(toVulkanVertex(bufA[i]));
        }
        for (int i = 1; i + 1 < cnt; ++i) {
            outIndices.push_back(base);
            outIndices.push_back(base + (uint32_t)i);
            outIndices.push_back(base + (uint32_t)(i + 1));
        }

        // Emit solid inward-normal skirts along any edge lying on a chunk boundary plane.
        // Extrusion direction stays strictly inside both the solid (-faceN) and the chunk (dot(ext, planeOut) <= 0),
        // so it never pokes into air or overhangs while sealing every cross-chunk T-junction pinhole.
        if (fnLen > 1e-8f) {
            for (int i = 0; i < cnt; ++i) {
                int j = (i + 1) % cnt;
                const ClipVert& ca = bufA[i];
                const ClipVert& cb = bufA[j];

                float planeOut[3] = {0.0f, 0.0f, 0.0f};
                if      (ca.pos[0] <= loBound + borderEps && cb.pos[0] <= loBound + borderEps) planeOut[0] = -1.0f;
                else if (ca.pos[0] >= hiBound - borderEps && cb.pos[0] >= hiBound - borderEps) planeOut[0] =  1.0f;
                else if (ca.pos[2] <= loBound + borderEps && cb.pos[2] <= loBound + borderEps) planeOut[2] = -1.0f;
                else if (ca.pos[2] >= hiBound - borderEps && cb.pos[2] >= hiBound - borderEps) planeOut[2] =  1.0f;
                else continue;

                float dx = cb.pos[0] - ca.pos[0];
                float dy = cb.pos[1] - ca.pos[1];
                float dz = cb.pos[2] - ca.pos[2];
                if (dx * dx + dy * dy + dz * dz < 1e-10f) continue;

                float ex = -fn[0], ey = -fn[1], ez = -fn[2];
                float dotOut = ex * planeOut[0] + ey * planeOut[1] + ez * planeOut[2];
                if (dotOut > 0.0f) {
                    ex -= planeOut[0] * dotOut;
                    ey -= planeOut[1] * dotOut;
                    ez -= planeOut[2] * dotOut;
                }
                float eLen = std::sqrt(ex * ex + ey * ey + ez * ez);
                if (eLen < 0.15f) continue;
                ex /= eLen; ey /= eLen; ez /= eLen;

                Vertex vA = outVerts[base + (uint32_t)i];
                Vertex vB = outVerts[base + (uint32_t)j];
                Vertex vA2 = vA;
                Vertex vB2 = vB;
                vA2.pos[0] = std::clamp(vA.pos[0] + ex * skirtDepth, loBound, hiBound);
                vA2.pos[1] = vA.pos[1] + ey * skirtDepth;
                vA2.pos[2] = std::clamp(vA.pos[2] + ez * skirtDepth, loBound, hiBound);
                vB2.pos[0] = std::clamp(vB.pos[0] + ex * skirtDepth, loBound, hiBound);
                vB2.pos[1] = vB.pos[1] + ey * skirtDepth;
                vB2.pos[2] = std::clamp(vB.pos[2] + ez * skirtDepth, loBound, hiBound);

                float da2 = (vA2.pos[0] - vA.pos[0]) * (vA2.pos[0] - vA.pos[0])
                          + (vA2.pos[1] - vA.pos[1]) * (vA2.pos[1] - vA.pos[1])
                          + (vA2.pos[2] - vA.pos[2]) * (vA2.pos[2] - vA.pos[2]);
                float db2 = (vB2.pos[0] - vB.pos[0]) * (vB2.pos[0] - vB.pos[0])
                          + (vB2.pos[1] - vB.pos[1]) * (vB2.pos[1] - vB.pos[1])
                          + (vB2.pos[2] - vB.pos[2]) * (vB2.pos[2] - vB.pos[2]);
                if (da2 < 1e-8f && db2 < 1e-8f) continue;

                // Verify outward normal of (vA2, vB2, vB) faces +planeOut
                float ax = vB2.pos[0] - vA2.pos[0], ay = vB2.pos[1] - vA2.pos[1], az = vB2.pos[2] - vA2.pos[2];
                float bx = vB.pos[0]  - vA2.pos[0], by = vB.pos[1]  - vA2.pos[1], bz = vB.pos[2]  - vA2.pos[2];
                float nx = ay * bz - az * by;
                float ny = az * bx - ax * bz;
                float nz = ax * by - ay * bx;
                bool flipWind = (nx * planeOut[0] + ny * planeOut[1] + nz * planeOut[2]) < 0.0f;

                uint32_t sBase = (uint32_t)outVerts.size();
                outVerts.push_back(vA2);
                outVerts.push_back(vB2);
                outVerts.push_back(vB);
                outVerts.push_back(vA);
                if (!flipWind) {
                    outIndices.push_back(sBase + 0); outIndices.push_back(sBase + 1); outIndices.push_back(sBase + 2);
                    outIndices.push_back(sBase + 0); outIndices.push_back(sBase + 2); outIndices.push_back(sBase + 3);
                } else {
                    outIndices.push_back(sBase + 0); outIndices.push_back(sBase + 2); outIndices.push_back(sBase + 1);
                    outIndices.push_back(sBase + 0); outIndices.push_back(sBase + 3); outIndices.push_back(sBase + 2);
                }
            }
        }
    }
}

bool ChunkSDFEngine::exportLastMeshOBJ(const std::string& filename) const {
    if (!m_initialized || m_mesh.numVerts <= 0 || m_mesh.numTris <= 0) return false;
    std::vector<float3> hVerts(m_mesh.numVerts);
    std::vector<int3>   hTris(m_mesh.numTris);
    std::vector<uint8_t> hAlive(m_mesh.numTris);

    cudaMemcpy(hVerts.data(), m_mesh.d_vPos, m_mesh.numVerts * sizeof(float3), cudaMemcpyDeviceToHost);
    cudaMemcpy(hTris.data(),  m_mesh.d_tVerts, m_mesh.numTris * sizeof(int3), cudaMemcpyDeviceToHost);
    cudaMemcpy(hAlive.data(), m_mesh.d_tAlive, m_mesh.numTris * sizeof(uint8_t), cudaMemcpyDeviceToHost);

    std::ofstream out(filename);
    if (!out) return false;
    out << "# MineCraftSDF Export (SDFRefine CUDA Adaptive Mesh)\n";
    for (const auto& v : hVerts) {
        out << "v " << v.x << " " << v.y << " " << v.z << "\n";
    }
    for (int t = 0; t < m_mesh.numTris; ++t) {
        if (!hAlive[t]) continue;
        out << "f " << (hTris[t].x + 1) << " " << (hTris[t].y + 1) << " " << (hTris[t].z + 1) << "\n";
    }
    return out.good();
}
