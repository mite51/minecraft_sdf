#pragma once

#include "AdaptiveMesh.cuh"
#include "../vertex.h"
#include <cstdint>
#include <string>
#include <vector>

struct TerrainChunkUpload {
    int     chunkOriginX = 0;
    int     chunkOriginZ = 0;
    bool    enabled = true;
    float   cornerH[TERRAIN_GRID_CORNERS * TERRAIN_GRID_CORNERS]{};
    uint8_t colMat[TERRAIN_GRID_COLS * TERRAIN_GRID_COLS]{};
    uint8_t colFinish[TERRAIN_GRID_COLS * TERRAIN_GRID_COLS]{};
    int16_t shapedY[TERRAIN_GRID_COLS * TERRAIN_GRID_COLS]{};
};

class ChunkSDFEngine {
public:
    ChunkSDFEngine();
    ~ChunkSDFEngine();

    ChunkSDFEngine(const ChunkSDFEngine&) = delete;
    ChunkSDFEngine& operator=(const ChunkSDFEngine&) = delete;

    // Mesh a single 16x16 chunk combining its heightmap terrain, voxel edits, and overlapping SDF primitives.
    void meshChunk(
        const TerrainChunkUpload& terrain,
        float yMin, float yMax,
        const std::vector<VoxelOpGPU>& voxelOps,
        const std::vector<SDFPrimitive>& primitives,
        const RefinementParams& params,
        std::vector<Vertex>& outVerts,
        std::vector<uint32_t>& outIndices,
        bool computeMetrics = false);

    // Export the most recently built GPU chunk mesh to Wavefront OBJ
    bool exportLastMeshOBJ(const std::string& filename) const;

    const KernelTimings& lastTimings() const { return m_timings; }
    const MeshQualityMetrics& lastMetrics() const { return m_metrics; }

private:
    void ensureAllocated(int reqVerts, int reqTris);
    void ensureGridCapacity(int reqBlocks, int reqActiveBlocks);
    void freeMeshBuffers();
    void freeAll();

    bool m_initialized = false;

    CoarseGridGPU    m_grid{};
    AdaptiveMeshGPU  m_mesh{};

    // Device scene upload buffers
    float*           d_cornerH = nullptr;
    uint8_t*         d_colMat = nullptr;
    uint8_t*         d_colFinish = nullptr;
    int16_t*         d_shapedY = nullptr;

    VoxelOpGPU*      d_voxelOps = nullptr;
    size_t           m_voxelOpsCap = 0;

    SDFPrimitive*    d_primitives = nullptr;
    size_t           m_primsCap = 0;

    ExportVertexGPU* d_exportVerts = nullptr;
    unsigned int     m_maxExportVerts = 0;

    std::vector<ExportVertexGPU> m_hostExportScratch;

    KernelTimings      m_timings{};
    MeshQualityMetrics m_metrics{};
};
