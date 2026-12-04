#pragma once

#include "../sdf/SDFTypes.cuh"
#include <cstdint>

#ifdef __CUDACC__
__device__ __host__ __forceinline__ float clampf(float v, float lo, float hi) { return sdfClampf(v, lo, hi); }
__device__ __host__ __forceinline__ float mixf(float a, float b, float t) { return sdfMixf(a, b, t); }
#endif

#define SDF_BLOCK_SIZE 8
#define SDF_BLOCK_SIZE_CUBED (SDF_BLOCK_SIZE * SDF_BLOCK_SIZE * SDF_BLOCK_SIZE)

// Edge flags
enum EdgeFlags : uint8_t {
    EDGE_ALIVE        = 1 << 0,
    EDGE_NEEDS_SPLIT  = 1 << 1,
    EDGE_IS_CREASE    = 1 << 2,
    EDGE_IS_MAT_SEAM  = 1 << 3,
    EDGE_NON_MANIFOLD = 1 << 4
};

// Vertex feature tags
enum VertFeature : uint8_t {
    VERT_SMOOTH   = 0,
    VERT_CREASE   = 1,
    VERT_CORNER   = 2,
    VERT_MAT_SEAM = 3
};

// Stage 1 coarse mode
enum class CoarseBaseMode : int {
    SurfaceNets = 0,
    DualContouringQEF = 1
};

struct RefinementParams {
    CoarseBaseMode baseMode = CoarseBaseMode::SurfaceNets;
    float coarseCellSize = 0.20f;    // Coarse voxel size in blocks (0.05 .. 1.0)
    float errorThreshold = 0.008f;   // Target max |f(p)| error in blocks
    int   maxRounds = 8;             // Max refinement rounds (0..16)
    int   edgeSamples = 5;           // K samples along each edge (1..15)
    int   maxTrisBudget = 250000;    // Per-chunk safety cap on triangles
    float minEdgeLength = 0.025f;    // Stop splitting below this length (blocks)

    float flexiLambdaDev = 0.005f;   // L_dev regularization weight for Stage 3.5 polish

    bool  useManifoldCells = true;   // Multi-vertex manifold cells w/ Asymptotic Decider
    bool  useFlexiDiag = true;       // FlexiCubes-style optimal quad diagonal choice
    bool  useCentroidCheck = true;   // Split longest edge if triangle centroid error > threshold
    bool  useMaterialSeams = true;   // Refine & align edges at primID transitions
    bool  useOhtakeFlips = true;     // Parallel SDF-error + Delaunay edge flips
    int   flipsPerRound = 2;
    bool  useOhtakeQEF = true;       // Dual-Primal centroid-plane QEF vertex snap & relax
    float relaxStrength = 0.18f;     // Tangential smoothing on smooth vertices
    bool  useFlatCollapse = false;   // Optional Stage 3 flat-region edge collapse
    bool  useFlexiAdamPolish = false;// Optional Stage 3.5: 7-pt barycentric GN vertex polish
    int   polishSteps = 16;          // Number of GN polish steps (0..80)
    bool  creaseSplitNormals = true; // Sharp normals across creases in render export
    float creaseAngleDeg = 35.0f;    // Angle threshold for sharp normals
};

struct KernelTimings {
    float scoutMs = 0.0f;
    float coarseExtractMs = 0.0f;
    float buildEdgesMs = 0.0f;
    float evalEdgesMs = 0.0f;
    float splitMs = 0.0f;
    float flipMs = 0.0f;
    float ohtakeSnapMs = 0.0f;
    float collapseMs = 0.0f;
    float polishMs = 0.0f;
    float exportMs = 0.0f;
    float metricsMs = 0.0f;
    float totalMs = 0.0f;
    int   roundsExecuted = 0;
    int   totalSplits = 0;
    int   totalFlips = 0;
    int   totalCollapses = 0;
};

struct MeshQualityMetrics {
    int   numVerts = 0;
    int   numTris = 0;
    int   numEdges = 0;
    int   activeBlocks = 0;
    float maxSdfError = 0.0f;
    float rmsSdfError = 0.0f;
    float minAngleDeg = 0.0f;
    float avgMinAngleDeg = 0.0f;
    int   sliverCount = 0;
    int   integrityErrors = 0;
};

// Coarse grid buffers (sparse 8^3 macro-blocks)
struct CoarseGridGPU {
    float3 origin;
    float  cellSize;
    unsigned int width, height, depth;
    int3   blocksDim;
    int    maxBlocks;
    int    maxActiveBlocks;
    int    allocBlocks;
    int    allocActiveBlocks;

    int*          d_activeBlocks = nullptr;
    int*          d_activeBlockCount = nullptr;
    int*          d_blockToActiveId = nullptr;
    unsigned char* d_cornerMasks = nullptr;
    uint32_t*     d_cellEdgeCompMask = nullptr;
    unsigned int* d_cellCounts = nullptr;
    unsigned int* d_cellVertexOffsets = nullptr;
    unsigned int* d_quadCounts = nullptr;
    unsigned int* d_quadOffsets = nullptr;
};

// Dynamic indexed manifold mesh stored in SoA device buffers
struct AdaptiveMeshGPU {
    int maxVerts = 0;
    int maxTris  = 0;
    int maxEdges = 0;

    int numVerts = 0;
    int numTris  = 0;
    int numEdges = 0;

    // Vertices
    float3*  d_vPos = nullptr;
    float3*  d_vNormal = nullptr;
    int*     d_vPrimID = nullptr;
    uint8_t* d_vFeature = nullptr;

    // Triangles: v=(v0,v1,v2) CCW; e=(e01,e12,e20)
    int3*    d_tVerts = nullptr;
    int3*    d_tEdges = nullptr;
    uint8_t* d_tAlive = nullptr;

    // Edges: separate t0/t1 arrays ensure race-free concurrent outer-edge updates
    int*     d_eV0 = nullptr;
    int*     d_eV1 = nullptr;
    int*     d_eT0 = nullptr;
    int*     d_eT1 = nullptr;
    float*   d_eError = nullptr;
    float3*  d_eSplitPos = nullptr;
    uint8_t* d_eFlags = nullptr;

    // Split / Flip voting & scan scratch
    int*          d_triVote = nullptr;
    int*          d_vertVote = nullptr;
    unsigned int* d_edgeConfirm = nullptr;
    unsigned int* d_edgeScan = nullptr;
    float*        d_flipGain = nullptr;

    // Ohtake Dual-Primal vertex plane QEF accumulators
    float*   d_vQefA = nullptr;
    float*   d_vQefB = nullptr;
    float*   d_vRelaxSum = nullptr;
    float*   d_vWeightSum = nullptr;
    float*   d_vRelaxCount = nullptr;
    float*   d_vMinNormalDot = nullptr;
    float*   d_vMaxEdgeLen = nullptr;

    // Edge existence hash table
    uint64_t* d_edgeHashKeys = nullptr;
    int       edgeHashCapacity = 0;

    // Radix sort scratch for initial edge table construction
    uint64_t* d_halfEdgeKeysIn = nullptr;
    uint64_t* d_halfEdgeKeysOut = nullptr;
    uint32_t* d_halfEdgeValsIn = nullptr;
    uint32_t* d_halfEdgeValsOut = nullptr;
    unsigned int* d_heIsHead = nullptr;
    unsigned int* d_heEdgeIds = nullptr;

    // CUB temp storage
    void*  d_cubTemp = nullptr;
    size_t cubTempBytes = 0;
};

// Binary-compatible with src/vertex.h :: Vertex (32 bytes)
struct ExportVertexGPU {
    float   pos[3];    // chunk-local position
    int8_t  normal[4]; // xyz = signed normalized normal; w = 1 if pure terrain (primID==0), 0 otherwise
    float   uv[2];     // distance below rim (-1 for cap), available exposed drop
    uint8_t blend[4];  // grass/snow spread proximity & clearance
    uint8_t layers[4]; // base texture (with high-nibble style), finish ID, fringe depth, finish texture
};
static_assert(sizeof(ExportVertexGPU) == 32, "ExportVertexGPU must match Vertex (32 bytes)");

struct VulkanExportBuffersGPU {
    ExportVertexGPU* d_outVerts = nullptr;
    unsigned int     maxOutVerts = 0;
    float            chunkOriginX = 0.0f;
    float            chunkOriginZ = 0.0f;
};
