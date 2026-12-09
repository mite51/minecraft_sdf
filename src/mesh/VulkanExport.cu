#include "AdaptiveMesh.cuh"
#include "../sdf/SDFEval.cuh"
#include <cub/cub.cuh>
#include <device_launch_parameters.h>
#include <cmath>

// ============================================================================
// Stage 4: Export Chunk-Culled Alive Triangles to Vulkan Vertex Format (32B)
// ============================================================================

// Device copy of MineCraftBrush Block -> TexLayer + style high-nibble mapping (matches src/blocks.h)
__device__ __forceinline__ uint8_t blockBaseTexture(int mat, float ny) {
    // TexLayer: 0=GRASS_TOP, 1=GRASS_SIDE, 2=DIRT, 3=STONE, 4=SAND,
    //           5=LOG_SIDE, 6=LOG_TOP, 7=LEAVES, 8=PLANKS, 9=SNOW, 10=BRICK
    // High nibble styles: 0x10=ASHLAR, 0x20=CLOTH, 0x30=GILT, 0x40=LAMP
    switch (mat) {
        case 1:  return (ny > 0.58f) ? 0u : 2u;                  // GRASS -> top/dirt
        case 2:  return 2u;                                       // DIRT
        case 3:  return 3u;                                       // STONE
        case 4:  return 4u;                                       // SAND
        case 5:  return (fabsf(ny) > 0.7f) ? 6u : 5u;             // LOG
        case 6:  return 7u;                                       // LEAVES
        case 7:  return 8u;                                       // PLANKS
        case 8:  return 9u;                                       // SNOW
        case 9:  return 10u;                                      // BRICK
        case 10: return (uint8_t)(0x10u | 3u);                    // ASHLAR
        case 11: return (uint8_t)(0x20u | 8u);                    // CRIMSON_CLOTH
        case 12: return (uint8_t)(0x30u | 4u);                    // GILT
        case 13: return (uint8_t)(0x40u | 4u);                    // AMBER_GLASS
        case 14: return (fabsf(ny) > 0.7f) ? 6u : 5u;             // TREE_WOOD
        case 15: return 7u;                                       // TREE_LEAF
        default: return 3u;                                       // STONE fallback
    }
}

__device__ __forceinline__ int8_t packNormDev(float v) {
    float c = sdfClampf(v, -1.0f, 1.0f) * 127.0f;
    return (int8_t)lrintf(c);
}

// Check if triangle overlaps [chunkOriginX, chunkOriginX+16] x [chunkOriginZ, chunkOriginZ+16] (with tiny seam overlap)
__device__ __forceinline__ bool triOverlapsChunk(
    const float3& p0, const float3& p1, const float3& p2,
    float ox, float oz)
{
    float minX = fminf(p0.x, fminf(p1.x, p2.x));
    float maxX = fmaxf(p0.x, fmaxf(p1.x, p2.x));
    float minZ = fminf(p0.z, fminf(p1.z, p2.z));
    float maxZ = fmaxf(p0.z, fmaxf(p1.z, p2.z));
    const float eps = 0.03f;
    if (maxX <= ox - eps || minX >= ox + 16.0f + eps) return false;
    if (maxZ <= oz - eps || minZ >= oz + 16.0f + eps) return false;
    return true;
}

__global__ void kCountVisibleChunkTris(
    AdaptiveMeshGPU mesh, float ox, float oz,
    unsigned int* d_outCounts, int numTris)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris) return;
    if (!mesh.d_tAlive[t]) {
        d_outCounts[t] = 0u;
        return;
    }
    int3 tv = mesh.d_tVerts[t];
    float3 p0 = mesh.d_vPos[tv.x];
    float3 p1 = mesh.d_vPos[tv.y];
    float3 p2 = mesh.d_vPos[tv.z];
    d_outCounts[t] = triOverlapsChunk(p0, p1, p2, ox, oz) ? 1u : 0u;
}

// Probe upward from the top of a side/steep triangle to detect a genuine sky-exposed grassy/snowy/mossy rim
__device__ inline bool probeRimFinish(
    float3 pTop, float3 n, const SDFSceneGPU& scene,
    uint8_t& outFinish, float& outRimWorldY, float& outAvailDrop)
{
    if (n.y > 0.55f || n.y < -0.35f) return false;

    // Step slightly inward into the solid along -n, then march upward up to 0.65 blocks to find the rim
    float3 pIn = pTop - n * 0.05f;
    float prevD = evalSDFDist(pIn, scene);
    if (prevD > 0.08f) return false;

    const float maxProbe = 0.65f;
    const int steps = 7;
    const float stepH = maxProbe / (float)steps;

    for (int s = 1; s <= steps; ++s) {
        float h = (float)s * stepH;
        float3 probe = make_float3(pIn.x, pIn.y + h, pIn.z);
        SDFEvalResult r = evalUnifiedSDF(probe, scene);
        if (r.dist > 0.0f) {
            float denom = r.dist - prevD;
            float frac = (fabsf(denom) > 1e-5f) ? sdfClampf(-prevD / denom, 0.0f, 1.0f) : 0.5f;
            float rimH = ((float)(s - 1) + frac) * stepH;
            float3 rimPt = make_float3(pIn.x, pIn.y + rimH, pIn.z);
            // Verify open sky above the rim so thin recessed ledges under parapets/walls never sprout stray moss
            if (evalSDFDist(make_float3(rimPt.x, rimPt.y + 0.35f, rimPt.z), scene) < 0.25f) return false;
            if (evalSDFDist(make_float3(rimPt.x, rimPt.y + 0.80f, rimPt.z), scene) < 0.50f) return false;
            SDFEvalResult rimEval = evalUnifiedSDF(rimPt, scene);
            if (rimEval.finish != 0) {
                float3 rimN = evalSDFGradient(rimPt, scene, 0.012f);
                FinishInfo fi = sdfFinishInfo((uint8_t)rimEval.finish);
                if (rimN.y >= fi.minNormalY) {
                    outFinish = (uint8_t)rimEval.finish;
                    outRimWorldY = rimPt.y;
                    outAvailDrop = 0.65f;
                    return true;
                }
            }
            return false;
        }
        prevD = r.dist;
    }
    return false;
}

__global__ void kExportVulkanChunkTris(
    AdaptiveMeshGPU mesh, SDFSceneGPU scene, VulkanExportBuffersGPU out,
    const unsigned int* d_triOffsets, RefinementParams params, int numTris)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris || !mesh.d_tAlive[t]) return;

    int3 tv = mesh.d_tVerts[t];
    float3 p[3] = { mesh.d_vPos[tv.x], mesh.d_vPos[tv.y], mesh.d_vPos[tv.z] };
    if (!triOverlapsChunk(p[0], p[1], p[2], out.chunkOriginX, out.chunkOriginZ)) return;

    unsigned int writeBase = d_triOffsets[t] * 3;
    if (writeBase + 2 >= out.maxOutVerts) return;

    float3 vn[3] = { mesh.d_vNormal[tv.x], mesh.d_vNormal[tv.y], mesh.d_vNormal[tv.z] };
    uint8_t vf[3] = { mesh.d_vFeature[tv.x], mesh.d_vFeature[tv.y], mesh.d_vFeature[tv.z] };

    float3 faceN = normalize3(cross3(p[1] - p[0], p[2] - p[0]));
    float3 centroid = (p[0] + p[1] + p[2]) * (1.0f / 3.0f);

    // Evaluate dominant material & finish slightly inward from triangle centroid
    SDFEvalResult rC = evalUnifiedSDF(centroid - faceN * 0.006f, scene);
    int mat = rC.material;
    int triFin = rC.finish;
    int8_t isPureTerrain = (rC.primID == 0) ? 1 : 0;

    uint8_t baseTex = blockBaseTexture(mat, faceN.y);
    FinishInfo fi = sdfFinishInfo((uint8_t)triFin);

    bool isUpwardCap = (triFin != 0) && (faceN.y >= fi.minNormalY);
    uint8_t finId = isUpwardCap ? (uint8_t)triFin : 0u;
    uint8_t finDepth = isUpwardCap ? fi.fringeDepth : 0u;
    uint8_t finTex = isUpwardCap ? fi.texture : 0u;

    // Probe from the highest point on the triangle so fringe coverage never pops per-triangle
    bool hasRimSkirt = false;
    uint8_t rimFin = 0;
    float rimWorldY = 0.0f, rimDrop = 0.0f;
    if (!isUpwardCap) {
        float3 pHigh = p[0];
        if (p[1].y > pHigh.y) pHigh = p[1];
        if (p[2].y > pHigh.y) pHigh = p[2];
        float3 pProbe = mix3(pHigh, centroid, 0.25f);
        hasRimSkirt = probeRimFinish(pProbe, faceN, scene, rimFin, rimWorldY, rimDrop);
        if (hasRimSkirt) {
            FinishInfo rfi = sdfFinishInfo(rimFin);
            finId = rimFin;
            finDepth = rfi.fringeDepth;
            finTex = rfi.texture;
        }
    }

    float cosCrease = cosf(params.creaseAngleDeg * 0.0174532925f);
    float triScale = fmaxf(len3(p[1] - p[0]), fmaxf(len3(p[2] - p[1]), len3(p[0] - p[2])));
    // Detect genuinely flat planar faces (walls, slabs, parapets) so edge-adjacent vertices don't leak rounded normals across flat faces
    float3 centGrad = evalSDFGradient(centroid, scene, fmaxf(triScale * 0.004f, 4e-4f));
    bool isFlatPlanarFace = (dot3(centGrad, faceN) > 0.992f);

    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        float3 nOut = vn[i];
        if (params.creaseSplitNormals) {
            float nd = dot3(vn[i], faceN);
            bool needSplit = (nd < cosCrease) || (vf[i] == VERT_CREASE) || (vf[i] == VERT_CORNER) ||
                             (isFlatPlanarFace && nd < 0.975f);
            if (needSplit) {
                float3 inward = mix3(p[i], centroid, 0.28f);
                nOut = evalSDFGradient(inward, scene, fmaxf(triScale * 0.004f, 4e-4f));
                if (dot3(nOut, faceN) < 0.45f) nOut = faceN;
            }
        }

        ExportVertexGPU v{};
        v.pos[0] = p[i].x - out.chunkOriginX;
        v.pos[1] = p[i].y;
        v.pos[2] = p[i].z - out.chunkOriginZ;

        v.normal[0] = packNormDev(nOut.x);
        v.normal[1] = packNormDev(nOut.y);
        v.normal[2] = packNormDev(nOut.z);
        // Pack (isPureTerrain in bit 0) + (vf[i] in bits 4..5, scaled for SNORM feature visualization after clipping!)
        // During export: low nibble bit 0 = isPureTerrain, bits 1..2 = vf[i] (0..3)
        v.normal[3] = (int8_t)((isPureTerrain ? 1 : 0) | ((int)(vf[i] & 3u) << 1));

        if (isUpwardCap) {
            v.uv[0] = -1.0f;
            v.uv[1] = 1.0f;
        } else if (hasRimSkirt) {
            // World-consistent distance below rim so fringe fades cleanly without triangle seams
            float vDist = fmaxf(0.0f, rimWorldY - p[i].y);
            v.uv[0] = vDist;
            v.uv[1] = rimDrop;
        } else {
            v.uv[0] = 0.0f;
            v.uv[1] = 0.0f;
        }

        v.blend[0] = 0;
        v.blend[1] = 0;
        v.blend[2] = 255;
        v.blend[3] = 255;

        v.layers[0] = baseTex;
        v.layers[1] = finId;
        v.layers[2] = finDepth;
        v.layers[3] = finTex;

        out.d_outVerts[writeBase + i] = v;
    }
}

// ============================================================================
// Stage 5: GPU Surface Error, Sliver Angle Metrics & Topology Integrity Verifier
// ============================================================================

struct DeviceMetricsAccum {
    unsigned int maxErrInt;
    float        sumSqErr;
    unsigned int sampleCount;
    unsigned int minAngleInt;
    float        sumMinAngleDeg;
    unsigned int aliveTriCount;
    unsigned int sliverCount;
    unsigned int integrityErrors;
};

__global__ void kComputeQualityMetrics(AdaptiveMeshGPU mesh, SDFSceneGPU scene, int numTris, DeviceMetricsAccum* acc) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris || !mesh.d_tAlive[t]) return;

    int3 tv = mesh.d_tVerts[t];
    float3 p0 = mesh.d_vPos[tv.x];
    float3 p1 = mesh.d_vPos[tv.y];
    float3 p2 = mesh.d_vPos[tv.z];

    float3 samples[7] = {
        (p0 + p1) * 0.5f,
        (p1 + p2) * 0.5f,
        (p2 + p0) * 0.5f,
        (p0 + p1 + p2) * (1.0f / 3.0f),
        (p0 * 0.6f + p1 * 0.2f + p2 * 0.2f),
        (p0 * 0.2f + p1 * 0.6f + p2 * 0.2f),
        (p0 * 0.2f + p1 * 0.2f + p2 * 0.6f)
    };

    float localMax = 0.0f;
    float localSumSq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        float e = fabsf(evalSDFDist(samples[i], scene));
        localMax = fmaxf(localMax, e);
        localSumSq += e * e;
    }

    float3 ab = p1 - p0, ac = p2 - p0, bc = p2 - p1;
    float lab = len3(ab), lac = len3(ac), lbc = len3(bc);
    float minAng = 0.0f;
    if (lab > 1e-8f && lac > 1e-8f && lbc > 1e-8f) {
        float a0 = acosf(sdfClampf(dot3(ab, ac) / (lab * lac), -1.0f, 1.0f));
        float a1 = acosf(sdfClampf(dot3(-ab, bc) / (lab * lbc), -1.0f, 1.0f));
        float a2 = acosf(sdfClampf(dot3(-ac, -bc) / (lac * lbc), -1.0f, 1.0f));
        minAng = fminf(a0, fminf(a1, a2)) * (180.0f / 3.14159265f);
    }

    atomicMax(&acc->maxErrInt, (unsigned int)__float_as_int(localMax));
    atomicAdd(&acc->sumSqErr, localSumSq);
    atomicAdd(&acc->sampleCount, 7u);
    atomicMin(&acc->minAngleInt, (unsigned int)(minAng * 1000.0f));
    atomicAdd(&acc->sumMinAngleDeg, minAng);
    atomicAdd(&acc->aliveTriCount, 1u);
    if (minAng < 15.0f) atomicAdd(&acc->sliverCount, 1u);
}

__global__ void kVerifyTopology(AdaptiveMeshGPU mesh, int numTris, DeviceMetricsAccum* acc) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris || !mesh.d_tAlive[t]) return;

    int3 tv = mesh.d_tVerts[t];
    int3 te = mesh.d_tEdges[t];
    int v[3] = { tv.x, tv.y, tv.z };
    int e[3] = { te.x, te.y, te.z };

    for (int s = 0; s < 3; ++s) {
        int eid = e[s];
        if (eid < 0 || eid >= mesh.numEdges) {
            atomicAdd(&acc->integrityErrors, 1u);
            continue;
        }
        if (!(mesh.d_eFlags[eid] & EDGE_ALIVE)) {
            atomicAdd(&acc->integrityErrors, 1u);
            continue;
        }
        int va = v[s], vb = v[(s + 1) % 3];
        int ev0 = mesh.d_eV0[eid], ev1 = mesh.d_eV1[eid];
        if (!((ev0 == va && ev1 == vb) || (ev0 == vb && ev1 == va))) {
            atomicAdd(&acc->integrityErrors, 1u);
        }
        if (!(mesh.d_eFlags[eid] & EDGE_NON_MANIFOLD)) {
            if (mesh.d_eT0[eid] != t && mesh.d_eT1[eid] != t) {
                atomicAdd(&acc->integrityErrors, 1u);
            }
        }
    }
}

extern "C" void launchStage4VulkanExport(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, const VulkanExportBuffersGPU& outBufs,
    const RefinementParams& params, unsigned int& outRenderVertCount, float& outExportMs)
{
    outRenderVertCount = 0;
    if (mesh.numTris <= 0) { outExportMs = 0.0f; return; }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    int threads = 256;
    int blocks = (mesh.numTris + threads - 1) / threads;
    unsigned int* d_counts  = mesh.d_edgeConfirm;
    unsigned int* d_offsets = mesh.d_edgeScan;

    kCountVisibleChunkTris<<<blocks, threads>>>(mesh, outBufs.chunkOriginX, outBufs.chunkOriginZ, d_counts, mesh.numTris);
    cub::DeviceScan::ExclusiveSum(mesh.d_cubTemp, mesh.cubTempBytes, d_counts, d_offsets, mesh.numTris);

    unsigned int lastCount = 0, lastOffset = 0;
    cudaMemcpy(&lastCount,  d_counts  + (mesh.numTris - 1), sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&lastOffset, d_offsets + (mesh.numTris - 1), sizeof(unsigned int), cudaMemcpyDeviceToHost);
    unsigned int visibleTris = lastCount + lastOffset;
    unsigned int maxTrisOut = outBufs.maxOutVerts / 3;
    if (visibleTris > maxTrisOut) visibleTris = maxTrisOut;
    outRenderVertCount = visibleTris * 3;

    if (visibleTris > 0) {
        kExportVulkanChunkTris<<<blocks, threads>>>(mesh, scene, outBufs, d_offsets, params, mesh.numTris);
    }

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&outExportMs, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}

extern "C" void launchStage5Metrics(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, bool verifyTopo,
    MeshQualityMetrics& outMetrics, float& outMetricsMs)
{
    outMetrics = MeshQualityMetrics();
    outMetrics.numVerts = mesh.numVerts;
    outMetrics.numEdges = mesh.numEdges;
    if (mesh.numTris <= 0) { outMetricsMs = 0.0f; return; }

    static DeviceMetricsAccum* d_acc = nullptr;
    if (!d_acc) cudaMalloc(&d_acc, sizeof(DeviceMetricsAccum));

    DeviceMetricsAccum init{};
    init.minAngleInt = 180000u;
    cudaMemcpy(d_acc, &init, sizeof(DeviceMetricsAccum), cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    int threads = 256;
    int blocks = (mesh.numTris + threads - 1) / threads;
    kComputeQualityMetrics<<<blocks, threads>>>(mesh, scene, mesh.numTris, d_acc);
    if (verifyTopo) {
        kVerifyTopology<<<blocks, threads>>>(mesh, mesh.numTris, d_acc);
    }

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&outMetricsMs, ev0, ev1);

    DeviceMetricsAccum h{};
    cudaMemcpy(&h, d_acc, sizeof(DeviceMetricsAccum), cudaMemcpyDeviceToHost);

    float maxErr = 0.0f;
    memcpy(&maxErr, &h.maxErrInt, sizeof(float));

    outMetrics.numTris = (int)h.aliveTriCount;
    outMetrics.maxSdfError = maxErr;
    outMetrics.rmsSdfError = (h.sampleCount > 0) ? sqrtf(h.sumSqErr / (float)h.sampleCount) : 0.0f;
    outMetrics.minAngleDeg = (h.aliveTriCount > 0) ? ((float)h.minAngleInt * 0.001f) : 0.0f;
    outMetrics.avgMinAngleDeg = (h.aliveTriCount > 0) ? (h.sumMinAngleDeg / (float)h.aliveTriCount) : 0.0f;
    outMetrics.sliverCount = (int)h.sliverCount;
    outMetrics.integrityErrors = (int)h.integrityErrors;

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}
