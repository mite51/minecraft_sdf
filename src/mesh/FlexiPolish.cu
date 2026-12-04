#include "AdaptiveMesh.cuh"
#include "../sdf/SDFEval.cuh"
#include <device_launch_parameters.h>
#include <cmath>

// ============================================================================
// Stage 3.5 (Optional): Lipschitz-Safe 7-Point Barycentric Gauss-Newton Polish
// ============================================================================

struct PolishScratch {
    float3* d_vAnc = nullptr;
    float*  d_grad = nullptr;
    int     capVerts = 0;

    void ensure(int nVerts) {
        if (nVerts <= capVerts) return;
        if (d_vAnc) cudaFree(d_vAnc);
        if (d_grad) cudaFree(d_grad);
        capVerts = (nVerts < 65536) ? 65536 : nVerts * 2;
        cudaMalloc(&d_vAnc, capVerts * sizeof(float3));
        cudaMalloc(&d_grad, capVerts * 3 * sizeof(float));
    }
    ~PolishScratch() {
        if (d_vAnc) cudaFree(d_vAnc);
        if (d_grad) cudaFree(d_grad);
    }
};

static PolishScratch g_polishScratch;

__global__ void kInitAdaptivePolish(const AdaptiveMeshGPU mesh, float3* d_anchor, float* d_minScale, int numVerts) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= numVerts) return;
    d_anchor[v] = mesh.d_vPos[v];
    d_minScale[v] = 1e6f;
}

__global__ void kAccumMinEdgeScale(const AdaptiveMeshGPU mesh, float* d_minScale, int numTris) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris || !mesh.d_tAlive[t]) return;
    int3 tv = mesh.d_tVerts[t];
    float3 p0 = mesh.d_vPos[tv.x], p1 = mesh.d_vPos[tv.y], p2 = mesh.d_vPos[tv.z];
    float l01 = len3(p1 - p0);
    float l12 = len3(p2 - p1);
    float l20 = len3(p0 - p2);
    float s0 = fmaxf(fminf(l01, l20), 1e-4f);
    float s1 = fmaxf(fminf(l01, l12), 1e-4f);
    float s2 = fmaxf(fminf(l12, l20), 1e-4f);
    atomicMin((int*)&d_minScale[tv.x], __float_as_int(s0));
    atomicMin((int*)&d_minScale[tv.y], __float_as_int(s1));
    atomicMin((int*)&d_minScale[tv.z], __float_as_int(s2));
}

__global__ void kAdaptiveZeroGradAndHess(float* d_grad, float* d_hess, int numVerts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numVerts * 3) d_grad[i] = 0.0f;
    if (i < numVerts) d_hess[i] = 0.0f;
}

__global__ void kAdaptiveAccumGaussNewton(
    const AdaptiveMeshGPU mesh, SDFSceneGPU scene, int numTris, float* d_grad, float* d_hess)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numTris || !mesh.d_tAlive[t]) return;
    int3 tv = mesh.d_tVerts[t];
    float3 p0 = mesh.d_vPos[tv.x], p1 = mesh.d_vPos[tv.y], p2 = mesh.d_vPos[tv.z];
    float triScale = fmaxf(len3(p1 - p0), fmaxf(len3(p2 - p1), len3(p0 - p2)));
    if (triScale < 1e-7f) return;

    const float w0[7] = {0.5f, 0.0f, 0.5f, 0.333333f, 0.6f, 0.2f, 0.2f};
    const float w1[7] = {0.5f, 0.5f, 0.0f, 0.333333f, 0.2f, 0.6f, 0.2f};
    const float w2[7] = {0.0f, 0.5f, 0.5f, 0.333333f, 0.2f, 0.2f, 0.6f};

    float3 g0 = make_float3(0,0,0), g1 = make_float3(0,0,0), g2 = make_float3(0,0,0);
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f;
    float eps = fmaxf(triScale * 0.002f, 1e-4f);

    #pragma unroll
    for (int s = 0; s < 7; ++s) {
        float3 pq = p0 * w0[s] + p1 * w1[s] + p2 * w2[s];
        float d = evalSDFDist(pq, scene);
        float gMag = 1.0f;
        float3 n = evalSDFRawGrad(pq, scene, eps, gMag);
        gMag = fmaxf(gMag, 0.25f);
        float sw = 2.0f / 7.0f;
        float3 df = n * (sw * d * gMag);
        float hScale = sw * gMag * gMag;
        g0 = g0 + df * w0[s]; h0 += hScale * w0[s] * w0[s];
        g1 = g1 + df * w1[s]; h1 += hScale * w1[s] * w1[s];
        g2 = g2 + df * w2[s]; h2 += hScale * w2[s] * w2[s];
    }

    atomicAdd(&d_grad[tv.x * 3 + 0], g0.x); atomicAdd(&d_grad[tv.x * 3 + 1], g0.y); atomicAdd(&d_grad[tv.x * 3 + 2], g0.z);
    atomicAdd(&d_grad[tv.y * 3 + 0], g1.x); atomicAdd(&d_grad[tv.y * 3 + 1], g1.y); atomicAdd(&d_grad[tv.y * 3 + 2], g1.z);
    atomicAdd(&d_grad[tv.z * 3 + 0], g2.x); atomicAdd(&d_grad[tv.z * 3 + 1], g2.y); atomicAdd(&d_grad[tv.z * 3 + 2], g2.z);
    atomicAdd(&d_hess[tv.x], h0);
    atomicAdd(&d_hess[tv.y], h1);
    atomicAdd(&d_hess[tv.z], h2);
}

__global__ void kAdaptiveGaussNewtonStep(
    float3* d_vPos, const float3* d_anchor, const float* d_minScale,
    const float* d_grad, const float* d_hess,
    int numVerts, float lambdaDev)
{
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= numVerts) return;

    float scale = d_minScale[v];
    float H = d_hess[v];
    if (scale > 1e5f || scale < 1e-6f || H < 1e-8f) return;

    float3 pos = d_vPos[v];
    float3 anc = d_anchor[v];
    float3 g = make_float3(d_grad[v * 3 + 0], d_grad[v * 3 + 1], d_grad[v * 3 + 2]);
    float reg = lambdaDev * H;
    g = g + (pos - anc) * reg;
    float3 step = g * (0.65f / (H + reg + 1e-6f));

    float sLen = len3(step);
    float maxStep = 0.15f * scale;
    if (sLen > maxStep && sLen > 1e-7f) {
        step = step * (maxStep / sLen);
    }
    pos = pos - step;

    float3 delta = pos - anc;
    float dLen = len3(delta);
    float maxMove = 0.35f * scale;
    if (dLen > maxMove && dLen > 1e-7f) {
        pos = anc + delta * (maxMove / dLen);
    }

    if (isFinite3(pos)) {
        d_vPos[v] = pos;
    }
}

__global__ void kAdaptiveRefreshVerts(AdaptiveMeshGPU mesh, SDFSceneGPU scene, const float* d_minScale, int numVerts) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= numVerts) return;
    float s = d_minScale[v];
    if (s > 1e5f) return;
    float3 p = mesh.d_vPos[v];
    float d; float3 col, lp; int pid;
    evalSDF(p, scene, d, col, pid, lp);
    mesh.d_vNormal[v] = evalSDFGradient(p, scene, fmaxf(s * 0.002f, 1e-4f));
    mesh.d_vPrimID[v] = pid;
}

extern "C" void launchAdaptiveFlexiPolish(
    AdaptiveMeshGPU& mesh, const SDFSceneGPU& scene, const RefinementParams& params, float& outPolishMs)
{
    if (mesh.numVerts <= 0 || mesh.numTris <= 0 || params.polishSteps <= 0) {
        outPolishMs = 0.0f;
        return;
    }

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    g_polishScratch.ensure(mesh.numVerts);
    float* d_minScale = mesh.d_vMaxEdgeLen;
    float* d_hess     = mesh.d_vWeightSum;

    kInitAdaptivePolish<<<(mesh.numVerts + 255) / 256, 256>>>(mesh, g_polishScratch.d_vAnc, d_minScale, mesh.numVerts);
    kAccumMinEdgeScale<<<(mesh.numTris + 255) / 256, 256>>>(mesh, d_minScale, mesh.numTris);

    for (int step = 1; step <= params.polishSteps; ++step) {
        kAdaptiveZeroGradAndHess<<<(mesh.numVerts * 3 + 255) / 256, 256>>>(g_polishScratch.d_grad, d_hess, mesh.numVerts);
        kAdaptiveAccumGaussNewton<<<(mesh.numTris + 255) / 256, 256>>>(mesh, scene, mesh.numTris, g_polishScratch.d_grad, d_hess);
        kAdaptiveGaussNewtonStep<<<(mesh.numVerts + 255) / 256, 256>>>(
            mesh.d_vPos, g_polishScratch.d_vAnc, d_minScale,
            g_polishScratch.d_grad, d_hess, mesh.numVerts, params.flexiLambdaDev);
    }

    kAdaptiveRefreshVerts<<<(mesh.numVerts + 255) / 256, 256>>>(mesh, scene, d_minScale, mesh.numVerts);

    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    cudaEventElapsedTime(&outPolishMs, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
}
