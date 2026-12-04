#pragma once

#include "SDFTypes.cuh"

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif
#ifndef M_PI_2
#define M_PI_2 1.57079632679489661923f
#endif

// --- Shared Host/Device SDF Primitives ---

SDF_HD SDF_INLINE float len2_2(float2 v) { return v.x * v.x + v.y * v.y; }
SDF_HD SDF_INLINE float len2(float2 v) { return sqrtf(v.x * v.x + v.y * v.y); }
SDF_HD SDF_INLINE float2 abs2(float2 v) { return make_float2(fabsf(v.x), fabsf(v.y)); }
SDF_HD SDF_INLINE float2 max2(float2 v, float f) { return make_float2(fmaxf(v.x, f), fmaxf(v.y, f)); }

SDF_HD SDF_INLINE float sdSphere(float3 p, float r) {
    return len3(p) - r;
}
SDF_HD SDF_INLINE float sdBox(float3 p, float3 b) {
    float3 q = abs3(p) - b;
    return len3(max3(q, 0.0f)) + fminf(fmaxf(q.x, fmaxf(q.y, q.z)), 0.0f);
}
SDF_HD SDF_INLINE float sdRoundedBox(float3 p, float3 b, float r) {
    float3 q = abs3(p) - b;
    return len3(max3(q, 0.0f)) + fminf(fmaxf(q.x, fmaxf(q.y, q.z)), 0.0f) - r;
}
SDF_HD SDF_INLINE float sdTorus(float3 p, float r1, float r2) {
    float2 q = make_float2(len2(make_float2(p.x, p.z)) - r1, p.y);
    return len2(q) - r2;
}
SDF_HD SDF_INLINE float sdCylinder(float3 p, float h, float r) {
    float2 d = abs2(make_float2(len2(make_float2(p.x, p.z)), p.y)) - make_float2(r, h);
    return fminf(fmaxf(d.x, d.y), 0.0f) + len2(max2(d, 0.0f));
}
SDF_HD SDF_INLINE float sdCapsule(float3 p, float h, float r) {
    p.y -= sdfClampf(p.y, -h, h);
    return len3(p) - r;
}
SDF_HD SDF_INLINE float sdCone(float3 p, float h, float angleDeg) {
    // Centered vertically: apex at y = +h*0.5, base at y = -h*0.5
    p.y -= h * 0.5f;
    float rad = sdfClampf(angleDeg, 1.0f, 80.0f) * 0.0174532925f;
    float2 c = make_float2(sinf(rad), cosf(rad));
    float2 q_u = make_float2(h * (c.x / c.y), -h);
    float2 w_u = make_float2(len2(make_float2(p.x, p.z)), p.y);
    float t = sdfClampf((w_u.x * q_u.x + w_u.y * q_u.y) / (q_u.x * q_u.x + q_u.y * q_u.y), 0.0f, 1.0f);
    float2 a = w_u - make_float2(q_u.x * t, q_u.y * t);
    float tb = sdfClampf(w_u.x / fmaxf(q_u.x, 1e-5f), 0.0f, 1.0f);
    float2 b = w_u - make_float2(q_u.x * tb, q_u.y);
    float k = (q_u.y > 0.0f) ? 1.0f : -1.0f;
    float d = fminf(len2_2(a), len2_2(b));
    float s = fmaxf(k * (w_u.x * q_u.y - w_u.y * q_u.x), k * (w_u.y - q_u.y));
    return sqrtf(d) * (s > 0.0f ? 1.0f : -1.0f);
}
SDF_HD SDF_INLINE float sdEllipsoid(float3 p, float3 r) {
    float3 sr = make_float3(fmaxf(r.x, 1e-4f), fmaxf(r.y, 1e-4f), fmaxf(r.z, 1e-4f));
    float k0 = len3(make_float3(p.x / sr.x, p.y / sr.y, p.z / sr.z));
    float k1 = len3(make_float3(p.x / (sr.x * sr.x), p.y / (sr.y * sr.y), p.z / (sr.z * sr.z)));
    return (k1 > 1e-8f) ? (k0 * (k0 - 1.0f) / k1) : -fminf(sr.x, fminf(sr.y, sr.z));
}
SDF_HD SDF_INLINE float sdOctahedron(float3 p, float s) {
    p = abs3(p);
    return (p.x + p.y + p.z - s) * 0.57735027f;
}
SDF_HD SDF_INLINE float sdTriPrism(float3 p, float2 h) {
    float3 q = abs3(p);
    return fmaxf(q.z - h.y, fmaxf(q.x * 0.866025f + p.y * 0.5f, -p.y) - h.x * 0.5f);
}
SDF_HD SDF_INLINE float sdRoundedCone(float3 p, float h, float r1, float r2) {
    p.y += h * 0.5f;
    float2 q = make_float2(len2(make_float2(p.x, p.z)), p.y);
    float b = (r1 - r2) / fmaxf(h, 1e-4f);
    float a = sqrtf(fmaxf(0.0f, 1.0f - b * b));
    float k = q.x * (-b) + q.y * a;
    if (k < 0.0f) return len2(q) - r1;
    if (k > a * h) return len2(q - make_float2(0.0f, h)) - r2;
    return (q.x * a + q.y * b) - r1;
}
SDF_HD SDF_INLINE float sdRoundedCylinder(float3 p, float h, float r1, float r2) {
    float2 d = make_float2(len2(make_float2(p.x, p.z)) - 2.0f * r1 + r2, fabsf(p.y) - h);
    return fminf(fmaxf(d.x, d.y), 0.0f) + len2(max2(d, 0.0f)) - r2;
}
SDF_HD SDF_INLINE float sdHexPrism(float3 p, float2 h) {
    const float3 k = make_float3(-0.8660254f, 0.5f, 0.57735027f);
    p = abs3(p);
    float2 pxz = make_float2(p.x, p.z);
    float dotkp = k.x * pxz.x + k.y * pxz.y;
    pxz = pxz - make_float2(k.x, k.y) * (2.0f * fminf(dotkp, 0.0f));
    float2 d = make_float2(
        len2(pxz - make_float2(sdfClampf(pxz.x, -k.z * h.x, k.z * h.x), h.x)) * copysignf(1.0f, pxz.y - h.x),
        p.y - h.y
    );
    return fminf(fmaxf(d.x, d.y), 0.0f) + len2(max2(d, 0.0f));
}

SDF_HD SDF_INLINE float3 dispTwist(float3 p, float k) {
    float c = cosf(k * p.y), s = sinf(k * p.y);
    return make_float3(c * p.x - s * p.z, p.y, s * p.x + c * p.z);
}
SDF_HD SDF_INLINE float3 dispBend(float3 p, float k) {
    float c = cosf(k * p.x), s = sinf(k * p.x);
    return make_float3(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}

SDF_HD SDF_INLINE float distToAABB(float3 p, float3 minB, float3 maxB) {
    float3 d = max3(max3(minB - p, p - maxB), 0.0f);
    return len3(d);
}

#ifdef __CUDACC__
#define SDF_EVAL_QUAL static __host__ __device__ __noinline__
#else
#define SDF_EVAL_QUAL inline
#endif

SDF_EVAL_QUAL float evalSinglePrimitive(const SDFPrimitive& prim, float3 p_world, float time) {
    float3 p = p_world - prim.position;
    p = invRotateVector(p, prim.rotation);
    p = make_float3(p.x / prim.scale.x, p.y / prim.scale.y, p.z / prim.scale.z);

    float extraDisp = 0.0f;
    if (prim.displacement == DISP_TWIST) {
        p = dispTwist(p, prim.dispParams[0]);
    } else if (prim.displacement == DISP_BEND) {
        p = dispBend(p, prim.dispParams[0]);
    } else if (prim.displacement == DISP_SINE) {
        p.y += sinf(p.x * prim.dispParams[0] + time) * prim.dispParams[1];
    } else if (prim.displacement == DISP_RIPPLE) {
        float freq = prim.dispParams[0];
        float amp  = prim.dispParams[1];
        extraDisp  = sinf(p.x * freq) * sinf(p.y * freq) * sinf(p.z * freq) * amp;
    }

    float d_prim = 1e10f;
    switch (prim.type) {
        case SDF_BOX:              d_prim = sdBox(p, make_float3(prim.params[0], prim.params[1], prim.params[2])); break;
        case SDF_ROUNDED_BOX:      d_prim = sdRoundedBox(p, make_float3(prim.params[0], prim.params[1], prim.params[2]), prim.params[3]); break;
        case SDF_SPHERE:           d_prim = sdSphere(p, prim.params[0]); break;
        case SDF_CYLINDER:         d_prim = sdCylinder(p, prim.params[0], prim.params[1]); break;
        case SDF_CAPSULE:          d_prim = sdCapsule(p, prim.params[0], prim.params[1]); break;
        case SDF_CONE:             d_prim = sdCone(p, prim.params[0], prim.params[1]); break;
        case SDF_TORUS:            d_prim = sdTorus(p, prim.params[0], prim.params[1]); break;
        case SDF_ELLIPSOID:        d_prim = sdEllipsoid(p, make_float3(prim.params[0], prim.params[1], prim.params[2])); break;
        case SDF_HEX_PRISM:        d_prim = sdHexPrism(p, make_float2(prim.params[0], prim.params[1])); break;
        case SDF_TRIANGULAR_PRISM: d_prim = sdTriPrism(p, make_float2(prim.params[0], prim.params[1])); break;
        case SDF_OCTAHEDRON:       d_prim = sdOctahedron(p, prim.params[0]); break;
        case SDF_ROUNDED_CYLINDER: d_prim = sdRoundedCylinder(p, prim.params[0], prim.params[1], prim.params[2]); break;
        case SDF_ROUNDED_CONE:     d_prim = sdRoundedCone(p, prim.params[0], prim.params[1], prim.params[2]); break;
        default:                   d_prim = len3(p) - 1.0f; break;
    }

    d_prim += extraDisp;
    d_prim *= fminf(prim.scale.x, fminf(prim.scale.y, prim.scale.z));
    if (prim.annular > 0.0f) d_prim = fabsf(d_prim) - prim.annular;
    if (prim.rounding > 0.0f) d_prim -= prim.rounding;
    return d_prim;
}

// --- Exact Piecewise-Linear Terrain Heightfield SDF (matches MineCraftBrush CPU diagonal!) ---

SDF_HD SDF_INLINE float evalTerrainHeightfield(
    float3 p, const TerrainFieldGPU& tf,
    int& outMat, int& outFinish)
{
    // Convert world (x,z) to grid space where index 0 = chunkOrigin - TERRAIN_HALO
    float gx = p.x - (float)(tf.chunkOriginX - TERRAIN_HALO);
    float gz = p.z - (float)(tf.chunkOriginZ - TERRAIN_HALO);

    int ix = (int)floorf(gx);
    int iz = (int)floorf(gz);
    if (ix < 0) ix = 0;
    if (ix >= TERRAIN_GRID_COLS) ix = TERRAIN_GRID_COLS - 1;
    if (iz < 0) iz = 0;
    if (iz >= TERRAIN_GRID_COLS) iz = TERRAIN_GRID_COLS - 1;

    float u = sdfClampf(gx - (float)ix, 0.0f, 1.0f);
    float v = sdfClampf(gz - (float)iz, 0.0f, 1.0f);

    const int stride = TERRAIN_GRID_CORNERS;
    float h00 = tf.d_cornerH[iz * stride + ix];
    float h10 = tf.d_cornerH[iz * stride + (ix + 1)];
    float h01 = tf.d_cornerH[(iz + 1) * stride + ix];
    float h11 = tf.d_cornerH[(iz + 1) * stride + (ix + 1)];

    float h, dhdx, dhdz;
    // Exact same diagonal split rule as MineCraftBrush geometry.cpp:
    // if |h00 - h11| < |h10 - h01| -> diagonal (0,0)-(1,1), else diagonal (1,0)-(0,1)
    if (fabsf(h00 - h11) < fabsf(h10 - h01)) {
        if (u >= v) {
            dhdx = h10 - h00;
            dhdz = h11 - h10;
            h = h00 + dhdx * u + dhdz * v;
        } else {
            dhdx = h11 - h01;
            dhdz = h01 - h00;
            h = h00 + dhdx * u + dhdz * v;
        }
    } else {
        if (u + v <= 1.0f) {
            dhdx = h10 - h00;
            dhdz = h01 - h00;
            h = h00 + dhdx * u + dhdz * v;
        } else {
            dhdx = h11 - h01;
            dhdz = h11 - h10;
            h = h11 - dhdx * (1.0f - u) - dhdz * (1.0f - v);
        }
    }

    int colIdx = iz * TERRAIN_GRID_COLS + ix;
    int colMat = tf.d_colMat ? (int)tf.d_colMat[colIdx] : 2; // DIRT
    int colFin = tf.d_colFinish ? (int)tf.d_colFinish[colIdx] : 0;

    // Below 3 blocks under the surface transitions to STONE (3)
    float depthBelow = h - p.y;
    outMat = (depthBelow > 3.0f) ? 3 : colMat;
    outFinish = (depthBelow < 0.85f) ? colFin : 0;

    float invSlope = 1.0f / sqrtf(1.0f + dhdx * dhdx + dhdz * dhdz);
    return (p.y - h) * invSlope;
}

// --- Unified Scene Evaluation (Terrain + Voxel Edits + Ordered SDF Primitives) ---

struct SDFEvalResult {
    float dist;
    int   primID;    // 0 = terrain, >0 = SDF primitive authored ID, <0 = voxel op
    int   material;  // Block enum
    int   finish;    // Finish enum (0..3)
};

SDF_HD SDF_INLINE void combineOrderedPrimitive(
    const SDFPrimitive& prim, float d_prim,
    float& d, int& domPrimID, int& domMat, int& domFinish)
{
    if (d >= 1e9f) {
        if (prim.operation == SDF_UNION || prim.operation == SDF_UNION_BLEND) {
            d = d_prim;
            domPrimID = prim.id;
            domMat = prim.material;
            domFinish = prim.finish;
        }
        return;
    }

    switch (prim.operation) {
        case SDF_UNION:
            if (d_prim < d) {
                d = d_prim;
                domPrimID = prim.id;
                domMat = prim.material;
                domFinish = prim.finish;
            }
            break;
        case SDF_SUBTRACT: {
            float d_old = d;
            d = fmaxf(d, -d_prim);
            if (d > d_old) {
                // Keep carved interior material if cutter has a distinct material, or keep host if cutter is STONE/AIR
                // Actually: in MineCraftBrush/SDF building, cutter exposes underlying material unless user chose a material;
                // Using domPrimID = prim.id enables selecting cutters and material-seam refinement along openings!
                domPrimID = prim.id;
                if (prim.material > 0) {
                    // Only override interior wall material if we're carving into terrain (domMat == DIRT/STONE) or user explicitly gave cutter a material
                    // Actually keeping host material on hard subtracts looks super natural (e.g. brick window cutout shows brick jambs, hillside cave shows stone/dirt!)
                    // If cutter is cutting terrain and deep, show stone/host; keep domMat unchanged on pure cut!
                    // Wait: only keep domMat unchanged so brick walls stay brick inside window openings!
                }
            }
            break;
        }
        case SDF_INTERSECT:
            if (d_prim > d) {
                d = d_prim;
                domPrimID = prim.id;
                domMat = prim.material;
                domFinish = prim.finish;
            }
            break;
        case SDF_UNION_BLEND: {
            float k = fmaxf(prim.blendFactor, 1e-4f);
            float h = sdfClampf(0.5f + 0.5f * (d - d_prim) / k, 0.0f, 1.0f);
            d = sdfMixf(d, d_prim, h) - k * h * (1.0f - h);
            if (h > 0.5f) {
                domPrimID = prim.id;
                domMat = prim.material;
                domFinish = prim.finish;
            }
            break;
        }
        case SDF_SUBTRACT_BLEND: {
            float k = fmaxf(prim.blendFactor, 1e-4f);
            float h = sdfClampf(0.5f - 0.5f * (d + d_prim) / k, 0.0f, 1.0f);
            d = sdfMixf(d, -d_prim, h) + k * h * (1.0f - h);
            if (h > 0.5f) {
                domPrimID = prim.id;
            }
            break;
        }
        case SDF_INTERSECT_BLEND: {
            float k = fmaxf(prim.blendFactor, 1e-4f);
            float h = sdfClampf(0.5f - 0.5f * (d - d_prim) / k, 0.0f, 1.0f);
            d = sdfMixf(d, d_prim, h) + k * h * (1.0f - h);
            if (h > 0.5f) {
                domPrimID = prim.id;
                domMat = prim.material;
                domFinish = prim.finish;
            }
            break;
        }
    }
}

SDF_HD SDF_INLINE void applySingleVoxelOp(
    const VoxelOpGPU& vo, float3 p,
    float& d, int& domPrimID, int& domMat, int& domFinish)
{
    float3 q = p - vo.center;
    if (vo.material == 0) {
        // Fast reject outside mined hole reach
        if (fabsf(q.x) > 1.25f || fabsf(q.y) > 1.25f || fabsf(q.z) > 1.25f) return;
        // Inflate mined box slightly (0.515 vs 0.50) so adjacent mined blocks overlap cleanly
        // with zero paper-thin zero-level membranes between horizontal or vertical dug cells!
        float dv = sdBox(q, make_float3(0.515f, 0.515f, 0.515f));
        if (-dv > d) {
            d = -dv;
            domPrimID = -1;
            // Dug pits expose bare dirt/stone rather than regrown grass
            domFinish = 0;
        }
    } else {
        float boxDist = fmaxf(fabsf(q.x) - 0.5f, fmaxf(fabsf(q.y) - 0.5f, fabsf(q.z) - 0.5f));
        if (d < 1e9f && boxDist > fabsf(d) + 0.05f) return;
        float dv = sdBox(q, make_float3(0.5f, 0.5f, 0.5f));
        if (dv < d) {
            d = dv;
            domPrimID = -2;
            domMat = vo.material;
            domFinish = 0;
        }
    }
}

SDF_EVAL_QUAL SDFEvalResult evalUnifiedSDF(float3 p, const SDFSceneGPU& scene) {
    float d = 1e10f;
    int domPrimID = 0;
    int domMat = 3;    // STONE default
    int domFinish = 0; // Bare

    // 1. Base continuous terrain heightfield
    if (scene.terrain.enabled && scene.terrain.d_cornerH) {
        d = evalTerrainHeightfield(p, scene.terrain, domMat, domFinish);
        domPrimID = 0;
    }

    // 2. Interleave voxel mine/place edits and authored SDF primitives in exact chronological order!
    // VoxelOps are sorted ascending by afterPrimId:
    //   - afterPrimId == 0 runs right after base terrain
    //   - afterPrimId == P runs right after all primitives with id <= P
    // This ensures:
    //   * Mining a block out of a castle/workshop (afterPrimId >= castleMaxId) carves cleanly through it
    //   * Placing a block inside a carved courtyard/room stays 100% solid (not eaten by older cutters)
    //   * Building a newer SDF later (prim.id > afterPrimId) is not eaten by an older mined hole
    unsigned int vIdx = 0;
    while (vIdx < scene.numVoxelOps && scene.d_voxelOps[vIdx].afterPrimId <= 0) {
        applySingleVoxelOp(scene.d_voxelOps[vIdx++], p, d, domPrimID, domMat, domFinish);
    }

    for (unsigned int i = 0; i < scene.numPrimitives; ++i) {
        const SDFPrimitive& prim = scene.d_primitives[i];
        // Apply any voxel edits that belong strictly before this primitive
        while (vIdx < scene.numVoxelOps && scene.d_voxelOps[vIdx].afterPrimId < prim.id) {
            applySingleVoxelOp(scene.d_voxelOps[vIdx++], p, d, domPrimID, domMat, domFinish);
        }

        float boxD = distToAABB(p, prim.aabbMin, prim.aabbMax);
        bool skip = false;
        if (prim.operation == SDF_UNION || prim.operation == SDF_UNION_BLEND) {
            if (d < 1e9f && boxD > fabsf(d) + prim.blendFactor + 0.05f) skip = true;
        } else if (prim.operation == SDF_SUBTRACT || prim.operation == SDF_SUBTRACT_BLEND) {
            if (boxD > 0.0f && d > -boxD + prim.blendFactor + 0.05f) skip = true;
        }
        if (!skip) {
            float d_prim = evalSinglePrimitive(prim, p, scene.time);
            combineOrderedPrimitive(prim, d_prim, d, domPrimID, domMat, domFinish);
        }
    }

    // Apply all remaining voxel edits created after the last primitive in this chunk
    while (vIdx < scene.numVoxelOps) {
        applySingleVoxelOp(scene.d_voxelOps[vIdx++], p, d, domPrimID, domMat, domFinish);
    }

    return {d, domPrimID, domMat, domFinish};
}

// Compatibility adapter for SDFRefine kernels:
// Encode visual material + finish into outPrimID so Material Seam Refine & Ohtake Edge Flips
// detect and align edges along every material/finish boundary (even across mined holes & CSG cutters!).
SDF_HD SDF_INLINE void evalSDF(
    float3 p, const SDFSceneGPU& scene,
    float& outDist, float3& outColor, int& outPrimID, float3& outLocalPos)
{
    SDFEvalResult r = evalUnifiedSDF(p, scene);
    outDist = r.dist;
    outPrimID = ((r.material & 0xFF) << 8) | (r.finish & 0xFF);
    outColor = make_float3((float)r.material, (float)r.finish, 0.0f);
    outLocalPos = p;
}

SDF_HD SDF_INLINE float evalSDFDist(float3 p, const SDFSceneGPU& scene) {
    return evalUnifiedSDF(p, scene).dist;
}

// Central-difference tetrahedral gradient
SDF_HD SDF_INLINE float3 evalSDFGradient(float3 p, const SDFSceneGPU& scene, float h = 2e-4f) {
    const float3 k0 = make_float3( 1.0f, -1.0f, -1.0f);
    const float3 k1 = make_float3(-1.0f, -1.0f,  1.0f);
    const float3 k2 = make_float3(-1.0f,  1.0f, -1.0f);
    const float3 k3 = make_float3( 1.0f,  1.0f,  1.0f);
    float d0 = evalSDFDist(p + k0 * h, scene);
    float d1 = evalSDFDist(p + k1 * h, scene);
    float d2 = evalSDFDist(p + k2 * h, scene);
    float d3 = evalSDFDist(p + k3 * h, scene);
    float3 g = k0 * d0 + k1 * d1 + k2 * d2 + k3 * d3;
    return normalize3(g);
}

SDF_HD SDF_INLINE float3 evalSDFRawGrad(float3 p, const SDFSceneGPU& scene, float h, float& outMag) {
    const float3 k0 = make_float3( 1.0f, -1.0f, -1.0f);
    const float3 k1 = make_float3(-1.0f, -1.0f,  1.0f);
    const float3 k2 = make_float3(-1.0f,  1.0f, -1.0f);
    const float3 k3 = make_float3( 1.0f,  1.0f,  1.0f);
    float d0 = evalSDFDist(p + k0 * h, scene);
    float d1 = evalSDFDist(p + k1 * h, scene);
    float d2 = evalSDFDist(p + k2 * h, scene);
    float d3 = evalSDFDist(p + k3 * h, scene);
    float3 g = (k0 * d0 + k1 * d1 + k2 * d2 + k3 * d3) * (0.25f / h);
    outMag = len3(g);
    if (outMag > 1e-7f) return g * (1.0f / outMag);
    return make_float3(0.0f, 1.0f, 0.0f);
}

SDF_HD SDF_INLINE bool solve3x3(const float A[9], const float b[3], float x[3]) {
    const float a00 = A[0], a01 = A[1], a02 = A[2];
    const float a10 = A[3], a11 = A[4], a12 = A[5];
    const float a20 = A[6], a21 = A[7], a22 = A[8];

    const float det =
        a00 * (a11 * a22 - a12 * a21) -
        a01 * (a10 * a22 - a12 * a20) +
        a02 * (a10 * a21 - a11 * a20);
    if (fabsf(det) < 1e-12f) return false;
    const float invDet = 1.0f / det;

    const float bx = b[0], by = b[1], bz = b[2];
    x[0] = (bx * (a11 * a22 - a12 * a21) - a01 * (by * a22 - a12 * bz) + a02 * (by * a21 - a11 * bz)) * invDet;
    x[1] = (a00 * (by * a22 - a12 * bz) - bx * (a10 * a22 - a12 * a20) + a02 * (a10 * bz - by * a20)) * invDet;
    x[2] = (a00 * (a11 * bz - by * a21) - a01 * (a10 * bz - by * a20) + bx * (a10 * a21 - a11 * a20)) * invDet;
    return isFinite3(make_float3(x[0], x[1], x[2]));
}

// Crease-aware surface projection: damped Newton-Raphson with 2-plane crease intersection fallback
SDF_HD SDF_INLINE float3 projectPointToSurface(
    float3 pStart, const SDFSceneGPU& scene,
    float maxStepRadius, int maxIters = 5, float gradEps = 4e-4f,
    bool* outHitCrease = nullptr)
{
    float3 p = pStart;
    float3 prevN = make_float3(0.0f, 0.0f, 0.0f);
    float3 prevP = pStart;
    bool hitCrease = false;

    for (int it = 0; it < maxIters; ++it) {
        float d = evalSDFDist(p, scene);
        if (fabsf(d) < 1e-4f) break;

        float gMag = 1.0f;
        float3 n = evalSDFRawGrad(p, scene, gradEps, gMag);
        float denom = fmaxf(gMag, 0.25f);

        float nDot = dot3(n, prevN);
        if (it > 0 && nDot < 0.72f && nDot > -0.35f) {
            hitCrease = true;
            float3 pSurf1 = prevP - prevN * (evalSDFDist(prevP, scene) / denom);
            float3 pSurf2 = p - n * (d / denom);
            float3 dir = cross3(prevN, n);
            float dl = len3(dir);
            if (dl > 1e-5f) {
                dir = dir * (1.0f / dl);
                float3 anchor = (pSurf1 + pSurf2) * 0.5f;
                float A[9] = {
                    prevN.x, prevN.y, prevN.z,
                    n.x,     n.y,     n.z,
                    dir.x,   dir.y,   dir.z
                };
                float b[3] = { dot3(prevN, pSurf1), dot3(n, pSurf2), dot3(dir, anchor) };
                float sol[3];
                if (solve3x3(A, b, sol)) {
                    float3 cand = make_float3(sol[0], sol[1], sol[2]);
                    float3 delta = cand - pStart;
                    if (len3(delta) <= maxStepRadius && fabsf(evalSDFDist(cand, scene)) < fabsf(d)) {
                        p = cand;
                        break;
                    }
                }
            }
        }

        prevN = n;
        prevP = p;

        float step = sdfClampf(d / denom, -maxStepRadius * 0.6f, maxStepRadius * 0.6f);
        p = p - n * (0.85f * step);

        float3 totalDelta = p - pStart;
        float tdLen = len3(totalDelta);
        if (tdLen > maxStepRadius && tdLen > 1e-7f) {
            p = pStart + totalDelta * (maxStepRadius / tdLen);
            break;
        }
    }

    if (outHitCrease) *outHitCrease = hitCrease;
    return p;
}
