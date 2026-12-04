#pragma once

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define SDF_HD __host__ __device__
#define SDF_INLINE __forceinline__
#else
#include <algorithm>
#define SDF_HD
#define SDF_INLINE inline
#if !defined(__VECTOR_TYPES_H__)
struct float2 { float x, y; };
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };
struct int3   { int x, y, z; };
struct int4   { int x, y, z, w; };
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float3 make_float3(float x, float y, float z) { return {x, y, z}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline int3   make_int3(int x, int y, int z) { return {x, y, z}; }
inline int4   make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
#endif
#endif

#include <cmath>
#include <cstdint>

// Surface toppers matching MineCraftBrush Finish enum
enum class Finish : uint8_t { Bare = 0, Grass = 1, Snow = 2, Moss = 3 };

struct FinishInfo {
    uint8_t texture;
    uint8_t fringeDepth; // depth in 1/256 block units
    float   minNormalY;
};

// Keep in sync with TexLayer in blocks.h: TEX_DIRT=2, TEX_GRASS_TOP=0, TEX_SNOW=9
SDF_HD SDF_INLINE FinishInfo sdfFinishInfo(uint8_t finish) {
    switch (finish) {
        case 1: return {0, 64, 0.58f};  // Grass
        case 2: return {9, 41, 0.48f};  // Snow
        case 3: return {0, 79, 0.25f};  // Moss
        default: return {2, 0, 0.001f}; // Bare
    }
}

// SDF Primitive Types (from SDFRefine)
enum PrimitiveType : int {
    SDF_BOX = 0,
    SDF_ROUNDED_BOX,
    SDF_SPHERE,
    SDF_CYLINDER,
    SDF_CAPSULE,
    SDF_CONE,
    SDF_TORUS,
    SDF_ELLIPSOID,
    SDF_HEX_PRISM,
    SDF_TRIANGULAR_PRISM,
    SDF_OCTAHEDRON,
    SDF_ROUNDED_CYLINDER,
    SDF_ROUNDED_CONE,
    SDF_PRIM_COUNT
};

inline constexpr const char* kPrimitiveNames[SDF_PRIM_COUNT] = {
    "Box", "Rounded Box", "Sphere", "Cylinder", "Capsule",
    "Cone", "Torus", "Ellipsoid", "Hex Prism", "Tri Prism",
    "Octahedron", "Rounded Cyl", "Rounded Cone"
};

// SDF CSG Operations
enum OperationType : int {
    SDF_UNION = 0,
    SDF_SUBTRACT,
    SDF_INTERSECT,
    SDF_UNION_BLEND,
    SDF_SUBTRACT_BLEND,
    SDF_INTERSECT_BLEND,
    SDF_OP_COUNT
};

inline constexpr const char* kOperationNames[SDF_OP_COUNT] = {
    "Union", "Subtract", "Intersect",
    "Smooth Union", "Smooth Subtract", "Smooth Intersect"
};

// SDF Displacements
enum DisplacementType : int {
    DISP_NONE = 0,
    DISP_SINE,
    DISP_TWIST,
    DISP_BEND,
    DISP_RIPPLE,
    DISP_COUNT
};

inline constexpr const char* kDisplacementNames[DISP_COUNT] = {
    "None", "Sine", "Twist", "Bend", "Ripple"
};

struct alignas(16) SDFPrimitive {
    float4 rotation;      // quaternion (x,y,z,w)
    float  dispParams[4]; // [0]=freq/rate, [1]=amp

    float3 position;
    float  blendFactor;

    float3 scale;
    float  rounding;

    float3 aabbMin;       // cached world-space padded AABB min
    float  annular;       // hollow shell half-thickness (>0 makes hollow shell)

    float3 aabbMax;       // cached world-space padded AABB max
    int    id;            // unique authored ID (>0)

    float  params[6];     // shape-specific dimensions

    int    type;          // PrimitiveType
    int    operation;     // OperationType
    int    displacement;  // DisplacementType
    int    material;      // Block enum (DIRT..AMBER_GLASS)

    int    finish;        // Finish (0=Bare, 1=Grass, 2=Snow, 3=Moss)
    int    _pad[3];
};

// Compact voxel mine/place override inside an SDF-affected chunk
struct alignas(16) VoxelOpGPU {
    float3 center;       // block center (bx + 0.5, by + 0.5, bz + 0.5)
    int    material;     // AIR (0) = subtracted mined hole, >0 = unioned placed block
    int    afterPrimId;  // chronological order: apply after all SDF primitives with id <= afterPrimId
    int    _pad[3];
};

// Local terrain heightfield grid for a single 16x16 chunk + 2-cell halo on each side.
// Corners cover local [-2 .. 18] (21 x 21 corners); columns cover local [-2 .. 17] (20 x 20 columns).
constexpr int TERRAIN_HALO = 2;
constexpr int TERRAIN_GRID_CORNERS = 16 + 2 * TERRAIN_HALO + 1; // 21
constexpr int TERRAIN_GRID_COLS    = 16 + 2 * TERRAIN_HALO;     // 20

struct TerrainFieldGPU {
    int            chunkOriginX = 0;
    int            chunkOriginZ = 0;
    int            enabled = 0;
    int            _pad = 0;
    const float*   d_cornerH = nullptr;   // 21 * 21 floats (world-space agreed corner heights)
    const uint8_t* d_colMat = nullptr;    // 20 * 20 bytes (surface sub-block material)
    const uint8_t* d_colFinish = nullptr; // 20 * 20 bytes (Finish enum 0..3)
    const int16_t* d_shapedY = nullptr;   // 20 * 20 int16 (terrain topY, <0 if mined away)
};

// Scene descriptor passed by value to CUDA kernels & CPU evaluator
struct SDFSceneGPU {
    TerrainFieldGPU      terrain{};
    const VoxelOpGPU*    d_voxelOps = nullptr;
    unsigned int         numVoxelOps = 0;

    const SDFPrimitive*  d_primitives = nullptr;
    unsigned int         numPrimitives = 0;

    float                time = 0.0f;
};

// --- Host/Device Math Helpers ---

SDF_HD SDF_INLINE float3 operator+(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
SDF_HD SDF_INLINE float3 operator-(const float3& a, const float3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
SDF_HD SDF_INLINE float3 operator-(const float3& a) {
    return make_float3(-a.x, -a.y, -a.z);
}
SDF_HD SDF_INLINE float3 operator*(float s, const float3& a) {
    return make_float3(s * a.x, s * a.y, s * a.z);
}
SDF_HD SDF_INLINE float3 operator*(const float3& a, float s) {
    return make_float3(s * a.x, s * a.y, s * a.z);
}
SDF_HD SDF_INLINE float2 operator+(const float2& a, const float2& b) {
    return make_float2(a.x + b.x, a.y + b.y);
}
SDF_HD SDF_INLINE float2 operator-(const float2& a, const float2& b) {
    return make_float2(a.x - b.x, a.y - b.y);
}
SDF_HD SDF_INLINE float2 operator*(const float2& a, float s) {
    return make_float2(a.x * s, a.y * s);
}
SDF_HD SDF_INLINE float2 operator*(float s, const float2& a) {
    return make_float2(a.x * s, a.y * s);
}

SDF_HD SDF_INLINE float sdfClampf(float v, float lo, float hi) {
    return fmaxf(lo, fminf(v, hi));
}
SDF_HD SDF_INLINE float sdfMixf(float a, float b, float t) {
    return a * (1.0f - t) + b * t;
}
SDF_HD SDF_INLINE float3 mix3(const float3& a, const float3& b, float t) {
    return make_float3(a.x * (1.0f - t) + b.x * t,
                       a.y * (1.0f - t) + b.y * t,
                       a.z * (1.0f - t) + b.z * t);
}
SDF_HD SDF_INLINE float dot3(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
SDF_HD SDF_INLINE float len2_3(const float3& a) {
    return dot3(a, a);
}
SDF_HD SDF_INLINE float len3(const float3& a) {
    return sqrtf(dot3(a, a));
}
SDF_HD SDF_INLINE float3 cross3(const float3& a, const float3& b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}
SDF_HD SDF_INLINE float3 normalize3(const float3& v) {
    float l = len3(v);
    if (l > 1e-8f) return v * (1.0f / l);
    return make_float3(0.0f, 1.0f, 0.0f);
}
SDF_HD SDF_INLINE float3 abs3(const float3& v) {
    return make_float3(fabsf(v.x), fabsf(v.y), fabsf(v.z));
}
SDF_HD SDF_INLINE float3 max3(const float3& a, float f) {
    return make_float3(fmaxf(a.x, f), fmaxf(a.y, f), fmaxf(a.z, f));
}
SDF_HD SDF_INLINE float3 max3(const float3& a, const float3& b) {
    return make_float3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z));
}
SDF_HD SDF_INLINE float3 min3(const float3& a, const float3& b) {
    return make_float3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z));
}
SDF_HD SDF_INLINE float3 clamp3(const float3& p, const float3& lo, const float3& hi) {
    return make_float3(sdfClampf(p.x, lo.x, hi.x),
                       sdfClampf(p.y, lo.y, hi.y),
                       sdfClampf(p.z, lo.z, hi.z));
}
SDF_HD SDF_INLINE bool isFinite3(const float3& v) {
#ifdef __CUDACC__
    return !(isnan(v.x) || isnan(v.y) || isnan(v.z) ||
             isinf(v.x) || isinf(v.y) || isinf(v.z));
#else
    return !(std::isnan(v.x) || std::isnan(v.y) || std::isnan(v.z) ||
             std::isinf(v.x) || std::isinf(v.y) || std::isinf(v.z));
#endif
}

// Quaternion Rotation
SDF_HD SDF_INLINE float3 rotateVector(const float3& v, const float4& q) {
    float3 u = make_float3(q.x, q.y, q.z);
    float s = q.w;
    return 2.0f * dot3(u, v) * u + (s * s - dot3(u, u)) * v + 2.0f * s * cross3(u, v);
}
SDF_HD SDF_INLINE float3 invRotateVector(const float3& v, const float4& q) {
    return rotateVector(v, make_float4(-q.x, -q.y, -q.z, q.w));
}

// Quaternion helpers (host)
inline float4 quatIdentity() { return make_float4(0.0f, 0.0f, 0.0f, 1.0f); }

inline float4 quatFromAxisAngle(float ax, float ay, float az, float angleRad) {
    float l = sqrtf(ax * ax + ay * ay + az * az);
    if (l < 1e-6f) return make_float4(0.0f, 0.0f, 0.0f, 1.0f);
    float s = sinf(angleRad * 0.5f) / l;
    return make_float4(ax * s, ay * s, az * s, cosf(angleRad * 0.5f));
}

inline float4 quatMul(const float4& a, const float4& b) {
    return make_float4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

inline float4 quatNormalize(const float4& q) {
    float l = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (l < 1e-7f) return quatIdentity();
    return make_float4(q.x / l, q.y / l, q.z / l, q.w / l);
}

inline float4 quatFromEulerDeg(float pitchDeg, float yawDeg, float rollDeg) {
    const float kDeg = 0.0174532925f;
    float4 qy = quatFromAxisAngle(0, 1, 0, yawDeg * kDeg);
    float4 qp = quatFromAxisAngle(1, 0, 0, pitchDeg * kDeg);
    float4 qr = quatFromAxisAngle(0, 0, 1, rollDeg * kDeg);
    return quatNormalize(quatMul(qy, quatMul(qp, qr)));
}

// Compute conservative world-space AABB for an SDFPrimitive
inline void computePrimitiveAABB(SDFPrimitive& prim) {
    float padding = 0.2f + prim.rounding + prim.annular + prim.blendFactor * 1.15f;
    if (prim.displacement != DISP_NONE) padding += 0.75f + fabsf(prim.dispParams[1]);

    float3 dims = make_float3(1.0f, 1.0f, 1.0f);
    switch (prim.type) {
        case SDF_SPHERE:
            dims = make_float3(prim.params[0], prim.params[0], prim.params[0]);
            break;
        case SDF_BOX:
        case SDF_ROUNDED_BOX:
            dims = make_float3(prim.params[0] + prim.params[3],
                               prim.params[1] + prim.params[3],
                               prim.params[2] + prim.params[3]);
            break;
        case SDF_TORUS:
            dims = make_float3(prim.params[0] + prim.params[1],
                               prim.params[1],
                               prim.params[0] + prim.params[1]);
            break;
        case SDF_CYLINDER:
            dims = make_float3(prim.params[1], prim.params[0], prim.params[1]);
            break;
        case SDF_ROUNDED_CYLINDER:
            dims = make_float3(2.0f * prim.params[1] + prim.params[2],
                               prim.params[0] + prim.params[2],
                               2.0f * prim.params[1] + prim.params[2]);
            break;
        case SDF_CAPSULE:
            dims = make_float3(prim.params[1], prim.params[0] + prim.params[1], prim.params[1]);
            break;
        case SDF_CONE: {
            float rad = sdfClampf(prim.params[1], 1.0f, 80.0f) * 0.0174532925f;
            float r = prim.params[0] * tanf(rad);
            dims = make_float3(r, prim.params[0], r);
            break;
        }
        case SDF_ROUNDED_CONE: {
            float r = fmaxf(prim.params[1], prim.params[2]);
            dims = make_float3(r, prim.params[0] + r, r);
            break;
        }
        case SDF_ELLIPSOID:
            dims = make_float3(prim.params[0], prim.params[1], prim.params[2]);
            break;
        case SDF_OCTAHEDRON:
            dims = make_float3(prim.params[0], prim.params[0], prim.params[0]);
            break;
        case SDF_HEX_PRISM:
        case SDF_TRIANGULAR_PRISM:
            dims = make_float3(prim.params[0] * 1.3f, prim.params[1] * 1.2f, prim.params[0] * 1.3f);
            break;
        default:
            dims = make_float3(1.5f, 1.5f, 1.5f);
            break;
    }

    dims = dims + make_float3(padding, padding, padding);
    float3 localMin = -dims;
    float3 localMax = dims;

    float3 corners[8] = {
        make_float3(localMin.x, localMin.y, localMin.z),
        make_float3(localMax.x, localMin.y, localMin.z),
        make_float3(localMin.x, localMax.y, localMin.z),
        make_float3(localMax.x, localMax.y, localMin.z),
        make_float3(localMin.x, localMin.y, localMax.z),
        make_float3(localMax.x, localMin.y, localMax.z),
        make_float3(localMin.x, localMax.y, localMax.z),
        make_float3(localMax.x, localMax.y, localMax.z)
    };

    float3 mn = make_float3(1e10f, 1e10f, 1e10f);
    float3 mx = make_float3(-1e10f, -1e10f, -1e10f);
    for (int i = 0; i < 8; ++i) {
        float3 p = make_float3(corners[i].x * prim.scale.x, corners[i].y * prim.scale.y, corners[i].z * prim.scale.z);
        p = rotateVector(p, prim.rotation) + prim.position;
        mn = min3(mn, p);
        mx = max3(mx, p);
    }
    prim.aabbMin = mn;
    prim.aabbMax = mx;
}
