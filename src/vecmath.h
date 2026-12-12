// Minimal vector / matrix helpers (column-major, right-handed, Vulkan clip space).
#pragma once
#include <cmath>
#include "source_math.h"

struct Vec3 {
    float x = 0, y = 0, z = 0;
    SOURCE_HD Vec3() = default;
    SOURCE_HD Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    SOURCE_HD Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    SOURCE_HD Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    SOURCE_HD Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    SOURCE_HD Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
};

SOURCE_HD inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
SOURCE_HD inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
SOURCE_HD inline float length(const Vec3& a) { return std::sqrt(dot(a, a)); }
SOURCE_HD inline Vec3 normalize(const Vec3& a) {
    float l = length(a);
    return l > 1e-12f ? a * (1.0f / l) : Vec3(0, 1, 0);
}

SOURCE_HD inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
SOURCE_HD inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
SOURCE_HD inline float smoothstepf(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
SOURCE_HD inline int floorToInt(float v) { return (int)std::floor(v); }

// Column-major 4x4: element (row r, column c) is m[c * 4 + r].
struct Mat4 {
    float m[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
};

inline Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 r;
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row) {
            float s = 0;
            for (int k = 0; k < 4; ++k) s += a.m[k * 4 + row] * b.m[c * 4 + k];
            r.m[c * 4 + row] = s;
        }
    return r;
}

// Perspective for Vulkan: depth 0..1, Y flipped so +Y in the world is up on screen.
inline Mat4 perspective(float fovyRadians, float aspect, float zNear, float zFar) {
    float f = 1.0f / std::tan(fovyRadians * 0.5f);
    Mat4 r;
    for (float& v : r.m) v = 0;
    r.m[0] = f / aspect;
    r.m[5] = -f;
    r.m[10] = zFar / (zNear - zFar);
    r.m[11] = -1.0f;
    r.m[14] = (zNear * zFar) / (zNear - zFar);
    return r;
}

inline Mat4 lookDir(const Vec3& eye, const Vec3& forward, const Vec3& worldUp) {
    Vec3 f = normalize(forward);
    Vec3 s = normalize(cross(f, worldUp));
    Vec3 u = cross(s, f);
    Mat4 r;
    r.m[0] = s.x;  r.m[1] = u.x;  r.m[2] = -f.x;  r.m[3] = 0;
    r.m[4] = s.y;  r.m[5] = u.y;  r.m[6] = -f.y;  r.m[7] = 0;
    r.m[8] = s.z;  r.m[9] = u.z;  r.m[10] = -f.z; r.m[11] = 0;
    r.m[12] = -dot(s, eye);
    r.m[13] = -dot(u, eye);
    r.m[14] = dot(f, eye);
    r.m[15] = 1;
    return r;
}
