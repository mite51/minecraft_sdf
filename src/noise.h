// Hash-based 2D gradient noise + fractal sum. Deterministic, no tables.
#pragma once
#include <cmath>
#include "source_math.h"
#include <cstdint>

SOURCE_HD inline uint32_t hash2i(int x, int z, uint32_t seed) {
    uint32_t h = seed * 0x9E3779B1u + 0x7F4A7C15u;
    h ^= (uint32_t)x * 0x85EBCA6Bu;
    h = (h << 13) | (h >> 19);
    h *= 0xC2B2AE35u;
    h ^= (uint32_t)z * 0x27D4EB2Fu;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    h *= 0x297A2D39u;
    h ^= h >> 15;
    return h;
}

// Uniform float in [0,1).
SOURCE_HD inline float hash01(int x, int z, uint32_t seed) {
    return (float)(hash2i(x, z, seed) >> 8) * (1.0f / 16777216.0f);
}

SOURCE_HD inline float gradDot(uint32_t h, float dx, float dz) {
    constexpr float g[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1},
                                  {0.7071f, 0.7071f}, {-0.7071f, 0.7071f},
                                  {0.7071f, -0.7071f}, {-0.7071f, -0.7071f}};
    const float* v = g[h & 7];
    return v[0] * dx + v[1] * dz;
}

// Roughly in [-1, 1].
SOURCE_HD inline float perlin2(float x, float z, uint32_t seed) {
    float fx = std::floor(x), fz = std::floor(z);
    int ix = (int)fx, iz = (int)fz;
    float dx = x - fx, dz = z - fz;
    float u = dx * dx * dx * (dx * (dx * 6 - 15) + 10);
    float v = dz * dz * dz * (dz * (dz * 6 - 15) + 10);
    float n00 = gradDot(hash2i(ix, iz, seed), dx, dz);
    float n10 = gradDot(hash2i(ix + 1, iz, seed), dx - 1, dz);
    float n01 = gradDot(hash2i(ix, iz + 1, seed), dx, dz - 1);
    float n11 = gradDot(hash2i(ix + 1, iz + 1, seed), dx - 1, dz - 1);
    float a = n00 + (n10 - n00) * u;
    float b = n01 + (n11 - n01) * u;
    return (a + (b - a) * v) * 1.5f;
}

SOURCE_HD inline float fbm2(float x, float z, int octaves, uint32_t seed) {
    float sum = 0, amp = 1, norm = 0;
    for (int i = 0; i < octaves; ++i) {
        sum += perlin2(x, z, seed + (uint32_t)i * 101u) * amp;
        norm += amp;
        amp *= 0.5f;
        x *= 2.03f;
        z *= 2.03f;
    }
    return sum / norm;
}
