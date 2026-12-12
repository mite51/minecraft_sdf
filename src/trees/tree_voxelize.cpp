#include "tree_voxelize.h"

#include <algorithm>
#include <cmath>

#include "../world.h"

namespace {

inline uint32_t hashVoxel(int x, int y, int z, uint32_t seed) {
    uint32_t h = seed ^ 0x9E3779B9u;
    h ^= (uint32_t)x * 0x85EBCA6Bu;
    h = (h << 13) | (h >> 19);
    h ^= (uint32_t)y * 0xC2B2AE35u;
    h = (h << 11) | (h >> 21);
    h ^= (uint32_t)z * 0x27D4EB2Fu;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    return h;
}

struct Box {
    int x0, y0, z0, x1, y1, z1; // inclusive
    bool contains(int x, int y, int z) const {
        return x >= x0 && x <= x1 && y >= y0 && y <= y1 && z >= z0 && z <= z1;
    }
};

// Voxels the segment a->b passes through (Amanatides & Woo). Consecutive
// voxels share a face, which keeps one-voxel-thin limbs connected.
template <class Fn>
void walkAxis(const Vec3& a, const Vec3& b, const Fn& visit) {
    int x = floorToInt(a.x), y = floorToInt(a.y), z = floorToInt(a.z);
    const int ex = floorToInt(b.x), ey = floorToInt(b.y), ez = floorToInt(b.z);
    Vec3 d = b - a;
    const float inf = 1e30f;
    int sx = d.x > 0 ? 1 : -1, sy = d.y > 0 ? 1 : -1, sz = d.z > 0 ? 1 : -1;
    float tdx = std::fabs(d.x) > 1e-9f ? std::fabs(1.0f / d.x) : inf;
    float tdy = std::fabs(d.y) > 1e-9f ? std::fabs(1.0f / d.y) : inf;
    float tdz = std::fabs(d.z) > 1e-9f ? std::fabs(1.0f / d.z) : inf;
    auto first = [&](float p, int cell, int s, float td) {
        if (td >= inf) return inf;
        float edge = s > 0 ? (float)(cell + 1) - p : p - (float)cell;
        return edge * td;
    };
    float tmx = first(a.x, x, sx, tdx), tmy = first(a.y, y, sy, tdy), tmz = first(a.z, z, sz, tdz);
    visit(x, y, z);
    for (int guard = 0; guard < 4096 && (x != ex || y != ey || z != ez); ++guard) {
        if (tmx <= tmy && tmx <= tmz) {
            if (tmx > 1.0f) break;
            x += sx;
            tmx += tdx;
        } else if (tmy <= tmz) {
            if (tmy > 1.0f) break;
            y += sy;
            tmy += tdy;
        } else {
            if (tmz > 1.0f) break;
            z += sz;
            tmz += tdz;
        }
        visit(x, y, z);
    }
}

void woodVoxels(const TreeSkeleton& t, const Box& box, const std::function<void(int, int, int, bool)>& fn) {
    for (const TreeSegment& s : t.segments) {
        if (s.kind == SEG_TWIG) continue;
        for (uint32_t i = 1; i < s.nodeCount; ++i) {
            const TreeNode& na = t.node(s, i - 1);
            const TreeNode& nb = t.node(s, i);
            walkAxis(na.p, nb.p, [&](int x, int y, int z) {
                if (box.contains(x, y, z)) fn(x, y, z, true);
            });
            float rMax = std::max(na.r, nb.r);
            if (rMax < 0.5f) continue; // the axis walk already covers thin pieces
            Box b{floorToInt(std::min(na.p.x, nb.p.x) - rMax), floorToInt(std::min(na.p.y, nb.p.y) - rMax),
                  floorToInt(std::min(na.p.z, nb.p.z) - rMax), floorToInt(std::max(na.p.x, nb.p.x) + rMax),
                  floorToInt(std::max(na.p.y, nb.p.y) + rMax), floorToInt(std::max(na.p.z, nb.p.z) + rMax)};
            b.x0 = std::max(b.x0, box.x0); b.y0 = std::max(b.y0, box.y0); b.z0 = std::max(b.z0, box.z0);
            b.x1 = std::min(b.x1, box.x1); b.y1 = std::min(b.y1, box.y1); b.z1 = std::min(b.z1, box.z1);
            Vec3 ab = nb.p - na.p;
            float len2 = std::max(dot(ab, ab), 1e-9f);
            for (int y = b.y0; y <= b.y1; ++y)
                for (int z = b.z0; z <= b.z1; ++z)
                    for (int x = b.x0; x <= b.x1; ++x) {
                        Vec3 c((float)x + 0.5f, (float)y + 0.5f, (float)z + 0.5f);
                        float u = clampf(dot(c - na.p, ab) / len2, 0.0f, 1.0f);
                        Vec3 q = na.p + ab * u;
                        float r = lerpf(na.r, nb.r, u);
                        Vec3 dq = c - q;
                        if (dot(dq, dq) <= r * r) fn(x, y, z, true);
                    }
        }
    }
}

void leafVoxels(const TreeSkeleton& t, const Box& box, const std::function<void(int, int, int, bool)>& fn) {
    const float noise = treeSpecies(t.species).clumpNoise;
    for (const TreeClump& cl : t.clumps) {
        Box b{floorToInt(cl.center.x - cl.radii.x), floorToInt(cl.center.y - cl.radii.y),
              floorToInt(cl.center.z - cl.radii.z), floorToInt(cl.center.x + cl.radii.x),
              floorToInt(cl.center.y + cl.radii.y), floorToInt(cl.center.z + cl.radii.z)};
        b.x0 = std::max(b.x0, box.x0); b.y0 = std::max(b.y0, box.y0); b.z0 = std::max(b.z0, box.z0);
        b.x1 = std::min(b.x1, box.x1); b.y1 = std::min(b.y1, box.y1); b.z1 = std::min(b.z1, box.z1);
        for (int y = b.y0; y <= b.y1; ++y)
            for (int z = b.z0; z <= b.z1; ++z)
                for (int x = b.x0; x <= b.x1; ++x) {
                    float dx = ((float)x + 0.5f - cl.center.x) / cl.radii.x;
                    float dy = ((float)y + 0.5f - cl.center.y) / cl.radii.y;
                    float dz = ((float)z + 0.5f - cl.center.z) / cl.radii.z;
                    float f = dx * dx + dy * dy + dz * dz;
                    if (f > 1.0f + noise) continue;
                    // Ragged surface: voxels near the boundary come and go by hash.
                    float jitter = ((float)(hashVoxel(x, y, z, cl.seed) & 0xFFFF) / 65535.0f * 2.0f - 1.0f) * noise;
                    if (f <= 1.0f + jitter) fn(x, y, z, false);
                }
    }
}

} // namespace

void forEachTreeLeaf(const TreeSkeleton& t, int minX, int minY, int minZ, int maxX, int maxY, int maxZ,
                     const std::function<void(int, int, int)>& visit) {
    leafVoxels(t, {minX, minY, minZ, maxX, maxY, maxZ}, [&](int x, int y, int z, bool) { visit(x, y, z); });
}

void forEachTreeVoxel(const TreeSkeleton& t, int minX, int minY, int minZ, int maxX, int maxY, int maxZ,
                      const std::function<void(int, int, int, bool)>& fn) {
    Box box{std::max(minX, floorToInt(t.boundsMin.x) - 1), std::max(minY, std::max(0, floorToInt(t.boundsMin.y) - 1)),
            std::max(minZ, floorToInt(t.boundsMin.z) - 1), std::min(maxX, floorToInt(t.boundsMax.x) + 1),
            std::min(maxY, std::min(CHUNK_HEIGHT - 1, floorToInt(t.boundsMax.y) + 1)),
            std::min(maxZ, floorToInt(t.boundsMax.z) + 1)};
    if (box.x0 > box.x1 || box.y0 > box.y1 || box.z0 > box.z1) return;
    woodVoxels(t, box, fn);
    leafVoxels(t, box, fn);
}

void voxelizeTree(const TreeSkeleton& t, Chunk& c) {
    const int x0 = c.cx * CHUNK_SIZE, z0 = c.cz * CHUNK_SIZE;
    forEachTreeVoxel(t, x0, 0, z0, x0 + CHUNK_SIZE - 1, CHUNK_HEIGHT - 1, z0 + CHUNK_SIZE - 1,
                     [&](int x, int y, int z, bool wood) {
                         int lx = x - x0, lz = z - z0;
                         uint8_t cur = c.get(lx, y, lz);
                         if (wood ? (cur == AIR || cur == TREE_LEAF) : cur == AIR)
                             c.set(lx, y, lz, wood ? (uint8_t)TREE_WOOD : (uint8_t)TREE_LEAF);
                     });
}
