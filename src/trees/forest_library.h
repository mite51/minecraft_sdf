#pragma once
#include "tree_cache.h"
#include "tree_prefab.h"
#include <algorithm>
#include <array>

namespace TreePrefabs {
// The placement seed chooses a variant and rotation independently of its planting site.
constexpr int slotCount = TREE_SPECIES_COUNT * AGE_COUNT * variations;
inline int slot(const TreeKey& k) { return (k.species * AGE_COUNT + k.age) * variations + k.seed % variations; }
inline int turns(const TreeKey& k) { return (k.seed / variations) & 3; }
inline Vec3 origin(const TreeKey& k) { return {float(k.x), float(k.y), float(k.z)}; }
inline Vec3 placedPoint(const TreeKey& k, Vec3 p) {
    for (int i = 0; i < turns(k); ++i)
        p = {1 - p.z, p.y, p.x};
    return origin(k) + p;
}
struct Bounds {
    Vec3 lo, hi;
};
struct CellPosition {
    int x, y, z;
};
SOURCE_HD inline CellPosition placedCell(int x, int y, int z, int turns, Cell c) {
    int dx = c.x, dz = c.z;
    for (int q = 0; q < turns; ++q) {
        int previous = dx;
        dx = -dz;
        dz = previous;
    }
    return {x + dx, y + c.y, z + dz};
}
inline CellPosition localCell(const TreeKey& k, int x, int y, int z) {
    CellPosition p{x - k.x, y - k.y, z - k.z};
    for (int q = 0; q < turns(k); ++q) {
        int dx = p.x;
        p.x = p.z;
        p.z = -dx;
    }
    return p;
}
inline Bounds bounds(const TreeKey& k, const TreeSkeleton& s) {
    Vec3 a = placedPoint(k, s.boundsMin), b = placedPoint(k, s.boundsMax);
    return {{std::min(a.x, b.x), a.y, std::min(a.z, b.z)}, {std::max(a.x, b.x), b.y, std::max(a.z, b.z)}};
}
struct Library : std::array<Bake, slotCount> {};
void loadLibrary(Library& library, const std::filesystem::path& directory);
} // namespace TreePrefabs
