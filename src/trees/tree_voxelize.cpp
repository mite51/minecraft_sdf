#include "tree_voxelize.h"
#include "tree_raster.h"

#include <algorithm>
#include <cmath>

#include "../world.h"

namespace {

using namespace TreeRaster;

void woodVoxels(const TreeSkeleton& t, const Box& box, const std::function<void(int, int, int, bool)>& fn) {
    for (const TreeSegment& s : t.segments) {
        if (s.kind == SEG_TWIG) continue;
        for (uint32_t i = 1; i < s.nodeCount; ++i) {
            const TreeNode& na = t.node(s, i - 1);
            const TreeNode& nb = t.node(s, i);
            rasterBranch(na, nb, box, fn);
        }
    }
}

void leafVoxels(const TreeSkeleton& t, const Box& box, const std::function<void(int, int, int, bool)>& fn) {
    const float noise = treeSpecies(t.species).clumpNoise;
    for (const TreeClump& cl : t.clumps) {
        rasterClump(cl, noise, box, fn);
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
