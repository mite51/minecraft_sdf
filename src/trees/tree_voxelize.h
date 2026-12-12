// Turns a tree skeleton into TREE_WOOD / TREE_LEAF voxels.
//
//   * Wood: every voxel the segment axis passes through (a 3D DDA walk, so
//     even thin limbs stay face-connected to their parent), plus every voxel
//     whose centre lies within the segment radius. Visual-only twigs are
//     skipped. Wood may replace air and leaves, never terrain or placed blocks.
//   * Leaves: voxels whose centre lies inside a clump ellipsoid, with a little
//     per-voxel noise on the surface. Leaves only fill air.
//
// Both rules depend only on the skeleton, so overlapping trees and chunk
// borders always agree, whatever order chunks and trees are processed in.
#pragma once
#include <functional>

#include "tree_skeleton.h"

struct Chunk;

// Leaf occupancy only, with the same clump boundary noise as world generation.
void forEachTreeLeaf(const TreeSkeleton& tree, int minX, int minY, int minZ, int maxX, int maxY, int maxZ,
                     const std::function<void(int, int, int)>& visit);

// Calls fn(x, y, z, wood) for every voxel of the tree inside the inclusive
// world-space box [min, max] (wood voxels may be reported more than once).
void forEachTreeVoxel(const TreeSkeleton& t, int minX, int minY, int minZ, int maxX, int maxY, int maxZ,
                      const std::function<void(int, int, int, bool)>& fn);

// Writes the tree's voxels that fall inside chunk `c`.
void voxelizeTree(const TreeSkeleton& t, Chunk& c);
