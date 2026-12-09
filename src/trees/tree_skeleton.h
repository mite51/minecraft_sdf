// Deterministic tree skeletons: the source of truth for a tree's shape.
// The same (species, seed, root) always yields the same skeleton, so nothing
// about a tree's shape is stored in chunks. Voxelization, meshing and felling
// (later phases) all read it back through TreeCache.
#pragma once
#include <cstdint>
#include <vector>

#include "../vecmath.h"
#include "tree_species.h"

struct TreeNode {
    Vec3 p;
    float r; // radius at this node
};

enum TreeSegmentKind : uint8_t {
    SEG_TRUNK = 0, // main leader
    SEG_LIMB,      // branch thick enough to voxelize
    SEG_TWIG,      // thinner than twigCutoff: visual only, owned by the voxel it attaches to
    SEG_ROOT,      // root flare into the ground
};

struct TreeSegment {
    uint32_t firstNode = 0; // into TreeSkeleton::nodes
    uint32_t nodeCount = 0; // >= 2, a polyline
    int32_t parent = -1;    // parent segment, -1 for the trunk
    uint8_t level = 0;      // 0 = trunk/roots, 1 = primary limb, 2+ = children
    TreeSegmentKind kind = SEG_TRUNK;
    // Large trunks: a vertical axis on a block corner with radius >= 0.75, so
    // it fills exactly the 2x2 block columns around the axis. Meshed as four
    // quarter-wedges, one per column, so each block can be mined on its own.
    bool square = false;
};

struct TreeClump {
    Vec3 center;
    Vec3 radii;      // axis-aligned ellipsoid
    uint32_t seed;   // per-clump noise seed
    int32_t segment; // the branch that carries it (felling removes it with that branch)
};

struct TreeSkeleton {
    uint8_t species = 0;
    uint32_t seed = 0;
    uint8_t age = AGE_ADULT;
    bool giant = false; // large with a 2x2 trunk (root on the block corner)
    Vec3 root;          // trunk base centre on the ground
    float height = 0;   // chosen height (blocks)
    float baseRadius = 0;

    std::vector<TreeNode> nodes;
    std::vector<TreeSegment> segments;
    std::vector<TreeClump> clumps;

    Vec3 boundsMin, boundsMax; // wood + clumps, world space
    float leafTint[3] = {1, 1, 1};
    float barkTint[3] = {1, 1, 1};

    const TreeNode& node(const TreeSegment& s, uint32_t i) const { return nodes[s.firstNode + i]; }
};

// Whether `species` grows large (2x2-trunk) trees at all.
bool treeCanBeLarge(int species);

// `root` is the centre of the root block's bottom face:
// (x + 0.5, y, z + 0.5). A large tree moves its trunk to the block corner
// (x + 1, y, z + 1) so the 2x2 trunk covers x..x+1, z..z+1. Ages a species
// can't reach (large without largeChance) fall back to adult.
TreeSkeleton buildTreeSkeleton(int species, uint32_t seed, const Vec3& root, int age = AGE_ADULT);
