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
    bool giant = false;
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

struct TreeBuildOptions {
    int forceGiant = -1; // -1 = roll from seed, 0 = never, 1 = always (debug/Tree lab)
};

// Whether buildTreeSkeleton(species, seed, ...) rolls a giant, without building it.
bool treeRollsGiant(int species, uint32_t seed);

TreeSkeleton buildTreeSkeleton(int species, uint32_t seed, const Vec3& root,
                               const TreeBuildOptions& opt = TreeBuildOptions());
