// Bark mesher: draws generated trees' trunks, limbs and twigs as smooth
// tubes that follow the skeleton, instead of one vertical cylinder per voxel.
//
// Each limb polyline is cut wherever its axis crosses a voxel boundary. A
// piece ("span") is drawn only while the voxel holding its midpoint is still
// TREE_WOOD, so mining a voxel leaves a matching gap; the exposed ends get an
// end-grain cap. Each span belongs to the chunk holding that voxel, so a tree
// spanning several chunks is drawn exactly once.
//
//   * Giant trunks (radius >= 0.75) stay drawn while any voxel of their
//     cross-section remains.
//   * Twigs are visual-only: drawn while the voxel they grow from is wood
//     (or, for bush stems, while their tip is still inside leaves).
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "../vertex.h"

class World;
struct Chunk;
struct TreeSkeleton;

struct TreeMeshStats {
    uint32_t spans = 0, caps = 0, twigs = 0;
};

// Unified trunk and woody primary limbs of a large tree.
void emitLargeTreeWood(const World& world, const Chunk& chunk, const TreeSkeleton& tree, float groundMin,
                      const std::function<bool(float, float, float)>* skip, std::vector<Vertex>& verts,
                      std::vector<uint32_t>& indices, TreeMeshStats* stats);

// Appends bark for every tree in chunk.treeKeys. Positions are chunk-local.
// `skip` (optional) hides spans whose voxel centre it returns true for
// (SDF chunks: wood swallowed by an SDF primitive).
void emitTreeBark(const World& world, const Chunk& chunk, const std::function<bool(float, float, float)>* skip,
                  std::vector<Vertex>& verts, std::vector<uint32_t>& idx, TreeMeshStats* stats = nullptr);

struct CanopyMeshStats {
    uint32_t vertices = 0, quads = 0, cards = 0, oakCards = 0;
};

// Generated foliage uses cutout sprays distributed along terminal branches. Each
// spray belongs to its live anchor voxel. Unowned leaf blocks use a surface-net mesh.
void emitTreeCanopy(const World& world, const Chunk& chunk, const std::function<bool(float, float, float)>* skip,
                    std::vector<Vertex>& verts, std::vector<uint32_t>& idx, CanopyMeshStats* stats = nullptr);

// First third of the indices covers the complete clump for the sparse LOD.
void buildLeafClumpMesh(bool spruce, unsigned variant, std::vector<Vertex>& verts, std::vector<uint32_t>& idx);
