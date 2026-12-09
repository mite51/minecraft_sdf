// Bark mesher: draws generated trees' trunks, limbs, roots and twigs as smooth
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
//   * Roots are drawn while the trunk base is; the parts that dip under the
//     terrain are hidden by it.
#pragma once
#include <cstdint>
#include <functional>
#include <vector>

#include "../vertex.h"

class World;
struct Chunk;

struct TreeMeshStats {
    uint32_t spans = 0, caps = 0, twigs = 0;
};

// Appends bark for every tree in chunk.treeKeys. Positions are chunk-local.
// `skip` (optional) hides spans whose voxel centre it returns true for
// (SDF chunks: wood swallowed by an SDF primitive).
void emitTreeBark(const World& world, const Chunk& chunk, const std::function<bool(float, float, float)>* skip,
                  std::vector<Vertex>& verts, std::vector<uint32_t>& idx, TreeMeshStats* stats = nullptr);
