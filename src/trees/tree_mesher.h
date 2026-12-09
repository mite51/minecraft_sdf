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

struct CanopyMeshStats {
    uint32_t vertices = 0, quads = 0, cards = 0;
};

// Canopy mesher: one merged, rounded leaf surface per chunk instead of a puff
// per leaf voxel.
//
// The surface is the zero level of a density sampled on a half-block grid:
//     D = 0.7 * (leaf occupancy - 0.5) + 0.3 * clamp(clump field, -0.5, 0.5)
// where occupancy is the trilinear blend of TREE_LEAF voxels (so mined voxels
// open holes) and the clump field is the max over nearby trees' clump
// ellipsoids (so clumps read as rounded puffs with creases between them).
// Surface nets extracts it; quads are owned by the chunk holding their grid
// edge and every chunk samples the same world data around its borders, so
// neighbouring chunks meet without cracks.
//
// Leaf cards (alpha-cutout quads, see tree_textures.h) sprout from a hashed
// subset of surface cells owned by this chunk, tilted out of the surface to
// break up the silhouette; conifer needle sprays droop outward instead.
void emitTreeCanopy(const World& world, const Chunk& chunk, const std::function<bool(float, float, float)>* skip,
                    std::vector<Vertex>& verts, std::vector<uint32_t>& idx, CanopyMeshStats* stats = nullptr);
