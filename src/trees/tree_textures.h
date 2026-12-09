// Tree texture layers shared by the meshers, the texture loaders and
// shaders/terrain.frag (keep the numbering in step with treeSurface there).
//
// Tree vertices mark themselves with finish ID FINISH_TREE (layers[1]); then
//   layers[0] = TreeTexLayer
//   uv        = bark / end-grain coordinates (canopy uses world projection)
//   blend.rgb = tint, encoded by encodeTreeTint (shader: rgb * 2, multiplied
//               in linear space), blend.a = wind weight (phase 8)
#pragma once
#include <algorithm>
#include <cstdint>

#include "tree_species.h"

constexpr uint8_t FINISH_TREE = 8;

enum TreeTexLayer : uint8_t {
    TREE_TEX_BARK_OAK = 0,
    TREE_TEX_BARK_BIRCH,
    TREE_TEX_BARK_CONIFER,
    TREE_TEX_BARK_SMOOTH,
    TREE_TEX_ENDGRAIN_LIGHT,
    TREE_TEX_ENDGRAIN_CONIFER,
    TREE_TEX_CANOPY_BROADLEAF,
    TREE_TEX_CANOPY_NEEDLE,
    TREE_TEX_COUNT
};
static_assert(BARK_COUNT == 4 && ENDGRAIN_COUNT == 2 && CANOPY_TEX_COUNT == 2, "tree texture layout");

inline uint8_t treeBarkLayer(TreeBarkId id) { return (uint8_t)(TREE_TEX_BARK_OAK + id); }
inline uint8_t treeEndGrainLayer(TreeEndGrainId id) { return (uint8_t)(TREE_TEX_ENDGRAIN_LIGHT + id); }
inline uint8_t treeCanopyLayer(TreeCanopyTexId id) { return (uint8_t)(TREE_TEX_CANOPY_BROADLEAF + id); }

// Leaf tints in the species table are roughly the colour the canopy should
// average out to; the light leaf textures average about 1 / LEAF_TINT_GAIN.
constexpr float LEAF_TINT_GAIN = 1.6f;

inline uint8_t encodeTreeTint(float multiplier) {
    return (uint8_t)std::clamp((int)(multiplier * 0.5f * 255.0f + 0.5f), 0, 255);
}
