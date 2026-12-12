// Tree texture layers shared by the meshers, the texture loaders and
// shaders/terrain.frag (keep the numbering in step with treeSurface there).
//
// Tree vertices mark themselves with finish ID FINISH_TREE (layers[1]); then
//   layers[0] = TreeTexLayer
//   layers[3] = leaf-card variant (0-3, card layers only)
//   uv        = bark / end-grain / card coordinates (canopy uses world projection)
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
    // Leaf-card sheets: alpha-cutout sprites, each a 2x2 grid of variants.
    TREE_TEX_CARDS_BROADLEAF,
    TREE_TEX_CARDS_BIRCH,
    TREE_TEX_CARDS_MAPLE,
    TREE_TEX_CARDS_NEEDLE,
    TREE_TEX_COUNT
};
static_assert(BARK_COUNT == 4 && ENDGRAIN_COUNT == 2 && CANOPY_TEX_COUNT == 2 && CARDS_COUNT == 4,
              "tree texture layout");
constexpr int TREE_CARD_VARIANTS = 4;

// The 512px tree array (binding 3): baked TREE_TEX_COUNT layers, generated
// TREE_TEX_COUNT layers, then the procedural pack's CARDS_COUNT card sheets.
constexpr int TREE_PROCEDURAL_CARDS_BASE = 2 * TREE_TEX_COUNT;
constexpr int TREE_OAK_SPRAY_LAYER = TREE_PROCEDURAL_CARDS_BASE + CARDS_COUNT;
constexpr int TREE_TEXTURE_ARRAY_LAYERS = TREE_OAK_SPRAY_LAYER + 1;

// Classic (16px) tree layers: the 8 surface layers, then one layer per card
// sheet and variant.
constexpr int CLASSIC_TREE_LAYER_COUNT = TREE_TEX_CARDS_BROADLEAF + CARDS_COUNT * TREE_CARD_VARIANTS;

inline uint8_t treeBarkLayer(TreeBarkId id) { return (uint8_t)(TREE_TEX_BARK_OAK + id); }
inline uint8_t treeEndGrainLayer(TreeEndGrainId id) { return (uint8_t)(TREE_TEX_ENDGRAIN_LIGHT + id); }
inline uint8_t treeCanopyLayer(TreeCanopyTexId id) { return (uint8_t)(TREE_TEX_CANOPY_BROADLEAF + id); }
inline uint8_t treeCardLayer(TreeLeafCardId id) { return (uint8_t)(TREE_TEX_CARDS_BROADLEAF + id); }

// Leaf cards are drawn by the cutout pipeline (Renderer::createMesh sorts them
// to the end of each mesh's index buffer).
template <class V> inline bool isTreeCardVertex(const V& v) {
    return v.layers[1] == FINISH_TREE && v.layers[0] >= TREE_TEX_CARDS_BROADLEAF;
}

// Leaf tints in the species table are roughly the colour the canopy should
// average out to; the light leaf textures average about 1 / LEAF_TINT_GAIN.
constexpr float LEAF_TINT_GAIN = 1.6f;

inline uint8_t encodeTreeTint(float multiplier) {
    return (uint8_t)std::clamp((int)(multiplier * 0.5f * 255.0f + 0.5f), 0, 255);
}
