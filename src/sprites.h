// Sprite textures that the terrain shader stamps many times over a surface
// (see stampLayer in shaders/terrain.frag), loaded from the assets folder.
#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>

const std::filesystem::path& assetDirectory();

constexpr int SPRITE_SIZE = 256;

// Layer numbers are used by the shader; keep the two in step.
enum SpriteLayer : uint8_t {
    SPRITE_LEAF = 0, // assets/leaf.png:  one leaf, stem at the bottom
    SPRITE_GRASS,    // assets/grass.png: a tuft of grass seen from above
    SPRITE_NEEDLE,   // assets/needle.png (optional): a conifer sprig, stem at the bottom
    SPRITE_COUNT
};

// Returns SPRITE_COUNT RGBA8 images of SPRITE_SIZE x SPRITE_SIZE, back to
// back (straight alpha). A file that cannot be found is replaced by a plain
// green blob, with a warning, so the game still runs.
std::vector<uint8_t> loadSprites();

constexpr int MATERIAL_SIZE = 512;
// Baked TexLayer images followed by generated TexLayer images. Atlases are
// unpacked before upload so filtering never bleeds across material tiles.
std::vector<uint8_t> loadMaterialTextures();

// The 512px tree texture array (TREE_TEXTURE_ARRAY_LAYERS layers, see
// tree_textures.h): baked TREE_TEX_COUNT layers, generated TREE_TEX_COUNT
// layers, then the procedural pack's leaf-card sheets.
//   * Surface layers come from assets/baked_trees.png / generated_trees.png
//     (2048x1024, 4x2 tiles); a missing atlas is replaced by layers derived
//     from that pack's log and leaf materials in `materials`.
//   * Card sheets come from assets/baked_leafcards.png / generated_leafcards.png
//     (2048x512, 4 sheets of 2x2 variants, alpha or a flat magenta background);
//     missing ones, and the procedural pack's, are composed from `sprites`
//     (loadSprites()).
std::vector<uint8_t> loadTreeTextures(const std::vector<uint8_t>& materials, const std::vector<uint8_t>& sprites);
