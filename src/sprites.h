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
