// Block ids and which texture-array layer each face uses.
#pragma once
#include <cstdint>

enum Block : uint8_t {
    AIR = 0,
    GRASS,
    DIRT,
    STONE,
    SAND,
    LOG,
    LEAVES,
    PLANKS,
    SNOW,
    BRICK,
    ASHLAR,
    CRIMSON_CLOTH,
    GILT,
    AMBER_GLASS,
    // Generated-tree voxels: drawn from the tree skeleton, never placeable.
    TREE_WOOD,
    TREE_LEAF,
    BLOCK_COUNT
};

// Blocks DIRT..PLACEABLE_END-1 are offered by the build palette.
constexpr uint8_t PLACEABLE_END = AMBER_GLASS + 1;

inline bool isWoodBlock(uint8_t b) { return b == LOG || b == TREE_WOOD; }
inline bool isLeafBlock(uint8_t b) { return b == LEAVES || b == TREE_LEAF; }
inline bool isTreeBlock(uint8_t b) { return b == TREE_WOOD || b == TREE_LEAF; }
// What the player gets when sampling a block (tree voxels map to the generic ones).
inline uint8_t placeableBlock(uint8_t b) { return b == TREE_WOOD ? (uint8_t)LOG : (b == TREE_LEAF ? (uint8_t)LEAVES : b); }

enum TexLayer : uint8_t {
    TEX_GRASS_TOP = 0,
    TEX_GRASS_SIDE,
    TEX_DIRT,
    TEX_STONE,
    TEX_SAND,
    TEX_LOG_SIDE,
    TEX_LOG_TOP,
    TEX_LEAVES,
    TEX_PLANKS,
    TEX_SNOW,
    TEX_BRICK,
    TEX_COUNT
};

// Low nibble selects an existing atlas layer. The high nibble selects a
// surface treatment in terrain.frag, shared by all four material packs.
constexpr uint8_t ASHLAR_FACE = 0x10 | TEX_STONE, CLOTH_FACE = 0x20 | TEX_PLANKS,
                  GILT_FACE = 0x30 | TEX_SAND, LAMP_FACE = 0x40 | TEX_SAND;
static_assert(TEX_COUNT <= 16);

struct BlockInfo {
    const char* name;
    uint8_t top, side, bottom;
    // Texture used on a side face once V runs past 1.0, i.e. more than one
    // block below the face's top edge (tall heightmapped blocks, and blocks
    // whose sides are extended down onto lowered terrain).
    uint8_t under;
};

inline const BlockInfo& blockInfo(uint8_t b) {
    static const BlockInfo table[BLOCK_COUNT] = {
        {"Air", 0, 0, 0, 0},
        {"Grass", TEX_GRASS_TOP, TEX_GRASS_SIDE, TEX_DIRT, TEX_DIRT},
        {"Dirt", TEX_DIRT, TEX_DIRT, TEX_DIRT, TEX_DIRT},
        {"Stone", TEX_STONE, TEX_STONE, TEX_STONE, TEX_STONE},
        {"Sand", TEX_SAND, TEX_SAND, TEX_SAND, TEX_SAND},
        {"Log", TEX_LOG_TOP, TEX_LOG_SIDE, TEX_LOG_TOP, TEX_LOG_SIDE},
        {"Leaves", TEX_LEAVES, TEX_LEAVES, TEX_LEAVES, TEX_LEAVES},
        {"Planks", TEX_PLANKS, TEX_PLANKS, TEX_PLANKS, TEX_PLANKS},
        {"Snow", TEX_SNOW, TEX_SNOW, TEX_SNOW, TEX_SNOW},
        {"Brick", TEX_BRICK, TEX_BRICK, TEX_BRICK, TEX_BRICK},
        {"Cut stone", ASHLAR_FACE, ASHLAR_FACE, ASHLAR_FACE, ASHLAR_FACE},
        {"Crimson cloth", CLOTH_FACE, CLOTH_FACE, CLOTH_FACE, CLOTH_FACE},
        {"Gilt", GILT_FACE, GILT_FACE, GILT_FACE, GILT_FACE},
        {"Amber lantern glass", LAMP_FACE, LAMP_FACE, LAMP_FACE, LAMP_FACE},
        {"Tree wood", TEX_LOG_TOP, TEX_LOG_SIDE, TEX_LOG_TOP, TEX_LOG_SIDE},
        {"Tree leaves", TEX_LEAVES, TEX_LEAVES, TEX_LEAVES, TEX_LEAVES},
    };
    return table[b < BLOCK_COUNT ? b : 0];
}
