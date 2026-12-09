// Tree species table: pure data that drives the skeleton generators
// (tree_skeleton.cpp), placement, materials and tinting. See docs/tree_system_plan.md.
#pragma once
#include <cstdint>

enum TreeSpeciesId : uint8_t {
    TREE_OAK = 0,
    TREE_BIRCH,
    TREE_ASH,     // branchy: forks into a few limbs that end in separate clumps
    TREE_MAPLE,
    TREE_SPRUCE,
    TREE_PINE,
    TREE_BUSH,
    TREE_SPECIES_COUNT
};

// Which generator builds the skeleton.
enum class TreeForm : uint8_t {
    Branching, // recursive limbs with clumps at the tips (oak, birch, ash, maple, pine)
    Whorled,   // straight leader with tiers of short drooping branches (spruce)
    Bush,      // no real trunk, a few ball clumps on visual-only stems
};

// Growth stage. Placement picks it; it scales height, trunk and crown.
// Large trees (species with largeChance > 0) stand on a 2x2-block trunk.
enum TreeAge : uint8_t { AGE_SAPLING = 0, AGE_YOUNG, AGE_ADULT, AGE_LARGE, AGE_COUNT };
inline const char* treeAgeName(int age) {
    static const char* names[] = {"Sapling", "Young", "Adult", "Large"};
    return names[(age >= 0 && age < AGE_COUNT) ? age : AGE_ADULT];
}

// Envelope the canopy is shaped into (scales limb length by height on the tree).
enum class CanopyShape : uint8_t { Dome, Oval, Clumps, ConeTiers, FlatTop, Ball };

enum TreeBarkId : uint8_t { BARK_OAK = 0, BARK_BIRCH, BARK_CONIFER, BARK_SMOOTH, BARK_COUNT };
enum TreeEndGrainId : uint8_t { ENDGRAIN_LIGHT = 0, ENDGRAIN_CONIFER, ENDGRAIN_COUNT };
enum TreeCanopyTexId : uint8_t { CANOPY_BROADLEAF = 0, CANOPY_NEEDLE, CANOPY_TEX_COUNT };
enum TreeLeafCardId : uint8_t { CARDS_BROADLEAF = 0, CARDS_BIRCH, CARDS_MAPLE, CARDS_NEEDLE, CARDS_COUNT };

struct TreeRange {
    float lo, hi;
};

struct TreeTint {
    float r, g, b;
    float weight; // relative pick weight; 0 ends the list
};

constexpr int TREE_MAX_TINTS = 4;

struct TreeSpecies {
    const char* name;
    TreeForm form;
    CanopyShape canopy;

    // ---- size -------------------------------------------------------------
    TreeRange height;          // blocks, root to top of the canopy envelope (adult)
    float largeChance;         // 0..1, chance a main-layer tree is large (2x2 trunk); 0 = never
    TreeRange largeHeight;
    TreeRange trunkRadius;     // base radius (blocks) for an adult
    TreeRange largeTrunkRadius;
    float taper;               // radius at the top of the leader, as a fraction of base
    float lean;                // max lean of the trunk axis (radians)
    float curve;               // lateral S-curve amplitude, fraction of height
    int rootFlares;            // short roots splaying into the ground

    // ---- branching --------------------------------------------------------
    TreeRange forkHeight;      // fraction of height where limbs start
    float leaderTop;           // fraction of height the trunk leader reaches (<= forkHeight.hi: trunk splits)
    int branchMin, branchMax;  // primary limbs (per whorl for Whorled)
    TreeRange branchPitch;     // radians above horizontal (negative = drooping)
    TreeRange branchLength;    // fraction of height
    int depth;                 // child branch levels below the primaries (0..2)
    float childLength;         // child length as a fraction of its parent
    float droop;               // downward bend per unit length
    float twigCutoff;          // radius below which a segment is visual-only

    // ---- canopy -----------------------------------------------------------
    TreeRange clumpRadius;     // blocks
    float clumpSquash;         // Y radius / XZ radius
    int clumpsPerTip;
    float clumpNoise;          // surface wobble amount for the canopy density
    bool fillCanopy;           // add filler clumps around the leader so the dome reads solid

    // ---- materials --------------------------------------------------------
    TreeBarkId bark;
    TreeEndGrainId endGrain;
    TreeCanopyTexId canopyTex;
    TreeLeafCardId leafCards;
    TreeTint leafTints[TREE_MAX_TINTS];
    float barkTint[3];
    float barkTintVariation;   // +- multiplier range

    // ---- biome preference (used by placement, phase 2) ---------------------
    float temperature, temperatureWidth; // 0 = cold, 1 = warm
    float moisture, moistureWidth;       // 0 = dry, 1 = wet
    TreeRange altitude;                  // world Y band
    float minSpacing;                    // blocks between trunks
    float weight;
};

const TreeSpecies& treeSpecies(int id);
