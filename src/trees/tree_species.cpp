#include "tree_species.h"

// Tuning notes
//   * Heights are in blocks. Grass (where trees can grow) sits between Y ~38
//     (sand below) and ~82 (stone/snow above), which bounds `altitude`.
//   * Radii below ~0.5 still voxelize as a 1-block trunk; >= ~0.9 becomes 2x2.
//   * Leaf tints multiply the (light, desaturated) leaf textures.
namespace {

const TreeSpecies kSpecies[TREE_SPECIES_COUNT] = {
    // ------------------------------------------------------------------ Oak --
    {
        "Oak", TreeForm::Branching, CanopyShape::Dome,
        /*height*/ {7.0f, 13.0f}, /*giantChance*/ 0.04f, /*giantHeight*/ {16.0f, 20.0f},
        /*trunkRadius*/ {0.38f, 0.55f}, /*giantTrunkRadius*/ {0.95f, 1.15f},
        /*taper*/ 0.55f, /*lean*/ 0.06f, /*curve*/ 0.02f, /*rootFlares*/ 4,
        /*forkHeight*/ {0.35f, 0.50f}, /*leaderTop*/ 0.70f, /*branches*/ 3, 5,
        /*branchPitch*/ {0.45f, 0.90f}, /*branchLength*/ {0.35f, 0.50f}, /*depth*/ 2,
        /*childLength*/ 0.55f, /*droop*/ 0.08f, /*twigCutoff*/ 0.12f,
        /*clumpRadius*/ {1.6f, 2.3f}, /*clumpSquash*/ 0.80f, /*clumpsPerTip*/ 1, /*clumpNoise*/ 0.25f, /*fill*/ true,
        BARK_OAK, ENDGRAIN_LIGHT, CANOPY_BROADLEAF, CARDS_BROADLEAF,
        {{0.30f, 0.48f, 0.22f, 5.0f}, {0.48f, 0.60f, 0.25f, 3.0f}, {0.62f, 0.48f, 0.24f, 0.6f}, {0, 0, 0, 0}},
        /*barkTint*/ {1.0f, 1.0f, 1.0f}, 0.08f,
        /*temperature*/ 0.60f, 0.25f, /*moisture*/ 0.50f, 0.30f, /*altitude*/ {38.0f, 78.0f},
        /*minSpacing*/ 6.0f, /*weight*/ 1.0f,
    },
    // ---------------------------------------------------------------- Birch --
    {
        "Birch", TreeForm::Branching, CanopyShape::Oval,
        {8.0f, 15.0f}, 0.0f, {0.0f, 0.0f},
        {0.20f, 0.30f}, {0.0f, 0.0f},
        0.50f, 0.12f, 0.03f, 2,
        {0.40f, 0.55f}, 0.95f, 4, 7,
        {0.70f, 1.10f}, {0.18f, 0.28f}, 1,
        0.60f, 0.15f, 0.10f,
        {0.9f, 1.3f}, 0.90f, 1, 0.30f, true,
        BARK_BIRCH, ENDGRAIN_LIGHT, CANOPY_BROADLEAF, CARDS_BIRCH,
        {{0.45f, 0.62f, 0.28f, 5.0f}, {0.78f, 0.66f, 0.25f, 1.2f}, {0, 0, 0, 0}, {0, 0, 0, 0}},
        {1.0f, 1.0f, 1.0f}, 0.05f,
        0.35f, 0.20f, 0.65f, 0.25f, {45.0f, 82.0f},
        4.0f, 0.8f,
    },
    // ------------------------------------------------------------------ Ash --
    {
        "Ash", TreeForm::Branching, CanopyShape::Clumps,
        {7.0f, 12.0f}, 0.0f, {0.0f, 0.0f},
        {0.30f, 0.42f}, {0.0f, 0.0f},
        0.60f, 0.10f, 0.04f, 3,
        {0.50f, 0.65f}, 0.50f, 2, 4,
        {0.70f, 1.10f}, {0.35f, 0.45f}, 1,
        0.50f, 0.05f, 0.11f,
        {1.2f, 1.7f}, 0.75f, 2, 0.30f, false,
        BARK_SMOOTH, ENDGRAIN_LIGHT, CANOPY_BROADLEAF, CARDS_BROADLEAF,
        {{0.36f, 0.52f, 0.24f, 4.0f}, {0.45f, 0.50f, 0.22f, 2.0f}, {0, 0, 0, 0}, {0, 0, 0, 0}},
        {1.0f, 1.0f, 1.0f}, 0.08f,
        0.55f, 0.25f, 0.35f, 0.25f, {40.0f, 75.0f},
        6.0f, 0.7f,
    },
    // ---------------------------------------------------------------- Maple --
    {
        "Maple", TreeForm::Branching, CanopyShape::Oval,
        {7.0f, 12.0f}, 0.0f, {0.0f, 0.0f},
        {0.32f, 0.45f}, {0.0f, 0.0f},
        0.55f, 0.07f, 0.03f, 3,
        {0.35f, 0.50f}, 0.80f, 4, 6,
        {0.55f, 0.95f}, {0.28f, 0.38f}, 2,
        0.55f, 0.06f, 0.11f,
        {1.3f, 1.8f}, 0.85f, 1, 0.25f, true,
        BARK_SMOOTH, ENDGRAIN_LIGHT, CANOPY_BROADLEAF, CARDS_MAPLE,
        {{0.85f, 0.42f, 0.12f, 3.0f}, {0.72f, 0.18f, 0.10f, 2.0f}, {0.85f, 0.62f, 0.18f, 2.0f}, {0.38f, 0.52f, 0.22f, 2.3f}},
        {0.95f, 0.95f, 1.0f}, 0.06f,
        0.50f, 0.20f, 0.55f, 0.25f, {42.0f, 76.0f},
        6.0f, 0.6f,
    },
    // --------------------------------------------------------------- Spruce --
    {
        "Spruce", TreeForm::Whorled, CanopyShape::ConeTiers,
        {8.0f, 16.0f}, 0.05f, {17.0f, 20.0f},
        {0.28f, 0.42f}, {0.85f, 1.00f},
        0.20f, 0.02f, 0.005f, 3,
        {0.12f, 0.22f}, 1.00f, 4, 6,
        {-0.35f, -0.10f}, {0.22f, 0.30f}, 0,
        0.50f, 0.20f, 0.10f,
        {0.7f, 1.0f}, 0.60f, 2, 0.20f, false,
        BARK_CONIFER, ENDGRAIN_CONIFER, CANOPY_NEEDLE, CARDS_NEEDLE,
        {{0.16f, 0.32f, 0.24f, 4.0f}, {0.20f, 0.36f, 0.22f, 3.0f}, {0, 0, 0, 0}, {0, 0, 0, 0}},
        {1.0f, 0.95f, 0.92f}, 0.06f,
        0.20f, 0.20f, 0.50f, 0.35f, {62.0f, 86.0f},
        4.0f, 1.0f,
    },
    // ----------------------------------------------------------------- Pine --
    {
        "Pine", TreeForm::Branching, CanopyShape::FlatTop,
        {10.0f, 18.0f}, 0.0f, {0.0f, 0.0f},
        {0.30f, 0.42f}, {0.0f, 0.0f},
        0.45f, 0.10f, 0.06f, 3,
        {0.65f, 0.78f}, 0.88f, 3, 5,
        {0.15f, 0.55f}, {0.20f, 0.30f}, 1,
        0.55f, 0.05f, 0.10f,
        {1.1f, 1.6f}, 0.50f, 2, 0.30f, false,
        BARK_CONIFER, ENDGRAIN_CONIFER, CANOPY_NEEDLE, CARDS_NEEDLE,
        {{0.36f, 0.48f, 0.22f, 2.0f}, {0.20f, 0.38f, 0.20f, 3.0f}, {0, 0, 0, 0}, {0, 0, 0, 0}},
        {1.05f, 0.92f, 0.85f}, 0.06f,
        0.30f, 0.25f, 0.30f, 0.25f, {58.0f, 84.0f},
        5.0f, 0.7f,
    },
    // ----------------------------------------------------------------- Bush --
    {
        "Bush", TreeForm::Bush, CanopyShape::Ball,
        {1.6f, 3.0f}, 0.0f, {0.0f, 0.0f},
        {0.06f, 0.10f}, {0.0f, 0.0f},
        0.60f, 0.20f, 0.0f, 0,
        {0.0f, 0.2f}, 0.30f, 2, 4,
        {0.6f, 1.2f}, {0.20f, 0.45f}, 0,
        0.50f, 0.0f, 0.12f,
        {1.0f, 1.6f}, 0.80f, 1, 0.30f, false,
        BARK_SMOOTH, ENDGRAIN_LIGHT, CANOPY_BROADLEAF, CARDS_BROADLEAF,
        {{0.30f, 0.48f, 0.22f, 4.0f}, {0.42f, 0.56f, 0.24f, 3.0f}, {0.55f, 0.30f, 0.22f, 0.6f}, {0, 0, 0, 0}},
        {1.0f, 1.0f, 1.0f}, 0.05f,
        0.50f, 0.40f, 0.50f, 0.40f, {38.0f, 80.0f},
        2.5f, 1.0f,
    },
};

} // namespace

const TreeSpecies& treeSpecies(int id) {
    return kSpecies[(id >= 0 && id < TREE_SPECIES_COUNT) ? id : 0];
}
