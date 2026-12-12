// Where trees and bushes grow. Pure functions of world position (plus the
// terrain), so any chunk can ask about trees rooted in its neighbours without
// those neighbours existing.
//
//   * Trees sit on a jittered 7-block grid. Forest density decides whether a
//     cell gets a tree, the biome (temperature, moisture, altitude) decides the
//     species, and a priority hash thins neighbours closer than their spacing.
//     Main-layer trees are adults, young trees or (some species) large 2x2 trees.
//   * Understory: saplings and young trees on a jittered 4-block grid fill the
//     gaps, kept out of main-layer crowns and spaced among themselves.
//   * Bushes sit on a jittered 4-block grid, favour forest edges and clearings,
//     and are dropped inside a tree's crown.
#pragma once
#include <vector>

#include "tree_cache.h"

// Furthest a tree's wood or leaves reach from its trunk (large oak).
// A chunk must consider trees rooted up to this far outside its edges.
constexpr int TREE_REACH = 24; // includes the longest forked oak limbs and their outer shoots

struct TreeBiome {
    float temperature = 0; // 0 cold .. 1 warm (falls with altitude)
    float moisture = 0;    // 0 dry .. 1 wet
    float forest = 0;      // 0 open .. 1 dense woodland
    int groundY = 0;       // block the trunk stands in (top grass block + 1)
};

TreeBiome sampleTreeBiome(int wx, int wz, int groundY);

// Relative chance of `species` growing in `b` (0 = never). Combines the
// species weight with its temperature, moisture and altitude preferences.
float treeSuitability(int species, const TreeBiome& b);

struct PlacedTree {
    TreeKey key; // key.age: growth stage
};

// Blocks kept clear around a trunk of this species and age.
float treeSpacing(int species, int age);

// Every tree and bush whose trunk lies in [x0, x1) x [z0, z1), in a fixed order.
// Uses `cache` to read crown sizes when keeping bushes out of tree crowns.
void placeTrees(int x0, int z0, int x1, int z1, bool allowRaise, TreeCache& cache, std::vector<PlacedTree>& out);
