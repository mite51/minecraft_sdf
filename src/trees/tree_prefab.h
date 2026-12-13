#pragma once
#include "tree_skeleton.h"
#include "../vertex.h"
#include <filesystem>
#include <vector>

namespace TreePrefabs {
constexpr int variations = 5;
struct Recipe {
    int species = TREE_OAK, age = AGE_ADULT;
    uint32_t seed = 137;
};
struct Cell {
    int16_t x, y, z;
    uint8_t material, reserved = 0;
};
struct Bake {
    Recipe recipe;
    TreeSkeleton skeleton;
    std::vector<Cell> cells;
    std::vector<Vertex> vertices;
    std::vector<uint32_t> nearIndices, farIndices;
};

bool supported(int species, int age);
Recipe catalogRecipe(int species, int age, int variation);
std::filesystem::path filename(Recipe recipe);
Recipe readRecipe(const std::filesystem::path &path);
Bake generate(Recipe recipe);
// Remesh one damaged placement in canonical bake space, preserving its leaf noise and cut caps.
Bake remesh(const Bake& original,const std::vector<Cell>& remaining);
void save(const Bake &bake, const std::filesystem::path &path);
Bake load(const std::filesystem::path &path, Recipe expected);
Vec3 rotate(Vec3 point, unsigned turns); // about the centre of the root cell
} // namespace TreePrefabs
