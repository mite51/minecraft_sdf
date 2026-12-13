#include "trees/tree_prefab.h"
#include "trees/tree_voxelize.h"
#include "world.h"
#include <array>
#include <chrono>
#include <cstdio>
#include <map>

namespace fs = std::filesystem;
using namespace TreePrefabs;

static void verify(const Bake &b) {
    // Independent grid for the same skeleton; compare every rotated occupied cell.
    const auto tree = buildTreeSkeleton(b.recipe.species, b.recipe.seed, {.5f, 8, .5f}, b.recipe.age);
    using Coord = std::array<int, 3>;
    std::map<Coord, uint8_t> expected;
    forEachTreeVoxel(tree, -128, 0, -128, 128, 127, 128, [&](int x, int y, int z, bool wood) {
        auto &cell = expected[{x, y - 8, z}];
        if (wood || !cell) cell = wood ? TREE_WOOD : TREE_LEAF;
    });
    for (unsigned q = 0; q < 4; ++q) {
        std::map<Coord, uint8_t> actual;
        for (auto c : b.cells) {
            auto p = rotate({c.x + .5f, c.y + .5f, c.z + .5f}, q);
            actual[{floorToInt(p.x), floorToInt(p.y), floorToInt(p.z)}] = c.material;
        }
        if (actual != expected || actual.size() != b.cells.size())
            throw std::runtime_error("Prefab occupancy mismatch");
        std::map<Coord, uint8_t> next;
        for (auto &item : expected)
            next[{-item.first[2], item.first[1], item.first[0]}] = item.second;
        expected.swap(next);
    }
}

int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--list") {
            for (int sp = 0; sp < TREE_SPECIES_COUNT; ++sp)
                for (int age = 0; age < AGE_COUNT; ++age) {
                    if (!supported(sp, age)) continue;
                    for (int v = 0; v < variations; ++v)
                        std::puts(filename(catalogRecipe(sp, age, v)).string().c_str());
                }
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--validate") {
            auto recipe = readRecipe(argv[2]);
            verify(generate(recipe));
            std::printf("Valid recipe: %s\n", filename(recipe).string().c_str());
            return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "--recipe") {
            auto r = readRecipe(argv[2]);
            auto b = generate(r);
            verify(b);
            save(b, argv[3]);
            return 0;
        }
        if (argc != 3)
            throw std::runtime_error("Usage: TreePrefabBake --list | --validate recipe | --recipe recipe output | "
                                     "--library directory | --verify directory");
        fs::path dir = argv[2];
        bool check = std::string(argv[1]) == "--verify";
        if (!check && std::string(argv[1]) != "--library") throw std::runtime_error("Unknown command");
        if (!check) fs::create_directories(dir);
        auto start = std::chrono::steady_clock::now();
        int count = 0;
        uintmax_t bytes = 0;
        for (int sp = 0; sp < TREE_SPECIES_COUNT; ++sp)
            for (int age = 0; age < AGE_COUNT; ++age) {
                if (!supported(sp, age)) continue;
                for (int v = 0; v < variations; ++v) {
                    auto r = catalogRecipe(sp, age, v);
                    auto path = dir / filename(r);
                    if (check)
                        verify(load(path, r));
                    else
                        save(generate(r), path);
                    ++count;
                    bytes += fs::file_size(path);
                }
            }
        std::printf("%s %d variants, %.1f MiB, %.3f s\n", check ? "Verified" : "Baked", count, bytes / 1048576.,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
