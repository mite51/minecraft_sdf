#include "tree_prefab.h"
#include "tree_mesher.h"
#include "tree_textures.h"
#include "tree_voxelize.h"
#include "../world.h"
#include <string>
#include <charconv>
#include <fstream>
#include <map>
#include <stdexcept>

namespace TreePrefabs {
bool supported(int species, int age) {
    if (species < 0 || species >= TREE_SPECIES_COUNT || age < 0 || age >= AGE_COUNT) return false;
    if (species == TREE_BUSH) return age == AGE_ADULT;
    return age != AGE_LARGE || treeCanBeLarge(species);
}
Recipe catalogRecipe(int species, int age, int variation) {
    if (!supported(species, age) || variation < 0 || variation >= variations)
        throw std::invalid_argument("Unsupported tree recipe");
    return {species, age, uint32_t(137 + variation * 101)};
}
std::filesystem::path filename(Recipe r) {
    return std::string(treeSpecies(r.species).name) + "-" + treeAgeName(r.age) + "-" + std::to_string(r.seed) +
           ".treebake";
}
Recipe readRecipe(const std::filesystem::path &path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open recipe: " + path.string());
    std::map<std::string, std::string> fields;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        auto pos = line.find('=');
        if (pos == std::string::npos) throw std::runtime_error("Expected field=value: " + line);
        auto field = line.substr(0, pos);
        if (field != "species" && field != "age" && field != "seed")
            throw std::runtime_error("Unknown field: " + field);
        if (!fields.emplace(field, line.substr(pos + 1)).second) throw std::runtime_error("Duplicate field: " + field);
    }
    Recipe r{-1, -1, 0};
    for (int i = 0; i < TREE_SPECIES_COUNT; ++i)
        if (fields["species"] == treeSpecies(i).name) r.species = i;
    for (int i = 0; i < AGE_COUNT; ++i)
        if (fields["age"] == treeAgeName(i)) r.age = i;
    if (r.species < 0) throw std::runtime_error("Unknown or missing species");
    if (!supported(r.species, r.age)) throw std::runtime_error("Unsupported or missing age for " + fields["species"]);
    const auto &seed = fields["seed"];
    auto end = seed.data() + seed.size();
    auto parsed = std::from_chars(seed.data(), end, r.seed);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::runtime_error("seed must be an unsigned 32-bit integer");
    return r;
}
Vec3 rotate(Vec3 p, unsigned turns) {
    for (unsigned i = 0; i < (turns % 4); ++i)
        p = {1 - p.z, p.y, p.x};
    return p;
}

static Bake build(Recipe r, const Bake* original,const std::vector<Cell>* remaining) {
    if (!supported(r.species, r.age)) throw std::invalid_argument("Unsupported tree species or age");
    // Lift the authoring volume off Y=0 to retain cells below the root.
    constexpr int rootY = 8;
    TreeKey key{uint8_t(r.species), r.seed, 0, rootY, 0, uint8_t(r.age)};
    World world;
    if (original) {
        auto skeleton = original->skeleton;
        skeleton.root.y += rootY;
        skeleton.boundsMin.y += rootY;
        skeleton.boundsMax.y += rootY;
        for (auto& n : skeleton.nodes)
            n.p.y += rootY;
        for (auto& c : skeleton.clumps)
            c.center.y += rootY;
        world.trees.insert(key, std::move(skeleton));
    }
    const TreeSkeleton &tree = world.trees.get(key);
    Bake bake;
    bake.recipe = r;
    bake.skeleton = tree;
    bake.skeleton.root.y -= rootY;
    bake.skeleton.boundsMin.y -= rootY;
    bake.skeleton.boundsMax.y -= rootY;
    for (auto &node : bake.skeleton.nodes)
        node.p.y -= rootY;
    for (auto &clump : bake.skeleton.clumps)
        clump.center.y -= rootY;
    int x0 = (floorToInt(tree.boundsMin.x) - 1) >> 4, x1 = (floorToInt(tree.boundsMax.x) + 1) >> 4;
    int z0 = (floorToInt(tree.boundsMin.z) - 1) >> 4, z1 = (floorToInt(tree.boundsMax.z) + 1) >> 4;
    for (int z = z0; z <= z1; ++z)
        for (int x = x0; x <= x1; ++x) {
            auto c = std::make_unique<Chunk>();
            c->cx = x;
            c->cz = z;
            c->blocks.resize(CHUNK_SIZE * CHUNK_SIZE * CHUNK_HEIGHT, AIR);
            c->treeKeys.push_back(key);
            if (!remaining) voxelizeTree(tree, *c);
            world.insertGenerated(std::move(c));
        }
    if (remaining)
        for (auto cell : *remaining) {
            auto* chunk = world.find(cell.x >> 4, cell.z >> 4);
            if (chunk) chunk->set(cell.x & 15, cell.y + rootY, cell.z & 15, cell.material);
        }
    for (int z = z0; z <= z1; ++z)
        for (int x = x0; x <= x1; ++x) {
            const Chunk &chunk = *world.find(x, z);
            for (int y = 0; y < CHUNK_HEIGHT; ++y)
                for (int dz = 0; dz < 16; ++dz)
                    for (int dx = 0; dx < 16; ++dx) {
                        uint8_t material = chunk.get(dx, y, dz);
                        if (material != AIR)
                            bake.cells.push_back(
                                {int16_t(x * 16 + dx), int16_t(y - rootY), int16_t(z * 16 + dz), material});
                    }
            const size_t start = bake.vertices.size();
            emitTreeBark(world, chunk, nullptr, bake.vertices, bake.nearIndices);
            emitTreeCanopy(world, chunk, nullptr, bake.vertices, bake.nearIndices);
            for (size_t i = start; i < bake.vertices.size(); ++i) {
                bake.vertices[i].pos[0] += float(x * 16);
                bake.vertices[i].pos[1] -= rootY;
                bake.vertices[i].pos[2] += float(z * 16);
            }
        }
    // Keep complete leaf-card quads so the far silhouette never contains half cards.
    unsigned card = 0;
    for (size_t i = 0; i < bake.nearIndices.size();) {
        bool cutout = isTreeCardVertex(bake.vertices[bake.nearIndices[i]]);
        size_t count = cutout ? 6 : 3;
        if (i + count > bake.nearIndices.size()) throw std::logic_error("Invalid tree primitive");
        if (!cutout || card++ % 3 == 0)
            bake.farIndices.insert(bake.farIndices.end(), bake.nearIndices.begin() + i,
                                   bake.nearIndices.begin() + i + count);
        i += count;
    }
    return bake;
}
Bake generate(Recipe r) { return build(r,nullptr,nullptr); }
Bake remesh(const Bake& original,const std::vector<Cell>& remaining) { return build(original.recipe,&original,&remaining); }
} // namespace TreePrefabs
