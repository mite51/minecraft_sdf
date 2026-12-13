#include "tree_prefab.h"
#include "forest_library.h"
#include "../blocks.h"
#include <algorithm>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace TreePrefabs {
namespace {
// Local build artifacts. The recipe is the portable, version-controlled asset.
constexpr uint32_t magic = 0x31425054; // TPB1
struct Header {
    uint32_t tag, version, species, age, seed, giant;
    Vec3 root, low, high;
    float height, radius, leafTint[3], barkTint[3];
};
struct StoredSegment {
    uint32_t firstNode, nodeCount;
    int32_t parent;
    uint8_t level, kind, square, reserved;
};

template <class T> void writeValue(std::ostream &out, const T &v) {
    static_assert(std::is_trivially_copyable_v<T>);
    out.write(reinterpret_cast<const char *>(&v), sizeof(v));
}
template <class T> void writeArray(std::ostream &out, const std::vector<T> &values) {
    static_assert(std::is_trivially_copyable_v<T>);
    writeValue(out, uint32_t(values.size()));
    out.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(T));
}
template <class T> void readArray(std::istream &in, std::vector<T> &values, uint64_t &remaining) {
    static_assert(std::is_trivially_copyable_v<T>);
    uint32_t n;
    in.read(reinterpret_cast<char *>(&n), sizeof(n));
    uint64_t bytes = uint64_t(n) * sizeof(T);
    if (remaining < sizeof(n) || bytes > remaining - sizeof(n)) throw std::runtime_error("Truncated prefab array");
    remaining -= sizeof(n) + bytes;
    values.resize(n);
    in.read(reinterpret_cast<char *>(values.data()), bytes);
}
} // namespace

void save(const Bake &b, const std::filesystem::path &path) {
    auto tmp = path;
    tmp += "." + std::to_string(std::random_device{}()) + ".tmp";
    try {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        const auto &t = b.skeleton;
        Header h{magic,
                 1,
                 uint32_t(b.recipe.species),
                 uint32_t(b.recipe.age),
                 b.recipe.seed,
                 uint32_t(t.giant),
                 t.root,
                 t.boundsMin,
                 t.boundsMax,
                 t.height,
                 t.baseRadius};
        std::copy_n(t.leafTint, 3, h.leafTint);
        std::copy_n(t.barkTint, 3, h.barkTint);
        writeValue(out, h);
        std::vector<StoredSegment> segments;
        segments.reserve(t.segments.size());
        for (const auto &s : t.segments)
            segments.push_back({s.firstNode, s.nodeCount, s.parent, s.level, s.kind, uint8_t(s.square), 0});
        writeArray(out, t.nodes);
        writeArray(out, segments);
        writeArray(out, t.clumps);
        writeArray(out, b.cells);
        writeArray(out, b.vertices);
        writeArray(out, b.nearIndices);
        writeArray(out, b.farIndices);
        out.close();
        std::filesystem::rename(tmp, path);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(tmp, ignored);
        throw;
    }
}

Bake load(const std::filesystem::path &path, Recipe expected) {
    uint64_t bytes = std::filesystem::file_size(path);
    if (bytes < sizeof(Header) || bytes > 256 * 1024 * 1024) throw std::runtime_error("Invalid prefab bake size");
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    Header h;
    in.read(reinterpret_cast<char *>(&h), sizeof(h));
    bytes -= sizeof(h);
    if (h.tag != magic || h.version != 1 || h.species != expected.species || h.age != expected.age ||
        h.seed != expected.seed)
        throw std::runtime_error("Prefab bake version or recipe mismatch");
    Bake b;
    b.recipe = expected;
    auto &t = b.skeleton;
    t.species = uint8_t(h.species);
    t.age = uint8_t(h.age);
    t.seed = h.seed;
    t.giant = h.giant != 0;
    t.root = h.root;
    t.boundsMin = h.low;
    t.boundsMax = h.high;
    t.height = h.height;
    t.baseRadius = h.radius;
    std::copy_n(h.leafTint, 3, t.leafTint);
    std::copy_n(h.barkTint, 3, t.barkTint);
    std::vector<StoredSegment> segments;
    readArray(in, t.nodes, bytes);
    readArray(in, segments, bytes);
    readArray(in, t.clumps, bytes);
    readArray(in, b.cells, bytes);
    readArray(in, b.vertices, bytes);
    readArray(in, b.nearIndices, bytes);
    readArray(in, b.farIndices, bytes);
    for (const auto &s : segments) {
        if (s.nodeCount < 2 || uint64_t(s.firstNode) + s.nodeCount > t.nodes.size() || s.kind > SEG_TWIG ||
            s.square > 1 || s.parent < -1 || s.parent >= int(t.segments.size()))
            throw std::runtime_error("Invalid prefab skeleton segment");
        t.segments.push_back({s.firstNode, s.nodeCount, s.parent, s.level, TreeSegmentKind(s.kind), s.square != 0});
    }
    for (const auto &c : t.clumps)
        if (c.segment < 0 || size_t(c.segment) >= t.segments.size())
            throw std::runtime_error("Invalid prefab clump owner");
    for (const auto *indices : {&b.nearIndices, &b.farIndices}) {
        if (indices->empty() || indices->size() % 3 ||
            *std::max_element(indices->begin(), indices->end()) >= b.vertices.size())
            throw std::runtime_error("Invalid prefab mesh indices");
    }
    if (bytes || b.cells.empty()) throw std::runtime_error("Invalid prefab payload");
    return b;
}
} // namespace TreePrefabs

void TreePrefabs::loadLibrary(Library& library, const std::filesystem::path& directory) {
    for (int species = 0; species < TREE_SPECIES_COUNT; ++species)
        for (int age = 0; age < AGE_COUNT; ++age) {
            if (!supported(species, age)) continue;
            for (int v = 0; v < variations; ++v) {
                auto r = catalogRecipe(species, age, v);
                library[(species * AGE_COUNT + age) * variations + v] = load(directory / filename(r), r);
            }
        }
}
