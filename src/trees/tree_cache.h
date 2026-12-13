// LRU cache of tree skeletons keyed by (species, seed, root block).
// Chunk generation, the mesher and felling all ask for the same trees, so each
// skeleton is built once and reused until it falls out of the cache.
// Single-threaded, like the rest of world generation and meshing.
#pragma once
#include <cstdint>
#include <unordered_map>

#include "tree_skeleton.h"
namespace TreePrefabs { struct Library; }

struct TreeKey {
    uint8_t species = 0;
    uint32_t seed = 0;
    int x = 0, y = 0, z = 0; // root block: the trunk stands on the centre of (x, z) at height y
                             // (a large tree's 2x2 trunk covers x..x+1, z..z+1)
    uint8_t age = AGE_ADULT;

    bool operator==(const TreeKey& o) const {
        return species == o.species && seed == o.seed && x == o.x && y == o.y && z == o.z && age == o.age;
    }
    bool canopyPrototypeSpecies() const { return species == TREE_OAK || species == TREE_SPRUCE; }
    unsigned canopyPrototype() const { return (species * AGE_COUNT + age) * 5 + seed % 5; }
    Vec3 rootPosition() const { return Vec3((float)x + 0.5f, (float)y, (float)z + 0.5f); }
};

class TreeCache {
public:
    explicit TreeCache(size_t capacity = 4096) : capacity_(capacity) {}

    // The skeleton for `key`, built on first use. The reference stays valid
    // until the next get() call that has to build a new tree.
    const TreeSkeleton& get(const TreeKey& key);
    void insert(const TreeKey& key,TreeSkeleton tree);

    // Opt-in prototype world, fixed at startup so saved voxel edits retain their original layout.
    bool useCanopyPrototypes = false;
    const TreePrefabs::Library* prefabs = nullptr;
    const TreeSkeleton& placementShape(const TreeKey& key);
    const TreeSkeleton& prototype(const TreeKey& key);
    size_t size() const { return entries_.size(); }
    size_t builds() const { return builds_; }
    size_t hits() const { return hits_; }
    void clear() { entries_.clear(); }

private:
    struct KeyHash {
        size_t operator()(const TreeKey& k) const;
    };
    struct Entry {
        TreeSkeleton tree;
        uint64_t lastUse = 0;
    };
    void evict();

    std::unordered_map<TreeKey, Entry, KeyHash> entries_;
    std::unordered_map<unsigned, TreeSkeleton> prototypes_;
    size_t capacity_;
    uint64_t clock_ = 0;
    size_t builds_ = 0, hits_ = 0;
};
