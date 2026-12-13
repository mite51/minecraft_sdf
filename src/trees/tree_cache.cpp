#include "tree_cache.h"
#include "forest_library.h"

#include <algorithm>
#include <vector>

size_t TreeCache::KeyHash::operator()(const TreeKey& k) const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) {
        h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    };
    mix(k.species);
    mix(k.seed);
    mix((uint32_t)k.x);
    mix((uint32_t)k.y);
    mix((uint32_t)k.z);
    mix(k.age);
    return (size_t)h;
}

const TreeSkeleton& TreeCache::prototype(const TreeKey& key) {
    auto [it, fresh] = prototypes_.try_emplace(key.canopyPrototype());
    if (fresh) it->second = buildTreeSkeleton(key.species, 137u + (key.seed % 5) * 101u, {}, key.age);
    return it->second;
}

const TreeSkeleton& TreeCache::get(const TreeKey& key) {
    ++clock_;
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        ++hits_;
        it->second.lastUse = clock_;
        return it->second.tree;
    }
    if (entries_.size() >= capacity_) evict();
    ++builds_;
    Entry& e = entries_[key];
    if (prefabs) {
        const auto& local = (*prefabs)[TreePrefabs::slot(key)].skeleton;
        e.tree = local;
        const auto box = TreePrefabs::bounds(key, local);
        e.tree.boundsMin = box.lo;
        e.tree.boundsMax = box.hi;
        e.tree.root = TreePrefabs::placedPoint(key, local.root);
        for (auto& n : e.tree.nodes)
            n.p = TreePrefabs::placedPoint(key, n.p);
        for (auto& c : e.tree.clumps) {
            c.center = TreePrefabs::placedPoint(key, c.center);
            if (TreePrefabs::turns(key) & 1) std::swap(c.radii.x, c.radii.z);
        }
    } else if (useCanopyPrototypes && key.canopyPrototypeSpecies()) {
        e.tree = prototype(key);
        Vec3 offset = key.rootPosition();
        e.tree.root += offset;
        e.tree.boundsMin += offset;
        e.tree.boundsMax += offset;
        for (auto& n : e.tree.nodes) n.p += offset;
        for (auto& c : e.tree.clumps) c.center += offset;
    } else {
        e.tree = buildTreeSkeleton(key.species, key.seed, key.rootPosition(), key.age);
    }
    e.lastUse = clock_;
    return e.tree;
}

const TreeSkeleton& TreeCache::placementShape(const TreeKey& key) {
    return prefabs ? (*prefabs)[TreePrefabs::slot(key)].skeleton : get(key);
}

void TreeCache::insert(const TreeKey& key, TreeSkeleton tree) {
    if (entries_.size() >= capacity_) evict();
    entries_.insert_or_assign(key, Entry{std::move(tree), ++clock_});
}

// Drop the least recently used quarter in one pass, so eviction cost is
// amortised instead of paid on every insert.
void TreeCache::evict() {
    if (entries_.empty()) return;
    std::vector<uint64_t> ages;
    ages.reserve(entries_.size());
    for (auto& kv : entries_) ages.push_back(kv.second.lastUse);
    size_t drop = std::max<size_t>(1, ages.size() / 4);
    std::nth_element(ages.begin(), ages.begin() + (drop - 1), ages.end());
    uint64_t cutoff = ages[drop - 1];
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->second.lastUse <= cutoff) it = entries_.erase(it);
        else ++it;
    }
}
