#include "tree_cache.h"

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
    e.tree = buildTreeSkeleton(key.species, key.seed, key.rootPosition(), key.age);
    e.lastUse = clock_;
    return e.tree;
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
