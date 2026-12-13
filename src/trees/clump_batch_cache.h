#pragma once

#include "../renderer.h"
#include "../sdf_world.h"
#include "tree_textures.h"
#include <algorithm>
#include <map>
#include <tuple>
#include <unordered_map>

// Instance storage belongs to resident trees. Camera visibility selects ranges in
// that storage; turning in place never changes transforms or uploads a buffer.
class ClumpBatchCache {
    using Id = std::tuple<int, int, int, uint8_t, uint32_t, uint8_t>;
    struct PlacedClump { unsigned batch; ClumpInstance instance; };
    struct Tree {
        std::vector<PlacedClump> clumps;
        Vec3 lo, hi;
        float threshold = 0;
        unsigned references = 0;
        bool sparse = false, edited = false, visible = false, packed = false;
    };
    struct ChunkCards {
        std::vector<Tree*> owners; // parallel to the mesh's card ranges
    };
    struct Span { Tree* tree; uint32_t first, count; };
    std::map<Id, Tree> trees;
    std::unordered_map<const Mesh*, ChunkCards> chunks;
    std::array<std::vector<Span>, 20> spans;
    bool changedChunks = true;
    uint64_t editRevision = UINT64_MAX;
    Vec3 lastEye{};
    std::vector<DrawItem> filtered;

    static void prepare(Tree& resident, const TreeSkeleton& tree) {
        resident.lo = tree.boundsMin;
        resident.hi = tree.boundsMax;
        resident.threshold = std::max(45.f, tree.height * 2.5f);
        const bool spruce = tree.species == TREE_SPRUCE;
        resident.clumps.reserve(tree.clumps.size());
        for (const auto& cl : tree.clumps) {
            unsigned batch = ((spruce ? 5 : 0) + cl.seed % 5) * 2;
            const auto& limb = tree.segments[cl.segment];
            Vec3 axis = tree.node(limb, limb.nodeCount-1).p - tree.node(limb, 0).p;
            float twist = float(cl.seed >> 8) / 16777216.f;
            float yaw = spruce && limb.level ? std::atan2(axis.z, axis.x) + (twist-.5f)*.45f : twist*6.2831853f;
            Vec3 radii = cl.radii;
            if (spruce && !limb.level) radii.y *= -1; // leader shoots turn upward
            float gain = spruce ? LEAF_TINT_GAIN : 1.f;
            Vec3 tint(tree.leafTint[0]*gain, tree.leafTint[1]*gain, tree.leafTint[2]*gain);
            resident.clumps.push_back({batch, {cl.center, radii, std::cos(yaw), std::sin(yaw), tint}});
        }
    }

public:
    uint64_t revision = 0;
    size_t visibleTrees = 0;

    void remove(const Mesh* mesh) {
        auto it = chunks.find(mesh);
        if (it == chunks.end()) return;
        for (auto* tree : it->second.owners) if (tree) --tree->references;
        chunks.erase(it);
        changedChunks = true;
    }

    void add(const Chunk& c, TreeCache& prototypes) {
        if (!c.mesh) return;
        auto& owners = chunks[c.mesh].owners;
        for (const auto& r : c.mesh->cardRanges) {
            Tree* owner = nullptr;
            if (r.treeSlot >= 0 && size_t(r.treeSlot) < c.treeKeys.size()) {
                const auto& k = c.treeKeys[r.treeSlot];
                auto [it, fresh] = trees.try_emplace(Id{k.x,k.y,k.z,k.species,k.seed,k.age});
                owner = &it->second;
                if (fresh) prepare(*owner, prototypes.get(k));
                ++owner->references;
            }
            owners.push_back(owner);
        }
        changedChunks = true;
    }

    const std::vector<DrawItem>& update(Vec3 eye, const SDFLandscape& land, const std::vector<DrawItem>& visible,
                                       ClumpBatches& batches) {
        bool edits = editRevision != land.treeEditRevision;
        bool moved = eye.x != lastEye.x || eye.y != lastEye.y || eye.z != lastEye.z;
        bool repack = revision == 0;
        if (changedChunks || edits || moved) {
            for (auto it = trees.begin(); it != trees.end();) {
                Tree& t = it->second;
                if (!t.references) {
                    repack |= t.packed;
                    it = trees.erase(it);
                    continue;
                }
                ++it;
                if (edits || changedChunks) t.edited = land.state.hasTreeEdit(t.lo, t.hi);
                Vec3 closest(clampf(eye.x,t.lo.x,t.hi.x), clampf(eye.y,t.lo.y,t.hi.y), clampf(eye.z,t.lo.z,t.hi.z));
                float limit = t.threshold + (t.sparse ? 0.f : 5.f);
                bool sparse = dot(eye-closest, eye-closest) > limit*limit;
                bool shouldPack = !t.edited;
                repack |= t.packed != shouldPack || (shouldPack && t.sparse != sparse);
                t.sparse = sparse;
            }
            lastEye = eye;
            editRevision = land.treeEditRevision;
        }
        bool sameView = filtered.size() == visible.size() &&
            std::equal(filtered.begin(), filtered.end(), visible.begin(),
                       [](const DrawItem& a, const DrawItem& b) {
                           return a.mesh == b.mesh && a.offset.x == b.offset.x &&
                                  a.offset.y == b.offset.y && a.offset.z == b.offset.z &&
                                  a.quarterTurns == b.quarterTurns;
                       });
        if (!repack && !changedChunks && sameView) return filtered;

        changedChunks = false;
        visibleTrees = 0;
        for (auto& entry : trees) entry.second.visible = false;
        filtered = visible;
        for (auto& item : filtered) {
            // Resident terrain batches have no per-chunk tree/card ownership.
            auto registered = chunks.find(item.mesh);
            if (registered == chunks.end()) continue;
            const auto& owners = registered->second.owners;
            for (size_t i = 0; i < owners.size(); ++i) {
                Tree* tree = owners[i];
                if (tree && !tree->edited) {
                    item.selectCards = true;
                    if (!tree->visible) ++visibleTrees;
                    tree->visible = true;
                    continue;
                }
                const CardRange& r = item.mesh->cardRanges[i];
                auto& ranges = item.visibleCards;
                if (!ranges.empty() && ranges.back().first + ranges.back().count == r.first)
                    ranges.back().count += r.count;
                else ranges.push_back(r);
            }
        }
        if (repack) {
            ++revision;
            for (auto& b : batches) b.instances.clear();
            for (auto& s : spans) s.clear();
            // Keep the currently visible trees contiguous on a rebuild. Later
            // visibility changes only split or merge draw ranges.
            for (bool visibleFirst : {true, false}) {
                for (auto& entry : trees) {
                    Tree& t = entry.second;
                    t.packed = !t.edited;
                    if (!t.packed || t.visible != visibleFirst) continue;
                    for (const auto& local : t.clumps) {
                        size_t b = local.batch + unsigned(t.sparse);
                        auto& instances = batches[b].instances;
                        auto& runs = spans[b];
                        if (runs.empty() || runs.back().tree != &t)
                            runs.push_back({&t, (uint32_t)instances.size(), 0});
                        instances.push_back(local.instance);
                        ++runs.back().count;
                    }
                }
            }
        }
        for (size_t b = 0; b < batches.size(); ++b) {
            auto& ranges = batches[b].visible;
            ranges.clear();
            for (const Span& span : spans[b]) {
                if (!span.tree->visible) continue;
                if (!ranges.empty() && ranges.back().first + ranges.back().count == span.first)
                    ranges.back().count += span.count;
                else ranges.push_back({span.first, span.count});
            }
        }
        return filtered;
    }
};
