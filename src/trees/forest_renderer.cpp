#include "forest_renderer.h"
#include "../sdf_world.h"

void ForestRenderer::upload(Renderer& renderer, const TreePrefabs::Library& catalog) {
    library = &catalog;
    for (size_t i = 0; i < catalog.size(); ++i) {
        const auto& b = catalog[i];
        if (b.cells.empty()) continue;
        meshes[2 * i] = renderer.createMesh(b.vertices, b.nearIndices);
        meshes[2 * i + 1] = renderer.createMesh(b.vertices, b.farIndices);
    }
}

void ForestRenderer::beginFrame() {
    seen.clear();
    for (auto& group : groups)
        group.clear();
}

void ForestRenderer::place(Renderer& renderer, const SDFLandscape& land, const TreeKey& key, Vec3 eye,
                           std::vector<DrawItem>& edited) {
    // Placement rules reserve a single planting site at a given (x,z).
    auto id = chunkKey(key.x, key.z);
    if (!seen.insert(id).second) return;
    int slot = TreePrefabs::slot(key);
    const auto& bake = (*library)[slot];
    auto box = TreePrefabs::bounds(key, bake.skeleton);
    Vec3 origin = TreePrefabs::origin(key);
    if (!land.state.voxelEdits.empty() || !land.state.primitives.empty()) {
        auto& copy = damage[id];
        if (copy.revision != land.treeEditRevision) {
            std::vector<TreePrefabs::Cell> remaining;
            copy.changed = false;
            if (land.state.hasTreeEdit(box.lo, box.hi)) {
                remaining.reserve(bake.cells.size());
                for (auto c : bake.cells) {
                    auto p = TreePrefabs::placedCell(key.x, key.y, key.z, TreePrefabs::turns(key), c);
                    if (!land.prefabCellHidden(p.x, p.y, p.z, c.material)) remaining.push_back(c);
                }
                copy.changed = remaining.size() != bake.cells.size();
            }
            Mesh* replacement = nullptr;
            if (copy.changed && !remaining.empty()) {
                auto rebuilt = TreePrefabs::remesh(bake, remaining);
                replacement = renderer.createMesh(rebuilt.vertices, rebuilt.nearIndices);
            }
            renderer.destroyMesh(copy.mesh);
            copy.mesh = replacement;
            copy.revision = land.treeEditRevision;
        }
        if (copy.changed) {
            if (copy.mesh) edited.push_back({copy.mesh, origin, false, {}, uint8_t(TreePrefabs::turns(key))});
            return;
        }
    } else if (auto it = damage.find(id); it != damage.end()) {
        renderer.destroyMesh(it->second.mesh);
        damage.erase(it);
    }
    float cutoff = std::max(45.f, bake.skeleton.height * 2.5f);
    int lod = dot(origin - eye, origin - eye) > cutoff * cutoff;
    groups[slot * 2 + lod].push_back({origin.x, origin.y, origin.z, float(TreePrefabs::turns(key))});
}

const ForestFrame& ForestRenderer::finish(Renderer& renderer) {
    for (auto it = damage.begin(); it != damage.end();) {
        if (seen.count(it->first)) {
            ++it;
            continue;
        }
        renderer.destroyMesh(it->second.mesh);
        it = damage.erase(it);
    }
    next.clear();
    frame.draws.clear();
    for (size_t i = 0; i < groups.size(); ++i) {
        auto& group = groups[i];
        if (group.empty()) continue;
        frame.draws.push_back({meshes[i], uint32_t(next.size()), uint32_t(group.size())});
        next.insert(next.end(), group.begin(), group.end());
    }
    if (next != frame.transforms) {
        next.swap(frame.transforms);
        ++frame.revision;
    }
    return frame;
}

void ForestRenderer::release(Renderer& renderer) {
    for (auto mesh : meshes)
        renderer.destroyMesh(mesh);
    for (auto& pair : damage)
        renderer.destroyMesh(pair.second.mesh);
    meshes = {};
    damage.clear();
}
