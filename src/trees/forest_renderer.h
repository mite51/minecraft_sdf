#pragma once
#include "forest_library.h"
#include "../renderer.h"
#include <unordered_map>
#include <unordered_set>

class SDFLandscape;
class ForestRenderer {
  public:
    void upload(Renderer& renderer, const TreePrefabs::Library& library);
    void beginFrame();
    void place(Renderer& renderer, const SDFLandscape& land, const TreeKey& key, Vec3 eye,
               std::vector<DrawItem>& edited);
    const ForestFrame& finish(Renderer& renderer);
    void release(Renderer& renderer);

  private:
    struct Damage {
        Mesh* mesh = nullptr;
        uint64_t revision = UINT64_MAX;
        bool changed = false;
    };
    const TreePrefabs::Library* library = nullptr;
    std::array<Mesh*, TreePrefabs::slotCount * 2> meshes{};
    std::array<std::vector<std::array<float, 4>>, TreePrefabs::slotCount * 2> groups;
    std::unordered_map<uint64_t, Damage> damage;
    std::unordered_set<uint64_t> seen;
    ForestFrame frame;
    std::vector<std::array<float, 4>> next;
};
