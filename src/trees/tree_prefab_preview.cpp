#include "tree_prefab_preview.h"
#include "../blocks.h"
#include "../sprites.h"
#include "imgui.h"
#include <chrono>
#include <cstdio>

using namespace TreePrefabs;
using Clock = std::chrono::steady_clock;

TreePrefabPreview::TreePrefabPreview() {
    const auto path = assetDirectory() / "prefabs" / "adult-oak.tree";
    std::snprintf(recipePath, sizeof(recipePath), "%s", path.string().c_str());
}
bool TreePrefabPreview::setView(const std::string &name) {
    const char *names[] = {"near", "far", "cells", "skeleton"};
    for (int i = Near; i <= Skeleton; ++i)
        if (name == names[i]) {
            view = i;
            return true;
        }
    return false;
}
bool TreePrefabPreview::setRotation(const std::string &degrees) {
    for (int i = 0; i < 4; ++i)
        if (degrees == std::to_string(i * 90)) {
            rotation = i;
            return true;
        }
    return false;
}

void TreePrefabPreview::install(Bake bake) {
    auto entry = std::make_shared<Entry>();
    entry->bake = std::move(bake);
    resident.push_back(entry);
    current = std::move(entry);
    error.clear();
}
void TreePrefabPreview::selectCatalog() {
    attempted = true;
    try {
        auto recipe = catalogRecipe(species, age, variation);
        for (auto &e : resident) {
            const auto &r = e->bake.recipe;
            if (e->recipeFile.empty() && r.species == recipe.species && r.age == recipe.age && r.seed == recipe.seed) {
                current = e;
                error.clear();
                return;
            }
        }
        auto start = Clock::now();
        install(load(std::filesystem::path(TREE_PREFAB_DIR) / filename(recipe), recipe));
        current->prepareMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    } catch (const std::exception &e) {
        error = e.what();
    }
}
void TreePrefabPreview::openRecipe(const std::filesystem::path &path) {
    attempted = true;
    try {
        auto start = Clock::now();
        auto r = readRecipe(path);
        // Custom recipes use the same production baker as the offline tool.
        install(generate(r));
        current->recipeFile = path;
        current->prepareMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        species = r.species;
        age = r.age;
        for (int i = 0; i < variations; ++i)
            if (catalogRecipe(species, age, i).seed == r.seed) variation = i;
        std::snprintf(recipePath, sizeof(recipePath), "%s", path.string().c_str());
    } catch (const std::exception &e) {
        error = e.what();
    }
}

void TreePrefabPreview::drawUI() {
    if (!attempted) selectCatalog();
    bool changed = false;
    const char *names[TREE_SPECIES_COUNT];
    for (int i = 0; i < TREE_SPECIES_COUNT; ++i)
        names[i] = treeSpecies(i).name;
    changed |= ImGui::Combo("Species", &species, names, TREE_SPECIES_COUNT);
    if (!supported(species, age)) age = AGE_ADULT;
    if (ImGui::BeginCombo("Growth stage", treeAgeName(age))) {
        for (int i = 0; i < AGE_COUNT; ++i)
            if (supported(species, i) && ImGui::Selectable(treeAgeName(i), i == age)) {
                age = i;
                changed = true;
            }
        ImGui::EndCombo();
    }
    int displayVariant = variation + 1;
    if (ImGui::SliderInt("Catalog variant", &displayVariant, 1, variations)) {
        variation = displayVariant - 1;
        changed = true;
    }
    const bool loadCatalog = ImGui::Button("Load catalog variant");
    if (changed || loadCatalog) selectCatalog();
    ImGui::Checkbox("Isolate preview", &isolate);
    const char *views[] = {"Near mesh", "Far mesh", "Occupied cells", "Skeleton"};
    ImGui::Combo("View", &view, views, 4);
    const char *rotations[] = {"0 degrees", "90 degrees", "180 degrees", "270 degrees"};
    ImGui::Combo("Rotation", &rotation, rotations, 4);
    if (ImGui::CollapsingHeader("Recipe file")) {
        ImGui::InputText("Path", recipePath, sizeof(recipePath));
        if (ImGui::Button("Preview recipe")) openRecipe(recipePath);
    }
    if (!error.empty()) ImGui::TextWrapped("%s", error.c_str());
    if (!current) return;
    const auto &b = current->bake;
    ImGui::Separator();
    if (!current->recipeFile.empty())
        ImGui::TextWrapped("Recipe: %s", current->recipeFile.filename().string().c_str());
    ImGui::Text("%s / %s / seed %u", treeSpecies(b.recipe.species).name, treeAgeName(b.recipe.age), b.recipe.seed);
    ImGui::Text("Near %zu tris   Far %zu tris", b.nearIndices.size() / 3, b.farIndices.size() / 3);
    ImGui::Text("%zu cells   %zu branches", b.cells.size(), b.skeleton.segments.size());
    if (ImGui::CollapsingHeader("Bake details")) {
        const auto &lo = b.skeleton.boundsMin;
        const auto &hi = b.skeleton.boundsMax;
        ImGui::Text("Local bounds (%.1f, %.1f, %.1f)", lo.x, lo.y, lo.z);
        ImGui::Text("          to (%.1f, %.1f, %.1f)", hi.x, hi.y, hi.z);
        ImGui::Text("Prepare %.3f ms   Last upload %.3f ms", current->prepareMs, current->uploadMs);
        ImGui::Text("GPU uploads %u   Reuses %u", current->uploads, current->reuses);
    }
    if (ImGui::Button("Pin for comparison")) pinned = current;
    if (pinned) {
        ImGui::SameLine();
        if (ImGui::Button("Unpin")) pinned.reset();
        if (pinned) {
            const auto &r = pinned->bake.recipe;
            ImGui::TextWrapped("Right: %s / %s / seed %u", treeSpecies(r.species).name, treeAgeName(r.age), r.seed);
        }
    }
}

void TreePrefabPreview::drawEntry(Entry &entry, Renderer &renderer, Vec3 origin, std::vector<DrawItem> &items,
                                  std::vector<LineVertex> &lines) {
    const auto &b = entry.bake;
    if (view == Near || view == Far) {
        const auto start = Clock::now();
        auto &mesh = entry.meshes[view];
        const bool reused = mesh != nullptr;
        if (!mesh) {
            mesh = renderer.createMesh(b.vertices, view == Near ? b.nearIndices : b.farIndices);
            ++entry.uploads;
            entry.uploadMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }
        if (mesh) {
            items.push_back({mesh, origin});
            items.back().quarterTurns = uint8_t(rotation);
        }
        if (reused) {
            ++entry.reuses;
            entry.reuseUs += std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        }
        return;
    }
    auto line = [&](Vec3 a, Vec3 end, const Vec3 &tint) {
        for (auto v : {a, end}) {
            Vec3 p = origin + rotate(v, rotation);
            lines.push_back({{p.x, p.y, p.z}, {tint.x, tint.y, tint.z, 1}});
        }
    };
    if (view == Skeleton) {
        const auto &tree = b.skeleton;
        for (auto &s : tree.segments)
            for (uint32_t i = 1; i < s.nodeCount; ++i)
                line(tree.node(s, i - 1).p, tree.node(s, i).p, {1, .65f, .18f});
    } else {
        for (auto c : b.cells) {
            Vec3 base{float(c.x), float(c.y), float(c.z)};
            Vec3 color = c.material == TREE_WOOD ? Vec3{1, .6f, .17f} : Vec3{.25f, .85f, .4f};
            for (int axis = 0; axis < 3; ++axis)
                for (int u = 0; u < 2; ++u)
                    for (int v = 0; v < 2; ++v) {
                        const Vec3 axes[] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
                        Vec3 p = base + axes[(axis + 1) % 3] * float(u) + axes[(axis + 2) % 3] * float(v);
                        line(p, p + axes[axis], color);
                    }
        }
    }
}
void TreePrefabPreview::append(Renderer &renderer, Vec3 anchor, Vec3 right, Vec3 eye, Vec3 forward,
                               std::vector<DrawItem> &items, std::vector<LineVertex> &lines) {
    if (!attempted) selectCatalog();
    for (auto it = resident.begin(); it != resident.end();) {
        if (*it == current || *it == pinned) {
            ++it;
            continue;
        }
        for (auto mesh : (*it)->meshes)
            renderer.destroyMesh(mesh);
        it = resident.erase(it);
    }
    if (!current) return;
    if (isolate) right = normalize(cross(forward, Vec3(0, 1, 0)));
    Vec3 offset{};
    if (pinned) {
        auto radius = [](const Bake &b) {
            auto lo = b.skeleton.boundsMin, hi = b.skeleton.boundsMax;
            return std::max({std::fabs(lo.x), std::fabs(lo.z), std::fabs(hi.x), std::fabs(hi.z)});
        };
        offset = right * ((radius(current->bake) + radius(pinned->bake) + 3.f) * .5f);
    }
    Vec3 origin{std::floor(anchor.x), anchor.y, std::floor(anchor.z)};
    if (isolate) {
        // Fit the comparison on a shared ground plane in the space beside Tree Lab.
        const auto &tree = current->bake.skeleton;
        const auto &other = pinned ? pinned->bake.skeleton : tree;
        float low = std::min(tree.boundsMin.y, other.boundsMin.y);
        float high = std::max(tree.boundsMax.y, other.boundsMax.y);
        float midY = (low + high) * .5f;
        auto extent = [&](const TreeSkeleton &t) {
            float x = std::max(std::fabs(t.boundsMin.x - .5f), std::fabs(t.boundsMax.x - .5f));
            float z = std::max(std::fabs(t.boundsMin.z - .5f), std::fabs(t.boundsMax.z - .5f));
            return length(Vec3(x, (high - low) * .5f, z)) + 1.f;
        };
        const auto size = ImGui::GetIO().DisplaySize;
        float side = std::min(350.f, size.x * .6f);
        float tanVertical = std::tan(35.f * 0.01745329f);
        float tanHorizontal = tanVertical * std::max(1.f, size.x - side) / std::max(1.f, size.y);
        float sphere = std::max(extent(tree), extent(other));
        float depth = std::max(sphere / std::sin(std::atan(tanVertical)),
                               (sphere + length(offset)) / std::sin(std::atan(tanHorizontal)));
        origin =
            eye + forward * depth - right * (depth * tanVertical * side / std::max(1.f, size.y)) - Vec3(.5f, midY, .5f);
    }
    drawEntry(*current, renderer, origin - offset, items, lines);
    if (pinned) drawEntry(*pinned, renderer, origin + offset, items, lines);
}
void TreePrefabPreview::printStats() const {
    if (current && current->uploads)
        std::printf("Tree prefab preview: prepare %.3f ms, last mesh upload %.3f ms, %u uploads, %u cached submissions "
                    "averaging %.3f us\n",
                    current->prepareMs, current->uploadMs, current->uploads, current->reuses,
                    current->reuses ? current->reuseUs / current->reuses : 0.0);
}
void TreePrefabPreview::release(Renderer &renderer) {
    for (auto &e : resident)
        for (auto mesh : e->meshes)
            renderer.destroyMesh(mesh);
    resident.clear();
    pinned.reset();
    current.reset();
    attempted = false;
}
