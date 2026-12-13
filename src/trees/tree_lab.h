// Tree lab: a debug panel for tuning species. Builds skeletons at an anchor
// point and draws them as overlay lines (trunk/limbs/twigs, radius
// rings, clump ellipsoids). Toggle with 2; press P while flying to move the
// anchor to the block under the crosshair. The "World placement" section
// overlays the trees the world generator places around the camera and shows
// the biome and species suitability under the crosshair.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "imgui.h"
#include "../world.h"
#include "../vertex.h"
#include "tree_placement.h"
#include "tree_prefab_preview.h"
#include "tree_skeleton.h"

struct TreeLab {
    enum Lineup { Single = 0, Seeds, AllSpecies, Ages };

    bool open = false;
    TreePrefabPreview prefabs;
    int species = TREE_OAK;
    int seed = 1;
    int age = AGE_ADULT;
    bool allAges = false; // lineup: one tree per age instead of per seed/species
    int lineup = Single;
    int lineupCount = 5;
    float spacing = 14.0f;
    bool showRadii = true, showClumps = true, showBounds = false;

    bool anchored = false;
    Vec3 anchor;
    Vec3 lineupDir{1, 0, 0};

    std::vector<TreeSkeleton> trees;

    // World placement overlay.
    bool showPlaced = false, placedClumps = false;
    int placedRadius = 48;
    std::vector<PlacedTree> placed;
    bool probeValid = false;
    TreeBiome probe;

    void place(const Vec3& p, const Vec3& right) {
        anchor = p;
        Vec3 flat(right.x, 0, right.z);
        lineupDir = length(flat) > 1e-4f ? normalize(flat) : Vec3(1, 0, 0);
        anchored = true;
    }

    // Cheap (microseconds per tree), so the lab simply rebuilds every frame.
    void rebuild() {
        trees.clear();
        if (!anchored) return;
        int n = lineup == Single ? 1 : (lineup == Seeds ? lineupCount : (lineup == Ages ? (int)AGE_COUNT : (int)TREE_SPECIES_COUNT));
        for (int i = 0; i < n; ++i) {
            Vec3 at = anchor + lineupDir * (spacing * ((float)i - 0.5f * (float)(n - 1)));
            int sp = lineup == AllSpecies ? i : species;
            uint32_t sd = (uint32_t)(lineup == Seeds ? seed + i : seed);
            trees.push_back(buildTreeSkeleton(sp, sd, at, lineup == Ages ? i : age));
        }
    }

    // Refresh the world overlay and the biome probe. `probeHit` is the block
    // position under the crosshair, if any.
    void updateWorld(const Vec3& cam, bool probeHit, const Vec3& probePos, TreeCache& cache, bool allowRaise) {
        placed.clear();
        if (showPlaced) {
            int cx = (int)std::floor(cam.x), cz = (int)std::floor(cam.z);
            placeTrees(cx - placedRadius, cz - placedRadius, cx + placedRadius, cz + placedRadius, allowRaise, cache, placed);
        }
        probeValid = probeHit;
        if (probeHit) {
            int wx = (int)std::floor(probePos.x), wz = (int)std::floor(probePos.z);
            int top = grassTopY(wx, wz, allowRaise);
            probe = sampleTreeBiome(wx, wz, top >= 0 ? top + 1 : (int)std::floor(probePos.y) + 1);
        }
    }

    void buildLines(std::vector<LineVertex>& out, TreeCache& cache) const {
        for (const TreeSkeleton& t : trees) addTree(t, out, showRadii, showClumps, showBounds);
        for (const PlacedTree& p : placed) addTree(cache.get(p.key), out, false, placedClumps, false);
    }

    void drawUI() {
        if (!open) return;
        static const char* lineups[] = {"Single", "Seed row", "All species", "All ages"};
        static const char* ages[] = {"Sapling", "Young", "Adult", "Large"};
        const ImGuiIO& io = ImGui::GetIO();
        ImGui::SetNextWindowPos({io.DisplaySize.x - 16.0f, 16.0f}, ImGuiCond_Always, {1.0f, 0.0f});
        ImGui::SetNextWindowSize({330, 0}, ImGuiCond_Always);
        ImGui::Begin("Tree lab (2)", &open, ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove);

        ImGui::Checkbox("Prefab library", &prefabs.open);
        if (prefabs.open) {
            prefabs.drawUI();
            ImGui::End();
            return;
        }
        const char* names[TREE_SPECIES_COUNT];
        for (int i = 0; i < TREE_SPECIES_COUNT; ++i) names[i] = treeSpecies(i).name;
        ImGui::SetNextItemWidth(160);
        ImGui::Combo("Species", &species, names, TREE_SPECIES_COUNT);
        ImGui::SetNextItemWidth(160);
        ImGui::InputInt("Seed", &seed);
        ImGui::SameLine();
        if (ImGui::Button("Random")) seed = (int)((uint32_t)ImGui::GetTime() * 2654435761u >> 1) ^ (seed * 7919);
        ImGui::SetNextItemWidth(160);
        ImGui::Combo("Age", &age, ages, AGE_COUNT);
        ImGui::SetNextItemWidth(160);
        ImGui::Combo("Lineup", &lineup, lineups, 4);
        if (lineup == Seeds) {
            ImGui::SetNextItemWidth(160);
            ImGui::SliderInt("Count", &lineupCount, 2, 9);
        }
        if (lineup != Single) {
            ImGui::SetNextItemWidth(160);
            ImGui::SliderFloat("Spacing", &spacing, 4.0f, 30.0f, "%.0f blocks");
        }
        ImGui::Checkbox("Radii", &showRadii);
        ImGui::SameLine();
        ImGui::Checkbox("Clumps", &showClumps);
        ImGui::SameLine();
        ImGui::Checkbox("Bounds", &showBounds);

        ImGui::Separator();
        if (!anchored) {
            ImGui::TextWrapped("Fly to a spot, look at the ground and press P to place the preview.");
        } else {
            ImGui::TextDisabled("Anchor %.1f %.1f %.1f  (P to move)", anchor.x, anchor.y, anchor.z);
            for (const TreeSkeleton& t : trees) {
                int wood = 0, twig = 0;
                for (const TreeSegment& s : t.segments) {
                    if (s.kind == SEG_TWIG) ++twig;
                    else ++wood;
                }
                Vec3 ext = t.boundsMax - t.boundsMin;
                ImGui::ColorButton("##tint", {t.leafTint[0], t.leafTint[1], t.leafTint[2], 1},
                                   ImGuiColorEditFlags_NoTooltip, {12, 12});
                ImGui::SameLine();
                ImGui::Text("%s %s #%u  h %.1f  r %.2f", treeAgeName(t.age), treeSpecies(t.species).name, t.seed,
                            t.height, t.baseRadius);
                ImGui::TextDisabled("   %d limbs  %d twigs  %d clumps  %.0fx%.0fx%.0f",
                                    wood, twig, (int)t.clumps.size(), ext.x, ext.y, ext.z);
            }
        }

        if (ImGui::CollapsingHeader("World placement")) {
            ImGui::Checkbox("Show placed trees", &showPlaced);
            ImGui::SameLine();
            ImGui::Checkbox("Clumps##placed", &placedClumps);
            ImGui::SetNextItemWidth(160);
            ImGui::SliderInt("Radius", &placedRadius, 16, 128, "%d blocks");
            if (showPlaced) {
                int counts[TREE_SPECIES_COUNT] = {}, byAge[AGE_COUNT] = {};
                for (const PlacedTree& p : placed) {
                    ++counts[p.key.species];
                    ++byAge[p.key.age < AGE_COUNT ? p.key.age : AGE_ADULT];
                }
                ImGui::Text("%d placed: %d saplings, %d young, %d adult, %d large", (int)placed.size(),
                            byAge[AGE_SAPLING], byAge[AGE_YOUNG], byAge[AGE_ADULT], byAge[AGE_LARGE]);
                for (int i = 0; i < TREE_SPECIES_COUNT; ++i) {
                    if (i % 4) ImGui::SameLine();
                    ImGui::TextDisabled("%s %d", treeSpecies(i).name, counts[i]);
                }
            }
            if (probeValid) {
                ImGui::Text("Crosshair: temp %.2f  moist %.2f  forest %.2f  y %d", probe.temperature, probe.moisture,
                            probe.forest, probe.groundY);
                float best = 1e-3f;
                for (int i = 0; i < TREE_SPECIES_COUNT; ++i) best = std::max(best, treeSuitability(i, probe));
                for (int i = 0; i < TREE_SPECIES_COUNT; ++i) {
                    float v = treeSuitability(i, probe);
                    char label[32];
                    std::snprintf(label, sizeof(label), "%.2f", v);
                    ImGui::ProgressBar(v / best, {120, 0}, label);
                    ImGui::SameLine();
                    ImGui::TextUnformatted(treeSpecies(i).name);
                }
            } else {
                ImGui::TextDisabled("Aim at the ground to read the biome.");
            }
        }
        ImGui::End();
    }

private:
    static void line(std::vector<LineVertex>& out, const Vec3& a, const Vec3& b, const float c[3]) {
        out.push_back({{a.x, a.y, a.z}, {c[0], c[1], c[2], 1}});
        out.push_back({{b.x, b.y, b.z}, {c[0], c[1], c[2], 1}});
    }

    static void ring(std::vector<LineVertex>& out, const Vec3& c, const Vec3& u, const Vec3& v, float ru, float rv,
                     int sides, const float col[3]) {
        const float step = 6.28318530718f / (float)sides;
        Vec3 prev = c + u * ru;
        for (int i = 1; i <= sides; ++i) {
            float a = step * (float)i;
            Vec3 p = c + u * (std::cos(a) * ru) + v * (std::sin(a) * rv);
            line(out, prev, p, col);
            prev = p;
        }
    }

    static void addTree(const TreeSkeleton& t, std::vector<LineVertex>& out, bool showRadii, bool showClumps,
                        bool showBounds) {
        static const float kTrunk[3] = {0.62f, 0.40f, 0.20f}, kLimb[3] = {0.90f, 0.58f, 0.25f},
                           kTwig[3] = {0.98f, 0.88f, 0.42f},
                           kBounds[3] = {0.5f, 0.6f, 0.9f};
        for (const TreeSegment& s : t.segments) {
            const float* col = s.kind == SEG_TRUNK ? kTrunk
                             : s.kind == SEG_LIMB  ? kLimb
                             : kTwig;
            for (uint32_t i = 1; i < s.nodeCount; ++i) line(out, t.node(s, i - 1).p, t.node(s, i).p, col);
            if (!showRadii || s.kind == SEG_TWIG) continue;
            for (uint32_t i = 0; i < s.nodeCount; ++i) {
                uint32_t a = std::min(i, s.nodeCount - 2);
                Vec3 d = normalize(t.node(s, a + 1).p - t.node(s, a).p);
                Vec3 u = normalize(cross(d, std::fabs(d.y) < 0.9f ? Vec3(0, 1, 0) : Vec3(1, 0, 0)));
                Vec3 v = cross(d, u);
                float r = t.node(s, i).r;
                ring(out, t.node(s, i).p, u, v, r, r, 10, col);
            }
        }
        if (showClumps) {
            float m = std::max(t.leafTint[0], std::max(t.leafTint[1], t.leafTint[2]));
            float k = m > 1e-3f ? 1.0f / m : 1.0f;
            float col[3] = {t.leafTint[0] * k, t.leafTint[1] * k, t.leafTint[2] * k};
            for (const TreeClump& c : t.clumps) {
                ring(out, c.center, Vec3(1, 0, 0), Vec3(0, 0, 1), c.radii.x, c.radii.z, 20, col);
                ring(out, c.center, Vec3(1, 0, 0), Vec3(0, 1, 0), c.radii.x, c.radii.y, 20, col);
                ring(out, c.center, Vec3(0, 0, 1), Vec3(0, 1, 0), c.radii.z, c.radii.y, 20, col);
            }
        }
        if (showBounds) {
            const Vec3& a = t.boundsMin;
            const Vec3& b = t.boundsMax;
            Vec3 p[8] = {{a.x, a.y, a.z}, {b.x, a.y, a.z}, {b.x, a.y, b.z}, {a.x, a.y, b.z},
                         {a.x, b.y, a.z}, {b.x, b.y, a.z}, {b.x, b.y, b.z}, {a.x, b.y, b.z}};
            for (int i = 0; i < 4; ++i) {
                line(out, p[i], p[(i + 1) % 4], kBounds);
                line(out, p[i + 4], p[(i + 1) % 4 + 4], kBounds);
                line(out, p[i], p[i + 4], kBounds);
            }
        }
    }
};
