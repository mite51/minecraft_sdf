#pragma once

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_vulkan.h"
#include "renderer.h"
#include "sdf_editor.h"
#include "memory_usage.h"
#include "trees/forest_library.h"

#include <cmath>
#include <filesystem>

inline void styleSDFPalette() {
    auto& style = ImGui::GetStyle();
    style.WindowRounding = 8;
    style.FrameRounding = 4;
    style.WindowPadding = {12, 10};
    style.ItemSpacing = {7, 5};
    style.WindowBorderSize = 1;
    style.Colors[ImGuiCol_WindowBg] = {.055f, .075f, .075f, .95f};
    style.Colors[ImGuiCol_Border] = {.26f, .34f, .31f, .8f};
    style.Colors[ImGuiCol_FrameBg] = {.14f, .19f, .18f, 1};
    style.Colors[ImGuiCol_Button] = {.17f, .23f, .21f, 1};
    style.Colors[ImGuiCol_ButtonHovered] = {.22f, .36f, .29f, 1};
    style.Colors[ImGuiCol_Text] = {.93f, .95f, .9f, 1};
#ifdef _WIN32
    const char* font = "C:/Windows/Fonts/segoeui.ttf";
    if (std::filesystem::exists(font))
        ImGui::GetIO().Fonts->AddFontFromFileTTF(font, 15.5f);
#endif
}

enum class PaletteAction { None = 0, GoWorkshop, GoWatchtower, RebuildWithMetrics, ExportOBJ };

struct PaletteContext {
    const char*  gpuName = "GPU";
    float        fps = 60.0f;
    MaterialMode* materialMode = nullptr;
    bool*        wireframe = nullptr;
    float*       fogDistance = nullptr;
    int*         generationDistance = nullptr;
    MemoryUsage  memoryUsage;
    int          loadedChunks = 0;
    const ForestFrame* forest = nullptr;
    SDFPick hit{};
};

inline void drawTreeInspector(const SDFLandscape& land, const SDFPick& hit) {
    if (!ImGui::CollapsingHeader("Tree instance", ImGuiTreeNodeFlags_DefaultOpen)) return;
    const auto key = land.pointedTree(hit);
    if (!key) {
        if (hit.hit && isTreeBlock(hit.material) && !land.terrain.trees.prefabs)
            ImGui::TextDisabled("This tree uses the historical procedural layout.");
        else ImGui::TextDisabled("Aim the crosshair at tree wood or leaves.");
        return;
    }
    const auto& recipe = (*land.terrain.trees.prefabs)[TreePrefabs::slot(*key)].recipe;
    ImGui::Text("Prefab   %s", treeSpecies(recipe.species).name);
    ImGui::Text("Variant   %s #%u   (recipe seed %u)", treeAgeName(recipe.age),
                1u + key->seed % TreePrefabs::variations, recipe.seed);
    ImGui::Text("Root   (%d, %d, %d)   |   Rotation   %d deg", key->x, key->y, key->z, TreePrefabs::turns(*key) * 90);
    ImGui::Text("Target   %s at (%d, %d, %d)", blockInfo(hit.material).name, hit.cellX, hit.cellY, hit.cellZ);
    const auto local = TreePrefabs::localCell(*key, hit.cellX, hit.cellY, hit.cellZ);
    ImGui::TextDisabled("Prefab-local cell   (%d, %d, %d)", local.x, local.y, local.z);

    static std::optional<TreeKey> previous;
    static uint64_t revision = 0;
    static std::vector<VoxelEdit> blocks;
    if (!previous || !(*previous == *key) || revision != land.treeEditRevision) {
        blocks = land.state.minedBlocksFor(*key);
        previous = key;
        revision = land.treeEditRevision;
    }
    ImGui::Text("Mined blocks   %zu", blocks.size());
    if (blocks.empty()) return;
    ImGui::SameLine();
    ImGui::TextDisabled("(world coordinates)");
    const float height = ImGui::GetTextLineHeightWithSpacing() * std::min<size_t>(blocks.size(), 5) + 4;
    ImGui::BeginChild("Mined tree blocks", ImVec2(0, height));
    ImGuiListClipper clipper;
    clipper.Begin(int(blocks.size()));
    while (clipper.Step()) {
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
            const auto& v = blocks[i];
            ImGui::Text("%s   (%d, %d, %d)%s", blockInfo(v.minedTree->material).name,
                        v.x, v.y, v.z, v.minedTree->inferred ? "   (inferred)" : "");
            if (ImGui::IsItemHovered()) {
                const auto cell = TreePrefabs::localCell(*key, v.x, v.y, v.z);
                ImGui::SetTooltip("Prefab-local cell   (%d, %d, %d)%s", cell.x, cell.y, cell.z,
                                  v.minedTree->inferred ? "\nReconstructed from an older save's air edit." : "");
            }
        }
    }
    ImGui::EndChild();
}

inline PaletteAction drawSDFPalette(SDFEditor& e, bool expanded, bool captured, int hoverIdx,
                                    const PaletteContext& ctx) {
    PaletteAction action = PaletteAction::None;
    static const char* modes[] = {"Mine", "Build", "Paint"};
    static const char* covers[] = {"Bare", "Grass", "Snow", "Moss"};
    static const char* shadings[] = {"Procedural", "Classic 16x16", "Baked 512x512", "Generated 512x512", "Feature Overlay"};
    auto& io = ImGui::GetIO();

    ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_AlwaysAutoResize |
                             ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove;
    if (!expanded) flags |= ImGuiWindowFlags_NoScrollbar;

    ImGui::SetNextWindowPos({16, 16});
    if (expanded) {
        ImGui::SetNextWindowSizeConstraints({360.0f, 0.0f}, {440.0f, std::max(260.0f, io.DisplaySize.y - 90.0f)});
    }
    ImGui::Begin("SDF tools", nullptr, flags);

    ImGui::TextColored({.64f, .86f, .71f, 1}, "%s", modes[e.mode]);
    ImGui::SameLine();
    if (e.mode == SDFEditor::Build) {
        const SDFPrimitive* sel = e.selectedPrim();
        int opIdx = sel ? sel->operation : (int)e.op;
        int shIdx = sel ? sel->type : (int)e.shape;
        int matIdx = sel ? sel->material : (int)e.material;
        ImGui::Text(" /  %s %s", kOperationNames[opIdx], kPrimitiveNames[shIdx]);
        ImGui::Text("%s  |  snap %g  |  SDF chunks: %d (%.1f ms)",
                    blockInfo((uint8_t)matIdx).name, e.grid,
                    e.land.totalSDFChunks(), e.land.lastSdfBuildMs());
    } else {
        ImGui::Text(" /  %s", e.mode == SDFEditor::Paint ? covers[(int)e.finish] : blockInfo(e.material).name);
    }

    if (e.dragging) {
        ImGui::Text("Drag  %+.3g blocks", e.displacement);
    }
    if (!e.notice.empty()) {
        ImGui::TextColored({.95f, .85f, .52f, 1}, "%s", e.notice.c_str());
    }

    if (expanded) {
        drawTreeInspector(e.land, ctx.hit);
        ImGui::Separator();
        ImGui::TextDisabled("GPU: %s  |  FPS: %.1f", ctx.gpuName, ctx.fps);
        if (ctx.memoryUsage.available) {
            ImGui::Text("RAM: %.0f MiB  |  Private: %.0f MiB",
                        ctx.memoryUsage.residentMiB, ctx.memoryUsage.privateMiB);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("RAM: resident memory used by this application.\nPrivate: committed private memory, including paged-out data.\nUpdated twice per second. GPU memory is separate.");
        } else {
            ImGui::TextDisabled("RAM: unavailable");
        }
        ImGui::TextDisabled("Loaded chunks: %d", ctx.loadedChunks);
        if(ctx.forest)
            ImGui::Text("Forest: %zu shared tree instances in %zu batches",ctx.forest->transforms.size(),ctx.forest->draws.size());

        if (ctx.materialMode) {
            int sm = (int)(*ctx.materialMode);
            ImGui::SetNextItemWidth(185);
            if (ImGui::Combo("Shading", &sm, shadings, (int)MaterialMode::Count)) {
                *ctx.materialMode = MaterialMode(sm);
            }
        }
        if (ctx.wireframe) {
            ImGui::SameLine();
            ImGui::Checkbox("Wireframe", ctx.wireframe);
        }
        if (ctx.fogDistance) {
            ImGui::SetNextItemWidth(185);
            ImGui::SliderFloat("Fog distance", ctx.fogDistance, 0.5f, 4.0f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("1x is the default. Higher values push fog farther away.\nIncrease Generation distance to load more terrain if its edge becomes visible.");
        }
        if (ctx.generationDistance) {
            ImGui::SetNextItemWidth(185);
            ImGui::SliderInt("Generation distance", ctx.generationDistance, 2, 40, "%d chunks", ImGuiSliderFlags_AlwaysClamp);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Terrain generation and rendering radius (16 blocks per chunk).\nExtra neighboring chunks are generated for seamless meshing.\nLarger distances use more memory and load gradually.");
            ImGui::TextDisabled("Terrain radius: %d blocks", *ctx.generationDistance * CHUNK_SIZE);
        }

        // ---- Building / Painting / Mining Tools ----
        if (ImGui::CollapsingHeader("Build / Paint / Mine Tools", ImGuiTreeNodeFlags_DefaultOpen)) {
            int mode = (int)e.mode;
            ImGui::SetNextItemWidth(170);
            if (ImGui::Combo("Tool", &mode, modes, 3)) {
                e.mode = SDFEditor::Mode(mode);
                e.selected = 0;
            }

            if (e.mode == SDFEditor::Build) {
                int sh = (int)e.shape;
                ImGui::SetNextItemWidth(170);
                if (ImGui::Combo("Next Shape", &sh, kPrimitiveNames, SDF_PRIM_COUNT)) {
                    e.shape = PrimitiveType(sh);
                    e.selected = 0;
                }
                int op = (int)e.op;
                ImGui::SetNextItemWidth(170);
                if (ImGui::Combo("CSG Op", &op, kOperationNames, SDF_OP_COUNT)) {
                    e.op = OperationType(op);
                }
                if (e.op == SDF_UNION_BLEND || e.op == SDF_SUBTRACT_BLEND || e.op == SDF_INTERSECT_BLEND) {
                    ImGui::SetNextItemWidth(170);
                    ImGui::SliderFloat("Blend k", &e.blendFactor, 0.05f, 2.5f, "%.2f");
                }
                const char* snaps[] = {"1 block", "1/4 block", "1/8 block", "0.05 block"};
                int g = (e.grid >= 0.9f) ? 0 : (e.grid >= 0.2f ? 1 : (e.grid >= 0.1f ? 2 : 3));
                ImGui::SetNextItemWidth(170);
                if (ImGui::Combo("Snap", &g, snaps, 4)) {
                    static constexpr float kGrids[] = {1.0f, 0.25f, 0.125f, 0.05f};
                    e.grid = kGrids[g];
                }
            }

            if (e.mode == SDFEditor::Paint) {
                int f = std::max(0, (int)e.finish - 1);
                ImGui::SetNextItemWidth(170);
                if (ImGui::Combo("Topper", &f, covers + 1, 3)) {
                    e.finish = Finish(f + 1);
                }
            } else {
                const char* materials[PLACEABLE_END - DIRT];
                for (int i = DIRT; i < PLACEABLE_END; ++i)
                    materials[i - DIRT] = blockInfo((uint8_t)i).name;
                int mat = std::max(0, (int)e.material - (int)DIRT);
                ImGui::SetNextItemWidth(170);
                if (ImGui::Combo("Material", &mat, materials, PLACEABLE_END - DIRT)) {
                    e.material = (uint8_t)(mat + DIRT);
                    if (SDFPrimitive* sel = e.selectedPrimMutable()) {
                        e.pushUndoSnapshot();
                        SDFPrimitive copy = *sel;
                        copy.material = (int)e.material;
                        e.land.updatePrimitive(copy);
                    }
                }
            }
        }

        // ---- Selected SDF Inspector ----
        if (SDFPrimitive* sel = e.selectedPrimMutable()) {
            if (ImGui::CollapsingHeader("Selected SDF Inspector", ImGuiTreeNodeFlags_DefaultOpen)) {
                ImGui::TextColored({.98f, .75f, .35f, 1}, "SDF #%d (%s)", sel->id, kPrimitiveNames[sel->type]);
                SDFPrimitive edit = *sel;
                bool changed = false;

                ImGui::SetNextItemWidth(170);
                changed |= ImGui::Combo("Op##sel", &edit.operation, kOperationNames, SDF_OP_COUNT);
                ImGui::SetNextItemWidth(170);
                changed |= ImGui::Combo("Shape##sel", &edit.type, kPrimitiveNames, SDF_PRIM_COUNT);

                float pos[3] = {edit.position.x, edit.position.y, edit.position.z};
                ImGui::SetNextItemWidth(220);
                if (ImGui::DragFloat3("Position", pos, 0.05f)) {
                    edit.position = make_float3(pos[0], pos[1], pos[2]);
                    changed = true;
                }

                Vec3 he = primitiveHalfExtents(edit);
                float dims[3] = {he.x, he.y, he.z};
                ImGui::SetNextItemWidth(220);
                if (ImGui::DragFloat3("Half-Size", dims, 0.05f, 0.125f, 16.0f)) {
                    for (int a = 0; a < 3; ++a) {
                        if (std::fabs(dims[a] - (&he.x)[a]) > 1e-4f) {
                            setPrimitiveHalfExtent(edit, a, dims[a]);
                        }
                    }
                    changed = true;
                }

                ImGui::SetNextItemWidth(170);
                changed |= ImGui::SliderFloat("Blend Radius", &edit.blendFactor, 0.0f, 3.0f, "%.2f");
                ImGui::SetNextItemWidth(170);
                changed |= ImGui::SliderFloat("Rounding", &edit.rounding, 0.0f, 0.75f, "%.3f");
                ImGui::SetNextItemWidth(170);
                changed |= ImGui::SliderFloat("Hollow Shell", &edit.annular, 0.0f, 0.75f, "%.3f");

                ImGui::SetNextItemWidth(170);
                changed |= ImGui::Combo("Displacement", &edit.displacement, kDisplacementNames, DISP_COUNT);
                if (edit.displacement != DISP_NONE) {
                    ImGui::SetNextItemWidth(170);
                    changed |= ImGui::SliderFloat("Disp Freq/Rate", &edit.dispParams[0], -3.0f, 6.0f, "%.2f");
                    ImGui::SetNextItemWidth(170);
                    changed |= ImGui::SliderFloat("Disp Amp", &edit.dispParams[1], 0.0f, 0.6f, "%.3f");
                }

                ImGui::SetNextItemWidth(170);
                changed |= ImGui::Combo("Topper##sel", &edit.finish, covers, 4);

                if (changed) {
                    computePrimitiveAABB(edit);
                    e.land.updatePrimitive(edit);
                }

                if (ImGui::Button("Rotate Y")) e.rotateSelected(false);
                ImGui::SameLine();
                if (ImGui::Button("Tilt X")) e.rotateSelected(true);
                ImGui::SameLine();
                if (ImGui::Button("Duplicate")) e.duplicateSelected();
                ImGui::SameLine();
                if (ImGui::Button("Delete")) e.erase();
            }
        }

        // ---- Full SDFRefine Properties & Live Telemetry ----
        if (ImGui::CollapsingHeader("SDFRefine GPU Engine (All Properties)", ImGuiTreeNodeFlags_DefaultOpen)) {
            auto& rp = e.land.refineParams;
            bool dirty = false;

            ImGui::TextDisabled("Method / Stage 1 Base (Live A/B):");
            int bm = (int)rp.baseMode;
            if (ImGui::RadioButton("Surface Nets", &bm, (int)CoarseBaseMode::SurfaceNets)) {
                rp.baseMode = CoarseBaseMode::SurfaceNets; dirty = true;
            }
            ImGui::SameLine();
            if (ImGui::RadioButton("DC QEF", &bm, (int)CoarseBaseMode::DualContouringQEF)) {
                rp.baseMode = CoarseBaseMode::DualContouringQEF; dirty = true;
            }

            ImGui::SetNextItemWidth(185);
            dirty |= ImGui::SliderFloat("Coarse Voxel Size", &rp.coarseCellSize, 0.05f, 1.00f, "%.2f blk", ImGuiSliderFlags_Logarithmic);
            dirty |= ImGui::Checkbox("Manifold Multi-Vertex Cells", &rp.useManifoldCells);
            dirty |= ImGui::Checkbox("FlexiCubes Optimal Diagonal", &rp.useFlexiDiag);

            ImGui::Separator();
            ImGui::TextDisabled("Stage 2: Adaptive Refinement + Ohtake");
            ImGui::SetNextItemWidth(185);
            dirty |= ImGui::SliderInt("Max Rounds (Step)", &rp.maxRounds, 0, 16);
            ImGui::SetNextItemWidth(185);
            dirty |= ImGui::SliderFloat("Error Threshold", &rp.errorThreshold, 0.001f, 0.050f, "%.4f", ImGuiSliderFlags_Logarithmic);
            ImGui::SetNextItemWidth(185);
            dirty |= ImGui::SliderInt("Edge Samples (K)", &rp.edgeSamples, 1, 15);
            ImGui::SetNextItemWidth(185);
            dirty |= ImGui::SliderFloat("Min Edge Length", &rp.minEdgeLength, 0.005f, 0.150f, "%.4f", ImGuiSliderFlags_Logarithmic);
            ImGui::SetNextItemWidth(185);
            dirty |= ImGui::SliderInt("Tri Budget / Chunk", &rp.maxTrisBudget, 1000, 1000000);

            dirty |= ImGui::Checkbox("Centroid Interior Check", &rp.useCentroidCheck);
            ImGui::SameLine();
            dirty |= ImGui::Checkbox("Material Seam Refine", &rp.useMaterialSeams);

            dirty |= ImGui::Checkbox("Ohtake Edge Flips", &rp.useOhtakeFlips);
            ImGui::SameLine();
            dirty |= ImGui::Checkbox("Ohtake Dual-Primal QEF", &rp.useOhtakeQEF);

            ImGui::SetNextItemWidth(185);
            dirty |= ImGui::SliderInt("Flips / Round", &rp.flipsPerRound, 0, 6);
            ImGui::SetNextItemWidth(185);
            dirty |= ImGui::SliderFloat("Smooth Relax", &rp.relaxStrength, 0.0f, 0.6f, "%.3f");

            ImGui::Separator();
            dirty |= ImGui::Checkbox("Stage 3: Flat-Region Collapse", &rp.useFlatCollapse);
            dirty |= ImGui::Checkbox("Stage 3.5: Flexi-GN Polish", &rp.useFlexiAdamPolish);
            if (rp.useFlexiAdamPolish) {
                ImGui::SetNextItemWidth(185);
                dirty |= ImGui::SliderInt("Polish Steps", &rp.polishSteps, 0, 80);
                ImGui::SetNextItemWidth(185);
                dirty |= ImGui::SliderFloat("L_dev Weight", &rp.flexiLambdaDev, 0.0f, 0.05f, "%.4f");
            }
            dirty |= ImGui::Checkbox("Crease-Split Normals", &rp.creaseSplitNormals);
            if (rp.creaseSplitNormals) {
                ImGui::SetNextItemWidth(185);
                dirty |= ImGui::SliderFloat("Crease Angle", &rp.creaseAngleDeg, 10.0f, 80.0f, "%.1f deg");
            }

            if (ImGui::Button("Rebuild Now")) {
                action = PaletteAction::RebuildWithMetrics;
            }
            ImGui::SameLine();
            if (ImGui::Button("Export Chunk OBJ")) {
                action = PaletteAction::ExportOBJ;
            }

            if (dirty) {
                action = PaletteAction::RebuildWithMetrics;
            }

            // Live Mesh Quality Metrics & CUDA Timings (matching SDFRefine panel)
            const auto& m = e.land.engine.lastMetrics();
            const auto& tm = e.land.engine.lastTimings();
            ImGui::Separator();
            ImGui::TextDisabled("Mesh Quality Metrics (Last SDF Chunk):");
            ImGui::Text("  Verts: %d | Tris: %d | Active 8^3 Blocks: %d", m.numVerts, m.numTris, m.activeBlocks);
            ImGui::Text("  Max SDF Error: %.5f | RMS Error: %.5f", m.maxSdfError, m.rmsSdfError);
            ImGui::Text("  Min Angle: %.2f deg | Avg Min: %.2f deg | Slivers(<15): %d",
                        m.minAngleDeg, m.avgMinAngleDeg, m.sliverCount);
            if (m.integrityErrors == 0) {
                ImGui::TextColored({0.25f, 0.92f, 0.42f, 1.0f}, "  Topology Integrity Errors: 0");
            } else {
                ImGui::TextColored({1.0f, 0.25f, 0.25f, 1.0f}, "  Topology Integrity Errors: %d", m.integrityErrors);
            }

            ImGui::TextDisabled("CUDA Timings (Total: %.2f ms | %d rounds):", tm.totalMs, tm.roundsExecuted);
            ImGui::Text("  Scout: %.2f | Coarse: %.2f | Edges: %.2f ms", tm.scoutMs, tm.coarseExtractMs, tm.buildEdgesMs);
            ImGui::Text("  Eval: %.2f | Split: %.2f | Flip: %.2f ms", tm.evalEdgesMs, tm.splitMs, tm.flipMs);
            ImGui::Text("  QEF: %.2f | Polish: %.2f | Export: %.2f ms", tm.ohtakeSnapMs, tm.polishMs, tm.exportMs);
            ImGui::Text("  Ops: %d splits, %d flips, %d collapses", tm.totalSplits, tm.totalFlips, tm.totalCollapses);
        }

        ImGui::Separator();
        if (ImGui::Button("Workshop View")) action = PaletteAction::GoWorkshop;
        ImGui::SameLine();
        if (ImGui::Button("Watchtower View")) action = PaletteAction::GoWatchtower;

        ImGui::Separator();
        if (ImGui::Button("Undo")) e.undo(false);
        ImGui::SameLine();
        if (ImGui::Button("Redo")) e.undo(true);
        ImGui::SameLine();
        if (ImGui::Button("Save"))
            e.notice = saveSDFState(e.land.state, e.file) ? "Saved world.sdf" : "Save failed";
        ImGui::SameLine();
        if (ImGui::Button("Load"))
            e.notice = e.restore() ? "Loaded world.sdf" : "Load failed";

        ImGui::Separator();
        ImGui::TextDisabled("WASD fly | Space/Shift up/down | Ctrl fast | Q shape | C CSG | G snap");
        ImGui::TextDisabled("I / ` Inspector | O Overlook | T Shading | F Wireframe | Ctrl+S Save");
    }
    ImGui::End();

    ImGui::SetNextWindowPos({18, io.DisplaySize.y - 18}, ImGuiCond_Always, {0, 1});
    ImGui::Begin("Controls", nullptr,
                 ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                 ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoNav |
                 ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoInputs);
    const char* hint =
        !captured ? "Click world to resume (or press I / ` to close Inspector)"
                  : (e.mode == SDFEditor::Paint
                         ? "Left paint finish  /  Right clear"
                         : (e.mode == SDFEditor::Mine
                                ? "Left mine block  /  Right place block"
                                : (e.dragging
                                       ? "Release to commit  /  Esc cancel"
                                       : (hoverIdx >= 0
                                              ? "Drag handle to resize SDF"
                                              : "Left select SDF or cutter  /  Right place SDF"))));
    ImGui::TextUnformatted(hint);
    ImGui::TextDisabled("Tab  Tool    |    I / `  Inspector    |    O  Watchtower    |    T  Shading    |    F  Wireframe    |    Ctrl+S  Save");
    ImGui::End();
    return action;
}
