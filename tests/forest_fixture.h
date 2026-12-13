#pragma once
#include "sdf_world.h"
#include "trees/forest_library.h"
#include <fstream>
#include <stdexcept>

inline void checkForestEdits(const TreePrefabs::Library& catalog, SDFLandscape& land) {
    land.terrain.trees.prefabs = &catalog;
    land.state.treeLayout = TreeLayout::PrefabsV1;
    for (int cz = -22; cz < -12; ++cz)
        for (int cx = -3; cx < 4; ++cx) {
            auto* chunk = land.terrain.generate(cx, cz);
            for (const auto& key : chunk->prefabTrees) {
                if ((key.x >> 4) == cx && (key.z >> 4) == cz) continue;
                const auto& bake = catalog[TreePrefabs::slot(key)];
                for (auto cell : bake.cells) {
                    if (cell.material != TREE_WOOD) continue;
                    auto p = TreePrefabs::placedCell(key.x, key.y, key.z, TreePrefabs::turns(key), cell);
                    if ((p.x >> 4) != cx || (p.z >> 4) != cz || land.terrain.getBlock(p.x, p.y, p.z) != cell.material)
                        continue;
                    // Start within this voxel so the game ray deterministically samples the seam cell.
                    auto hit = land.pick({p.x + .5f, p.y + .5f, p.z + .5f}, {0, 1, 0}, .25f, false);
                    auto owner = land.pointedTree(hit);
                    if (!owner || !(*owner == key)) continue;
                    const auto instance = *owner;
                    // Keep only the far-side chunk. Its references, mining and persistence must stand alone.
                    for (auto it = land.terrain.chunks.begin(); it != land.terrain.chunks.end();)
                        if (it->second.get() != chunk)
                            it = land.terrain.chunks.erase(it);
                        else
                            ++it;
                    auto original = land.state;
                    auto live = land.pointedTree(hit);
                    if (!live || !(*live == instance)) throw std::runtime_error("Inspector lost the unloaded root");
                    auto occluder = hit;
                    occluder.primId = 7;
                    if (land.pointedTree(occluder) || land.pointedTree({}))
                        throw std::runtime_error("Inspector selected a tree through an unrelated hit");
                    auto verifyMined = [&](const SDFState& state, bool inferred) {
                        const auto rows = state.minedBlocksFor(instance);
                        if (rows.size() != 1 || rows[0].x != p.x || rows[0].y != p.y || rows[0].z != p.z ||
                            rows[0].minedTree->material != cell.material || rows[0].minedTree->inferred != inferred)
                            throw std::runtime_error("Inspector lost the original block or its owner");
                        auto other = instance;
                        other.x += CHUNK_SIZE;
                        if (!state.minedBlocksFor(other).empty())
                            throw std::runtime_error("Two instances sharing a variant also share mined blocks");
                    };
                    land.mineBlock(hit);
                    verifyMined(land.state, false);
                    if (land.pointedTree(hit)) throw std::runtime_error("Inspector selected a removed block");
                    if(!land.legacyEditsTouchTrees(land.state))
                        throw std::runtime_error("Legacy save compatibility check missed a modified tree");
                    if (!land.prefabCellHidden(p.x, p.y, p.z, cell.material) ||
                        land.terrain.getBlock(p.x, p.y, p.z) != AIR)
                        throw std::runtime_error("Mining did not cut the prefab across a chunk boundary");
                    auto remaining = bake.cells;
                    remaining.erase(
                        std::remove_if(remaining.begin(), remaining.end(),
                                       [&](const auto& c) { return c.x == cell.x && c.y == cell.y && c.z == cell.z; }),
                        remaining.end());
                    const auto edited = TreePrefabs::remesh(bake, remaining);
                    if (edited.cells.size() + 1 != bake.cells.size() || edited.nearIndices == bake.nearIndices)
                        throw std::runtime_error("Mining did not change the private placement mesh");
                    const auto file = std::filesystem::temp_directory_path() / "minecraft_sdf_prefab_forest_test.sdf";
                    SDFState saved;
                    if (!saveSDFState(land.state, file) || !loadSDFState(saved, file) ||
                        saved.treeLayout != TreeLayout::PrefabsV1)
                        throw std::runtime_error("Prefab layout did not survive save/load");
                    verifyMined(saved, false);
                    land.setVoxelEdit(p.x, p.y, p.z, PLANKS);
                    verifyMined(land.state, false);
                    {
                        std::ofstream legacy(file);
                        legacy << "MINECRAFTSDF 3\nTREE_LAYOUT 3\nPRIMS 0\nPAINT 0\nVOXELS 1\n"
                               << p.x << ' ' << p.y << ' ' << p.z << " 0 0\n";
                    }
                    SDFState oldSave;
                    if (!loadSDFState(oldSave, file)) throw std::runtime_error("Cannot load v3 forest edit");
                    land.setState(std::move(oldSave));
                    verifyMined(land.state, true);
                    std::filesystem::remove(file);
                    land.setState(original);
                    if (!land.state.minedBlocksFor(instance).empty())
                        throw std::runtime_error("Undo retained Inspector mining history");
                    if (land.prefabCellHidden(p.x, p.y, p.z, cell.material) ||
                        land.terrain.getBlock(p.x, p.y, p.z) != cell.material)
                        throw std::runtime_error("Undo did not restore the original prefab cell");
                    auto cut=makeDefaultSDF(SDF_SPHERE,{p.x+.5f,p.y+.5f,p.z+.5f},STONE,SDF_SUBTRACT);
                    cut.id=1;
                    land.updatePrimitive(cut);
                    if(!land.prefabCellHidden(p.x,p.y,p.z,cell.material))
                        throw std::runtime_error("SDF cutter did not clip the prefab placement");
                    if (!land.state.minedBlocksFor(instance).empty())
                        throw std::runtime_error("Inspector counted an SDF cut as mining");
                    land.removePrimitive(cut.id);
                    if(land.prefabCellHidden(p.x,p.y,p.z,cell.material))
                        throw std::runtime_error("Removing the SDF cutter left a hole in the prefab");
                    land.terrain.chunks.clear();
                    land.setState(saved);
                    verifyMined(land.state, false);
                    auto* regenerated = land.terrain.generate(cx, cz);
                    land.prepareTerrainChunk(*regenerated);
                    if (land.terrain.getBlock(p.x, p.y, p.z) != AIR || regenerated->prefabTrees.empty())
                        throw std::runtime_error("Reloading just the neighbouring chunk lost the saved mining edit");
                    bool foundCanopy = false;
                    for (auto leaf : bake.cells) {
                        if (leaf.material != TREE_LEAF) continue;
                        auto pos = TreePrefabs::placedCell(instance.x, instance.y, instance.z,
                                                          TreePrefabs::turns(instance), leaf);
                        // Look down onto the crown from above, just as the world Inspector does.
                        auto target = land.pick({pos.x + .5f, float(CHUNK_HEIGHT), pos.z + .5f}, {0, -1, 0},
                                                float(CHUNK_HEIGHT), false);
                        auto tree = land.pointedTree(target);
                        if (target.material != TREE_LEAF || !tree || !(*tree == instance)) continue;
                        if (land.state.minedBlocksFor(*tree).size() != 1)
                            throw std::runtime_error("Pointing at the canopy lost the mined wood");
                        land.mineBlock(target);
                        const auto rows = land.state.minedBlocksFor(*tree);
                        if (rows.size() != 2 || rows.back().minedTree->material != TREE_LEAF)
                            throw std::runtime_error("Mining a leaf lost the earlier wood record");
                        foundCanopy = true;
                        break;
                    }
                    if (!foundCanopy) throw std::runtime_error("Could not inspect this tree through its canopy");
                    std::fprintf(stderr, "PASS cross-chunk prefab mining, undo and save/reload with the planting site unloaded\n");
                    return;
                }
            }
        }
    throw std::runtime_error("No seam-crossing prefab found");
}
