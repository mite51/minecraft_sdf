#include "sdf_editor.h"
#include "sdf_scenes.h"
#include "sdf_world.h"
#include "sdf/SDFEval.cuh"
#include "terrain_mining_fixture.h"
#include "trees/tree_cache.h"
#include "trees/clump_batch_cache.h"
#include "trees/tree_placement.h"
#include "trees/tree_voxelize.h"
#include "trees/tree_mesher.h"
#include "trees/tree_textures.h"
#include "terrain_mesh.h"
#include <array>
#include <chrono>
#include <map>
#include <set>
#include "noise.h"
#include <algorithm>
#include <tuple>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <vector>

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        return 1; \
    } \
} while (0)

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::puts("=== MineCraftSDF Tests ===");

    try {
        TerrainMiningFixture::checkCpuUndercuts();
        TerrainMiningFixture::checkNaturalUndercut();
        std::puts("  [PASS] Mountain undercut walls in all directions across chunk boundaries");
    } catch(const std::exception& e) {
        std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;
    }

    {
        SDFLandscape land;
        TreeKey key{TREE_OAK, 1, 8, 48, 8, AGE_ADULT};
        size_t nearBatch = 2 * (land.terrain.trees.get(key).clumps.front().seed % 5);
        Mesh mesh;
        mesh.cardRanges = {{0, 6, 0}, {6, 6, -1}};
        Chunk chunk{};
        chunk.mesh = &mesh;
        chunk.treeKeys = {key};
        ClumpBatchCache cache;
        ClumpBatches batches;
        cache.add(chunk, land.terrain.trees);
        Mesh residentTerrain;
        std::vector<DrawItem> view{{&mesh, {}}, {&residentTerrain, {}}};
        Vec3 eye = key.rootPosition();
        auto& draw = cache.update(eye, land, view, batches);
        CHECK(draw[0].selectCards && draw[0].visibleCards[0].first == 6 && batches[nearBatch].visible.size() == 1,
              "A near tree replaces only its own cards");
        CHECK(draw.size()==2 && draw[1].mesh==&residentTerrain && !draw[1].selectCards,
              "Resident terrain without tree ownership passes through the clump cache");
        auto revision = cache.revision;
        cache.update(eye + Vec3(1,0,0), land, {}, batches);
        CHECK(batches[nearBatch].visible.empty() && cache.revision == revision, "Culling keeps instance storage");
        cache.update(eye, land, view, batches);
        CHECK(batches[nearBatch].visible.size() == 1 && cache.revision == revision, "Returning to view reuses instances");
        eye.x += 200;
        cache.update(eye, land, view, batches);
        CHECK(batches[nearBatch+1].visible.size() == 1 && cache.revision == ++revision, "Crossing the LOD boundary repacks");
        land.setVoxelEdit(key.x, key.y, key.z, AIR);
        cache.update(eye, land, view, batches);
        CHECK(!draw[0].selectCards && batches[nearBatch+1].instances.empty() && cache.revision == ++revision,
              "A mined tree immediately returns to chunk geometry");
        land.setState({});
        cache.update(eye, land, view, batches);
        CHECK(draw[0].selectCards && cache.revision == ++revision, "Restoring world state restores the clump");
        cache.remove(&mesh);
        cache.update(eye, land, {}, batches);
        CHECK(batches[nearBatch+1].instances.empty() && cache.revision == ++revision, "Unloading drops resident instances");
    }

    // 0. Tree skeletons: deterministic, well-formed, sized as the species says; cache reuses them.
    {
        auto same = [](const TreeSkeleton& a, const TreeSkeleton& b) {
            if (a.nodes.size() != b.nodes.size() || a.segments.size() != b.segments.size() ||
                a.clumps.size() != b.clumps.size() || a.giant != b.giant || a.age != b.age || a.height != b.height)
                return false;
            for (size_t i = 0; i < a.nodes.size(); ++i)
                if (a.nodes[i].p.x != b.nodes[i].p.x || a.nodes[i].p.y != b.nodes[i].p.y ||
                    a.nodes[i].p.z != b.nodes[i].p.z || a.nodes[i].r != b.nodes[i].r)
                    return false;
            for (size_t i = 0; i < a.clumps.size(); ++i)
                if (a.clumps[i].center.x != b.clumps[i].center.x || a.clumps[i].center.y != b.clumps[i].center.y ||
                    a.clumps[i].radii.x != b.clumps[i].radii.x || a.clumps[i].seed != b.clumps[i].seed)
                    return false;
            return true;
        };
        const Vec3 root(100.5f, 60.0f, -40.5f);
        for (int sp = 0; sp < TREE_SPECIES_COUNT; ++sp) {
            const TreeSpecies& spec = treeSpecies(sp);
            int giants = 0, distinct = 0;
            float prevH = -1;
            for (uint32_t seed = 1; seed <= 200; ++seed) {
                int age = (int)(seed % AGE_COUNT);
                TreeSkeleton a = buildTreeSkeleton(sp, seed, root, age);
                TreeSkeleton b = buildTreeSkeleton(sp, seed, root, age);
                CHECK(same(a, b), "Tree skeleton must be deterministic for (species, seed, root)");
                CHECK(!a.segments.empty() && a.segments[0].parent == -1, "Segment 0 must be the trunk");
                CHECK(!a.clumps.empty(), "Every tree needs foliage");
                int trunkPieces = 0;
                for (size_t i = 0; i < a.segments.size(); ++i) {
                    const TreeSegment& s = a.segments[i];
                    CHECK(s.kind == SEG_TRUNK || s.kind == SEG_LIMB || s.kind == SEG_TWIG,
                          "Every species grows only trunk, limbs and twigs");
                    CHECK(s.nodeCount >= 2, "Segments are polylines of at least 2 nodes");
                    CHECK(s.parent < (int)i, "Parents must come before children");
                    CHECK(s.level <= 2, "Tree branches may fork only once after leaving the trunk");
                    if (s.kind == SEG_TRUNK) trunkPieces += s.nodeCount - 1;
                    for (uint32_t n = 0; n < s.nodeCount; ++n) {
                        bool pointed = (s.level > 0 || sp == TREE_OAK) && n + 1 == s.nodeCount && !s.square;
                        CHECK((pointed ? a.node(s, n).r == 0.0f : a.node(s, n).r > 0.0f) &&
                              std::isfinite(a.node(s, n).p.y), "Only natural tips taper to zero radius");
                    }
                }
                if (sp == TREE_OAK) CHECK(trunkPieces >= 2 && trunkPieces <= 4, "Oak trunk needs two to four pieces");
                if (sp == TREE_PINE || sp == TREE_SPRUCE) {
                    const int tipY = floorToInt(a.root.y + a.height);
                    bool topNeedles = false, overTop = false;
                    forEachTreeLeaf(a, floorToInt(a.boundsMin.x), tipY - 2, floorToInt(a.boundsMin.z),
                                    floorToInt(a.boundsMax.x), tipY, floorToInt(a.boundsMax.z),
                                    [&](int, int, int) { topNeedles = true; });
                    forEachTreeLeaf(a, floorToInt(a.boundsMin.x), tipY + 2, floorToInt(a.boundsMin.z),
                                    floorToInt(a.boundsMax.x), tipY + 6, floorToInt(a.boundsMax.z),
                                    [&](int, int, int) { overTop = true; });
                    CHECK(topNeedles, "Conifers need foliage up to the trunk tip at every growth stage");
                    CHECK(!overTop, "Conifer foliage must not rise past the leader tip");
                    for (const auto& limb : a.segments)
                        if (limb.level == 1)
                            CHECK(a.node(limb, 0).p.y >= a.root.y + 0.5f * a.height,
                                  "Conifer branches should start in the upper half of the tree");
                }
                const TreeRange& hr = a.giant ? spec.largeHeight : spec.height;
                if (a.age >= AGE_ADULT) CHECK(a.height >= hr.lo && a.height <= hr.hi, "Height must come from the species range");
                else CHECK(a.height < hr.hi * 0.7f, "Saplings and young trees must be smaller than adults");
                CHECK(a.giant == (a.age == AGE_LARGE), "Large trees, and only they, get the 2x2 trunk");
                if (a.giant) {
                    const TreeSegment& t0 = a.segments[0];
                    CHECK(t0.square && a.node(t0, 0).p.x == root.x + 0.5f && a.node(t0, 0).p.z == root.z + 0.5f,
                          "A large trunk stands square on the root block's corner");
                    for (uint32_t n = 0; n < t0.nodeCount; ++n)
                        CHECK(a.node(t0, n).r >= 0.75f && a.node(t0, n).p.x == a.node(t0, 0).p.x,
                              "Square trunks are vertical and fill 2x2");
                }
                CHECK(a.boundsMax.y >= root.y + 0.5f * a.height, "Canopy should reach most of the tree's height");
                CHECK(a.boundsMax.y <= root.y + 1.6f * a.height + 3.0f, "Canopy must not overshoot the tree's height wildly");
                giants += a.giant;
                distinct += (a.height != prevH);
                prevH = a.height;
            }
            CHECK(distinct > 150, "Different seeds should give different trees");
            if (spec.largeChance == 0.0f) CHECK(giants == 0, "Species without large trees must never grow one");
            std::printf("  %-6s ok: 200 seeds, %d large\n", spec.name, giants);
        }
        TreeSkeleton largeOak = buildTreeSkeleton(TREE_OAK, 7, root, AGE_LARGE);
        CHECK(largeOak.giant && largeOak.baseRadius >= 0.9f && largeOak.height >= 20.0f, "A large oak must be a 2x2-trunk tree");

        TreeCache cache(8);
        TreeKey k{TREE_BIRCH, 42, 10, 64, -3};
        const TreeSkeleton& first = cache.get(k);
        CHECK(same(first, buildTreeSkeleton(TREE_BIRCH, 42, k.rootPosition())), "Cache must return the same tree as a direct build");
        cache.get(k);
        CHECK(cache.builds() == 1 && cache.hits() == 1, "Second get must be a cache hit");
        for (uint32_t i = 0; i < 20; ++i) cache.get(TreeKey{TREE_OAK, i, 0, 60, 0});
        CHECK(cache.size() <= 8, "Cache must evict down to its capacity");
        std::puts("  [PASS] Tree skeletons: deterministic, well-formed, cached");
    }

    // 0b. Tree placement: seamless across areas, species in their altitude bands,
    //     spacing respected, density close to the old generator, bushes outside crowns.
    {
        TreeCache cache;
        auto sorted = [](std::vector<PlacedTree> v) {
            std::sort(v.begin(), v.end(), [](const PlacedTree& a, const PlacedTree& b) {
                return std::tie(a.key.x, a.key.z, a.key.species) < std::tie(b.key.x, b.key.z, b.key.species);
            });
            return v;
        };
        // Seams: one 64x64 query must equal four 32x32 queries.
        std::vector<PlacedTree> whole, parts;
        placeTrees(0, -320, 64, -256, true, cache, whole);
        for (int qz = 0; qz < 2; ++qz)
            for (int qx = 0; qx < 2; ++qx)
                placeTrees(qx * 32, -320 + qz * 32, qx * 32 + 32, -288 + qz * 32, true, cache, parts);
        whole = sorted(whole);
        parts = sorted(parts);
        CHECK(whole.size() == parts.size(), "Placement must not depend on query area (count)");
        for (size_t i = 0; i < whole.size(); ++i)
            CHECK(whole[i].key == parts[i].key, "Placement must not depend on query area (trees)");

        // Large area statistics.
        const int X0 = -512, Z0 = -768, X1 = 512, Z1 = 256;
        std::vector<PlacedTree> all;
        placeTrees(X0, Z0, X1, Z1, true, cache, all);
        int counts[TREE_SPECIES_COUNT] = {}, trees = 0, ages[AGE_COUNT] = {};
        std::vector<const PlacedTree*> treeList;
        for (const PlacedTree& p : all) {
            const TreeSpecies& sp = treeSpecies(p.key.species);
            ++counts[p.key.species];
            if (treeSpecies(p.key.species).form != TreeForm::Bush) ++ages[p.key.age];
            CHECK((float)p.key.y >= sp.altitude.lo - 3.0f && (float)p.key.y <= sp.altitude.hi + 3.0f,
                  "Trees must grow inside their species' altitude band");
            CHECK(grassTopY(p.key.x, p.key.z, true) + 1 == p.key.y, "Trees must stand on grass");
            if (sp.form != TreeForm::Bush) {
                ++trees;
                treeList.push_back(&p);
            }
        }
        // Spacing between surviving trees (bucketed to stay fast).
        std::unordered_map<uint64_t, std::vector<const PlacedTree*>> grid;
        auto cellOf = [](int v) { return (int)std::floor((float)v / 16.0f); };
        for (const PlacedTree* p : treeList) grid[chunkKey(cellOf(p->key.x), cellOf(p->key.z))].push_back(p);
        for (const PlacedTree* p : treeList) {
            // Stands pack trees up to 15% tighter than the base spacing.
            float sa = 0.85f * treeSpacing(p->key.species, p->key.age);
            for (int dz = -1; dz <= 1; ++dz)
                for (int dx = -1; dx <= 1; ++dx) {
                    auto it = grid.find(chunkKey(cellOf(p->key.x) + dx, cellOf(p->key.z) + dz));
                    if (it == grid.end()) continue;
                    for (const PlacedTree* o : it->second) {
                        if (o == p) continue;
                        float sb = 0.85f * treeSpacing(o->key.species, o->key.age);
                        float need = std::max(sa, sb);
                        float ddx = (float)(o->key.x - p->key.x), ddz = (float)(o->key.z - p->key.z);
                        CHECK(ddx * ddx + ddz * ddz >= need * need - 1e-3f, "Trees must respect species spacing");
                    }
                }
        }
        // Forests and plains: count trees per 32x32 cell. Plenty of cells are
        // open (at most a lone tree), forest cells are dense, and large trees
        // sit in the dense cells while saplings and young trees favour thinner ones.
        const int CW = (X1 - X0) / 32, CH = (Z1 - Z0) / 32;
        std::vector<int> perCell((size_t)CW * CH, 0), grassCell((size_t)CW * CH, 0);
        for (const PlacedTree* p : treeList) ++perCell[(size_t)((p->key.z - Z0) / 32) * CW + (p->key.x - X0) / 32];
        int open = 0, dense = 0, land = 0;
        for (int cz = 0; cz < CH; ++cz)
            for (int cx = 0; cx < CW; ++cx) {
                if (grassTopY(X0 + cx * 32 + 16, Z0 + cz * 32 + 16, true) < 0) continue; // water, rock, snow
                ++land;
                int n = perCell[(size_t)cz * CW + cx];
                open += n <= 1;
                dense += n >= 14;
            }
        double largeDensity = 0, youngDensity = 0;
        int largeN = 0, youngN = 0;
        for (const PlacedTree* p : treeList) {
            int n = perCell[(size_t)((p->key.z - Z0) / 32) * CW + (p->key.x - X0) / 32];
            if (p->key.age == AGE_LARGE) { largeDensity += n; ++largeN; }
            if (p->key.age <= AGE_YOUNG) { youngDensity += n; ++youngN; }
        }
        largeDensity /= std::max(1, largeN);
        youngDensity /= std::max(1, youngN);
        std::printf("  Placement over 1024x1024: %d trees, %d bushes; 32x32 land cells: %d, open %d (%.0f%%), dense %d (%.0f%%)\n",
                    trees, counts[TREE_BUSH], land, open, 100.0 * open / std::max(1, land), dense,
                    100.0 * dense / std::max(1, land));
        for (int i = 0; i < TREE_SPECIES_COUNT; ++i) std::printf("    %-6s %d\n", treeSpecies(i).name, counts[i]);
        std::printf("    by age: %d sapling, %d young, %d adult, %d large; trees per cell around large %.1f, around young %.1f\n",
                    ages[0], ages[1], ages[2], ages[3], largeDensity, youngDensity);
        CHECK(ages[AGE_SAPLING] > 0 && ages[AGE_YOUNG] > 0 && ages[AGE_ADULT] > 0 && ages[AGE_LARGE] > 0,
              "Every age should appear");
        CHECK(open > land / 4, "At least a quarter of the land should be open plains");
        CHECK(dense > land / 8, "Forests should be dense");
        CHECK(largeDensity > youngDensity, "Large trees grow deep in stands; young trees and saplings toward the edges");
        for (int i = 0; i < TREE_SPECIES_COUNT; ++i) CHECK(counts[i] > 0, "Every species should appear somewhere");
        std::puts("  [PASS] Tree placement: seamless, banded, spaced, forests and plains");
    }

    // 0c. Tree voxelization: every tree's wood is one face-connected piece that
    //     touches its root; leaves exist; chunks agree whatever order they generate in.
    {
        for (int sp = 0; sp < TREE_SPECIES_COUNT; ++sp) {
            for (uint32_t seed = 1; seed <= 60; ++seed) {
                TreeSkeleton t = buildTreeSkeleton(sp, seed, Vec3(0.5f, 40.0f, 0.5f), (int)(seed % AGE_COUNT));
                std::set<std::tuple<int, int, int>> wood;
                int leaves = 0;
                forEachTreeVoxel(t, -64, 0, -64, 64, CHUNK_HEIGHT - 1, 64, [&](int x, int y, int z, bool w) {
                    if (w) wood.insert({x, y, z});
                    else ++leaves;
                });
                CHECK(leaves > 0, "Every tree must produce leaf voxels");
                if (treeSpecies(sp).form == TreeForm::Bush) {
                    CHECK(wood.empty(), "Bushes are all leaves (stems are visual only)");
                    continue;
                }
                CHECK(wood.count({0, 40, 0}), "Trunk must occupy the root voxel");
                // Flood fill from the root voxel through wood only.
                std::set<std::tuple<int, int, int>> seen{{0, 40, 0}};
                std::vector<std::tuple<int, int, int>> stack{{0, 40, 0}};
                static const int nb[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
                while (!stack.empty()) {
                    auto [x, y, z] = stack.back();
                    stack.pop_back();
                    for (auto& d : nb) {
                        std::tuple<int, int, int> n{x + d[0], y + d[1], z + d[2]};
                        if (wood.count(n) && seen.insert(n).second) stack.push_back(n);
                    }
                }
                if (seen.size() != wood.size())
                    std::printf("    %s seed %u: %zu of %zu wood voxels connected\n", treeSpecies(sp).name, seed,
                                seen.size(), wood.size());
                CHECK(seen.size() == wood.size(), "Tree wood voxels must be one face-connected piece");
            }
        }

        // Generation order must not matter: chunk (1,-19) alone vs. after its neighbours.
        World a, b;
        a.generate(1, -19);
        for (int dz = -1; dz <= 1; ++dz)
            for (int dx = -1; dx <= 1; ++dx) b.generate(1 + dx, -19 + dz);
        CHECK(a.find(1, -19)->blocks == b.find(1, -19)->blocks, "Chunk contents must not depend on generation order");

        // Compare against the legacy trees over a 6x6 chunk forest patch south of spawn.
        // mode 0 = species trees, 1 = legacy trees, 2 = terrain only (trees stripped)
        auto measure = [&](int mode, int& woodN, int& leafN, size_t& tris, int& oldBlocks, double& genMs) {
            World w;
            w.settings.legacyTrees = mode == 1;
            auto t0 = std::chrono::steady_clock::now();
            for (int cz = -12; cz <= -5; ++cz)
                for (int cx = -3; cx <= 4; ++cx) w.generate(cx, cz);
            genMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 64.0;
            if (mode == 2)
                for (auto& kv : w.chunks) {
                    for (uint8_t& blk : kv.second->blocks)
                        if (isWoodBlock(blk) || isLeafBlock(blk)) blk = AIR;
                    kv.second->treeKeys.clear();
                }
            woodN = leafN = oldBlocks = 0;
            tris = 0;
            std::vector<Vertex> v;
            std::vector<uint32_t> idx;
            for (int cz = -11; cz <= -6; ++cz)
                for (int cx = -2; cx <= 3; ++cx) {
                    const Chunk& c = *w.find(cx, cz);
                    for (uint8_t blk : c.blocks) {
                        woodN += blk == TREE_WOOD;
                        leafN += blk == TREE_LEAF;
                        oldBlocks += blk == LOG || blk == LEAVES;
                    }
                    v.clear();
                    idx.clear();
                    TerrainMesh::meshChunk(w, c, v, idx);
                    tris += idx.size() / 3;
                }
        };
        int nw, nl, nOld, lw, ll, lOld, tw, tl, tOld;
        size_t nTris, lTris, tTris;
        double nMs, lMs, tMs;
        measure(0, nw, nl, nTris, nOld, nMs);
        measure(1, lw, ll, lTris, lOld, lMs);
        measure(2, tw, tl, tTris, tOld, tMs);
        std::printf("  6x6 chunks: species trees %d wood + %d leaf voxels, %zu tris, gen %.2f ms/chunk\n", nw, nl, nTris, nMs);
        std::printf("              legacy trees  %d log/leaves blocks,      %zu tris, gen %.2f ms/chunk  (tris x%.2f)\n",
                    lOld, lTris, lMs, (double)nTris / (double)std::max<size_t>(1, lTris));
        std::printf("              terrain only %zu tris -> tree tris: species %zu vs legacy %zu (x%.2f)\n", tTris,
                    nTris - tTris, lTris - tTris, (double)(nTris - tTris) / (double)std::max<size_t>(1, lTris - tTris));
        CHECK(nOld == 0, "Species trees must not emit legacy LOG/LEAVES blocks");
        CHECK(nw > 0 && nl > 0, "The forest patch should contain generated trees");
        // A large tree's trunk fills exactly the 2x2 columns x..x+1, z..z+1.
        for (int sp : {TREE_OAK, TREE_SPRUCE}) {
            TreeSkeleton t = buildTreeSkeleton(sp, 3, Vec3(0.5f, 40.0f, 0.5f), AGE_LARGE);
            std::set<std::tuple<int, int, int>> wood;
            forEachTreeVoxel(t, -64, 0, -64, 64, CHUNK_HEIGHT - 1, 64, [&](int x, int y, int z, bool w) {
                if (w) wood.insert({x, y, z});
            });
            for (int y = 40; y < 44; ++y) {
                for (int q = 0; q < 4; ++q)
                    CHECK(wood.count({q & 1, y, q >> 1}), "Large trunks fill all four columns");
                for (int dz = -1; dz <= 2; ++dz)
                    for (int dx = -1; dx <= 2; ++dx)
                        if (dx < 0 || dx > 1 || dz < 0 || dz > 1)
                            CHECK(!wood.count({dx, y, dz}), "Large trunks stay inside their 2x2 base");
            }
        }
        std::puts("  [PASS] Tree voxelization: connected wood, order-independent chunks, 2x2 large trunks");
    }

    // 0d. Bark mesher: tubes follow the skeleton, mining a trunk voxel opens a
    //     capped gap, and every vertex is finite.
    {
        World w;
        for (int cz = -12; cz <= -5; ++cz)
            for (int cx = -3; cx <= 4; ++cx) w.generate(cx, cz);
        // A normal (non-giant) broadleaf tree with a tall straight-ish trunk.
        const TreeSkeleton* pick = nullptr;
        TreeKey pickKey;
        for (int cz = -11; cz <= -6 && !pick; ++cz)
            for (int cx = -2; cx <= 3 && !pick; ++cx)
                for (const TreeKey& k : w.find(cx, cz)->treeKeys) {
                    const TreeSkeleton& t = w.trees.get(k);
                    if (t.giant || treeSpecies(t.species).form != TreeForm::Branching || t.height < 8) continue;
                    const TreeSegment& trunk = t.segments[0];
                    if (t.node(trunk, trunk.nodeCount - 1).p.y < t.root.y + 4.5f) continue;
                    pickKey = k;
                    pick = &t;
                    break;
                }
        CHECK(pick, "Forest patch should contain a broadleaf tree to test bark on");
        TreeSkeleton t = *pick; // copy: cache references move as other trees are built

        // Trunk axis voxel 2.5 blocks up.
        const TreeSegment& trunk = t.segments[0];
        float wantY = t.root.y + 2.5f;
        Vec3 axis = t.node(trunk, 0).p;
        for (uint32_t i = 1; i < trunk.nodeCount; ++i) {
            const Vec3& a = t.node(trunk, i - 1).p;
            const Vec3& b = t.node(trunk, i).p;
            if (b.y >= wantY) {
                axis = a + (b - a) * ((wantY - a.y) / std::max(b.y - a.y, 1e-4f));
                break;
            }
        }
        int vx = (int)std::floor(axis.x), vy = (int)std::floor(axis.y), vz = (int)std::floor(axis.z);
        CHECK(w.getBlock(vx, vy, vz) == TREE_WOOD, "Trunk axis voxel should be tree wood");
        Chunk& owner = *w.find(vx >> 4, vz >> 4);

        bool finite = true;
        // Side (bark) surface area: cutting wood out must shrink it.
        auto bark = [&](TreeMeshStats& st, size_t& tris, double& sideArea) {
            std::vector<Vertex> v;
            std::vector<uint32_t> idx;
            emitTreeBark(w, owner, nullptr, v, idx, &st);
            for (const Vertex& vert : v)
                finite &= std::isfinite(vert.pos[0]) && std::isfinite(vert.pos[1]) && std::isfinite(vert.pos[2]);
            tris = idx.size() / 3;
            sideArea = 0;
            for (size_t i = 0; i < idx.size(); i += 3) {
                const Vertex& a = v[idx[i]];
                if (a.layers[1] != FINISH_TREE || a.layers[0] > TREE_TEX_BARK_SMOOTH) continue; // bark sides only
                Vec3 p[3];
                for (int j = 0; j < 3; ++j) p[j] = Vec3(v[idx[i + j]].pos[0], v[idx[i + j]].pos[1], v[idx[i + j]].pos[2]);
                sideArea += 0.5 * length(cross(p[1] - p[0], p[2] - p[0]));
            }
        };
        TreeMeshStats before, after;
        size_t trisBefore, trisAfter;
        double areaBefore, areaAfter;
        bark(before, trisBefore, areaBefore);
        owner.set(vx & 15, vy, vz & 15, AIR);
        bark(after, trisAfter, areaAfter);
        std::printf("  Bark chunk (%d,%d): %u tubes %u caps %u twigs (%zu tris, side area %.1f); cut trunk voxel: %u caps, side area %.1f\n",
                    owner.cx, owner.cz, before.spans, before.caps, before.twigs, trisBefore, areaBefore, after.caps, areaAfter);
        CHECK(finite, "Bark vertices must be finite");
        CHECK(areaAfter < areaBefore - 0.5, "Mining a trunk voxel must remove its bark");
        CHECK(after.caps >= before.caps + 2, "A gap in the trunk must be capped on both sides");
        std::puts("  [PASS] Bark mesher: masked spans, capped cuts, finite geometry");
    }

    // A clump alone is insufficient: wood masking must leave visible needle cards at the tip.
    {
        World w;
        Chunk& chunk = *w.generate(0, 0);
        for (uint32_t seed = 0; seed < 80; ++seed) {
            TreeKey key{TREE_SPRUCE, seed, 8, 40, 8, (uint8_t)(seed % AGE_COUNT)};
            chunk.treeKeys = {key};
            std::fill(chunk.blocks.begin(), chunk.blocks.end(), AIR);
            const auto& tree = w.trees.get(key);
            voxelizeTree(tree, chunk);
            std::vector<Vertex> verts;
            std::vector<uint32_t> indices;
            emitTreeCanopy(w, chunk, nullptr, verts, indices);
            const auto& tuft = tree.clumps.back();
            bool visibleTip = false, overTip = false;
            const float tipY = tuft.center.y + tuft.radii.y; // the tuft tops out at the leader tip
            for (size_t i = 0; i + 3 < verts.size(); i += 4) {
                Vec3 center{};
                for (size_t j = i; j < i + 4; ++j)
                    center += Vec3(verts[j].pos[0], verts[j].pos[1], verts[j].pos[2]) * 0.25f;
                bool nearAxis = std::hypot(center.x - tuft.center.x, center.z - tuft.center.z) < tuft.radii.x;
                if (nearAxis && center.y > tipY - 1.5f) visibleTip = true;
                if (center.y > tipY + 0.6f) overTip = true;
            }
            CHECK(visibleTip, "Voxelized spruce must render needles up to the leader tip");
            CHECK(!overTip, "Spruce needles must not rise past the leader tip");
        }
    }

    // Instanced crowns align with the corresponding prototype-layout trees.
    {
        TreeCache cache;
        cache.useCanopyPrototypes = true;
        for (auto species : {TREE_OAK, TREE_SPRUCE})
            for (uint8_t age = 0; age < AGE_COUNT; ++age)
                for (uint32_t variant = 0; variant < 5; ++variant) {
                    TreeKey key{(uint8_t)species, variant, 22, 48, -17, age};
                    const auto& prototype = cache.prototype(key);
                    TreeKey other = key;
                    other.seed += 5;
                    other.x += 50;
                    CHECK(&cache.prototype(other) == &prototype, "Placements should share a canopy prototype");
                    const auto& placed = cache.get(other);
                    CHECK(placed.clumps.size() == prototype.clumps.size(), "LOD clumps must match near geometry");
                    for (size_t i = 0; i < placed.clumps.size(); ++i)
                        CHECK(length(placed.clumps[i].center - other.rootPosition() - prototype.clumps[i].center) < .001f,
                              "Near and far crowns must align in world space");
                }
    }

    // Mine through the same edit API as the game. Both species must fall back to
    // chunk cards, and no card may remain anchored in the opened leaf voxel.
    for (auto species : {TREE_OAK, TREE_SPRUCE}) {
        SDFLandscape land;
        land.terrain.trees.useCanopyPrototypes = true;
        Chunk& chunk = *land.terrain.generate(0, 0);
        TreeKey key{(uint8_t)species, 3, 8, 72, 8, AGE_ADULT};
        chunk.treeKeys = {key};
        std::fill(chunk.blocks.begin(), chunk.blocks.end(), AIR);
        const auto& tree = land.terrain.trees.get(key);
        voxelizeTree(tree, chunk);
        std::vector<Vertex> v;
        std::vector<uint32_t> idx;
        emitTreeCanopy(land.terrain, chunk, nullptr, v, idx);
        CHECK(v.size() >= 4 && !land.state.hasTreeEdit(tree.boundsMin, tree.boundsMax),
              "Intact crowns should be eligible for instancing");
        auto anchor = [&](size_t i) {
            Vec3 sum;
            for (size_t j = i; j < i+4; ++j) sum += Vec3(v[j].pos[0], v[j].pos[1], v[j].pos[2]);
            sum = sum * .25f;
            return std::array<int,3>{floorToInt(sum.x), floorToInt(sum.y), floorToInt(sum.z)};
        };
        auto cell = anchor(0);
        CHECK(chunk.get(cell[0],cell[1],cell[2]) == TREE_LEAF, "Mine a live leaf voxel");
        size_t before = v.size();
        land.setVoxelEdit(cell[0],cell[1],cell[2],AIR);
        CHECK(land.state.hasTreeEdit(tree.boundsMin, tree.boundsMax), "Mined trees must use the voxel-aware mesh");
        v.clear(); idx.clear();
        emitTreeCanopy(land.terrain, chunk, nullptr, v, idx);
        CHECK(v.size() < before, "Mining should remove fallback cards");
        for (size_t i = 0; i < v.size(); i += 4) CHECK(anchor(i) != cell, "Mined voxel has no card anchors");
        for (unsigned variant = 0; variant < 5; ++variant) {
            v.clear(); idx.clear();
            buildLeafClumpMesh(species == TREE_SPRUCE, variant, v, idx);
            CHECK(!idx.empty() && idx.size() % 18 == 0, "Sparse clump prefix contains complete cards");
            for (auto index : idx) CHECK(index < v.size() && isTreeCardVertex(v[index]), "Clumps use cutout cards");
        }
    }

    // A mined quarter of a giant oak cuts every overlapping piece of its solid wood.
    {
        World w;
        std::vector<PlacedTree> grove;
        // The nearest large oak to the old preview spot (placement moves with the stand maps).
        placeTrees(-232, -531, 280, -19, w.settings.allowRaise, w.trees, grove);
        const TreeKey* key = nullptr;
        for (const auto& p : grove) {
            if (p.key.age != AGE_LARGE || p.key.species != TREE_OAK) continue;
            auto distance = [](const TreeKey& k) { return std::hypot(k.x - 23, k.z + 275); };
            if (!key || distance(p.key) < distance(*key)) key = &p.key;
        }
        CHECK(key, "The area around the preview spot should contain a large oak");
        int x = key->x + 1, y = key->y + 1, z = key->z + 1;
        for (int dz = -1; dz <= 1; ++dz)
            for (int dx = -1; dx <= 1; ++dx) w.generate((x >> 4) + dx, (z >> 4) + dz);
        Chunk& ch = *w.find(x >> 4, z >> 4);
        const TreeSkeleton& oak = w.trees.get(*key);
        std::vector<Vertex> verts;
        std::vector<uint32_t> idx;
        emitLargeTreeWood(w, ch, oak, oak.root.y, nullptr, verts, idx, nullptr);
        CHECK(!idx.empty(), "Expected intact oak bark");
        for (const auto& v : verts) CHECK(v.layers[0] == TREE_TEX_BARK_OAK, "Intact oak has no internal cut faces");
        CHECK(ch.get(x & 15, y, z & 15) == TREE_WOOD, "Test must cut a live quarter");
        ch.set(x & 15, y, z & 15, AIR);
        verts.clear(); idx.clear();
        emitLargeTreeWood(w, ch, oak, oak.root.y, nullptr, verts, idx, nullptr);
        int end = 0, split = 0;
        for (size_t i = 0; i < idx.size(); i += 3) {
            const Vertex& a = verts[idx[i]];
            Vec3 center;
            for (int j = 0; j < 3; ++j) {
                const auto& p = verts[idx[i+j]].pos;
                center += Vec3(p[0] - (x & 15), p[1] - y, p[2] - (z & 15)) * (1.0f/3.0f);
            }
            auto inside = [](float f) { return f > 1e-5f && f < 1-1e-5f; };
            CHECK(!(inside(center.x) && inside(center.y) && inside(center.z)), "Bark or cap left inside mined quarter");
            if (a.layers[0] == TREE_TEX_ENDGRAIN_LIGHT) {
                if (a.normal[1]) ++end;
                else ++split;
            }
        }
        CHECK(end && split, "Mined oak has horizontal end grain and vertical split wood");
        std::printf("  [PASS] Solid oak cut at (%d,%d,%d), %d end-grain and %d split triangles\n", x,y,z,end,split);
    }

    // 0e. Canopy surface: closed across chunk borders, and carving a leaf voxel changes it.
    {
        World w;
        for (int cz = -13; cz <= -4; ++cz)
            for (int cx = -4; cx <= 5; ++cx) w.generate(cx, cz);
        // Unowned leaf blocks still need a closed surface across chunk boundaries.
        for (int x = 14; x <= 17; ++x)
            for (int z = -130; z <= -127; ++z)
                for (int y = 118; y < 121; ++y) w.find(x >> 4, z >> 4)->set(x & 15, y, z & 15, TREE_LEAF);
        struct Tri { Vec3 p[3]; };
        std::vector<Tri> tris;
        CanopyMeshStats total;
        bool canopyMaterialOk = true, canopyTintOk = true;
        size_t cardTris = 0;
        std::set<int> layersSeen;
        for (int cz = -11; cz <= -6; ++cz)
            for (int cx = -2; cx <= 3; ++cx) {
                std::vector<Vertex> v;
                std::vector<uint32_t> idx;
                emitTreeCanopy(w, *w.find(cx, cz), nullptr, v, idx, &total);
                for (const Vertex& vv : v) {
                    bool card = isTreeCardVertex(vv);
                    canopyMaterialOk &= vv.layers[1] == FINISH_TREE &&
                                        (card ? vv.layers[0] < TREE_TEX_COUNT && vv.layers[3] < TREE_CARD_VARIANTS &&
                                                    vv.uv[0] >= 0 && vv.uv[0] <= 1 && vv.uv[1] >= 0 && vv.uv[1] <= 1
                                              : (vv.layers[0] == TREE_TEX_CANOPY_BROADLEAF ||
                                                 vv.layers[0] == TREE_TEX_CANOPY_NEEDLE));
                    canopyTintOk &= vv.blend[1] > 20 && vv.blend[1] < 250;
                    if (card) layersSeen.insert(vv.layers[0]);
                }
                for (size_t i = 0; i < idx.size(); i += 3) {
                    if (isTreeCardVertex(v[idx[i]])) {
                        cardTris += isTreeCardVertex(v[idx[i + 1]]) && isTreeCardVertex(v[idx[i + 2]]) ? 1 : 0;
                        continue; // cards are separate quads, not part of the closed surface
                    }
                    Tri t;
                    for (int j = 0; j < 3; ++j) {
                        const Vertex& vv = v[idx[i + j]];
                        t.p[j] = Vec3(vv.pos[0] + cx * 16.0f, vv.pos[1], vv.pos[2] + cz * 16.0f);
                    }
                    tris.push_back(t);
                }
            }
        // Every edge strictly inside the meshed area must be shared by an even number of triangles.
        auto q = [](const Vec3& p) {
            return std::make_tuple((int)std::lround(p.x * 64), (int)std::lround(p.y * 64), (int)std::lround(p.z * 64));
        };
        std::map<std::pair<std::tuple<int, int, int>, std::tuple<int, int, int>>, int> edgeUse;
        for (const Tri& t : tris)
            for (int e = 0; e < 3; ++e) {
                auto a = q(t.p[e]), b = q(t.p[(e + 1) % 3]);
                if (b < a) std::swap(a, b);
                ++edgeUse[{a, b}];
            }
        const float ax0 = -2 * 16 + 2.0f, ax1 = 4 * 16 - 2.0f, az0 = -11 * 16 + 2.0f, az1 = -5 * 16 - 2.0f;
        int checked = 0, open = 0;
        for (const Tri& t : tris) {
            bool inside = true;
            for (const Vec3& p : t.p) inside &= p.x > ax0 && p.x < ax1 && p.z > az0 && p.z < az1;
            if (!inside) continue;
            for (int e = 0; e < 3; ++e) {
                auto a = q(t.p[e]), b = q(t.p[(e + 1) % 3]);
                if (b < a) std::swap(a, b);
                ++checked;
                if (edgeUse[{a, b}] % 2) ++open;
            }
        }
        std::printf("  Canopy 6x6 chunks: %u verts, %u quads, %u leaf cards; %d interior edges checked, %d open\n",
                    total.vertices, total.quads, total.cards, checked, open);
        CHECK(total.cards > 100 && cardTris == 2 * (size_t)total.cards, "Leaf cards: two all-card triangles each");
        CHECK(total.oakCards > 100, "Oak clumps should contain volumetric leaf sprays");
        CHECK(total.cards - total.oakCards > 100 && layersSeen.size() >= 2, "Other species use distinct foliage sprays");
        CHECK(checked > 100, "Unowned leaf blocks should generate a surface");
        for (const auto& tri : tris) CHECK(tri.p[0].y > 116, "Generated crowns should consist entirely of sprays");
        CHECK(open == 0, "Canopy surface must be closed across chunk borders");
        CHECK(canopyMaterialOk, "Canopy vertices must carry FINISH_TREE and a canopy texture layer");
        CHECK(canopyTintOk, "Canopy vertices must carry a leaf tint");
        CHECK(!layersSeen.empty(), "The patch should contain canopy vertices");

        // Carve the leaf voxel nearest the middle of the patch and remesh its chunk.
        int lx = 0, ly = -1, lz = 0;
        for (int y = 40; y < 110 && ly < 0; ++y)
            for (int z = -120; z < -100 && ly < 0; ++z)
                for (int x = 0; x < 16 && ly < 0; ++x)
                    if (w.getBlock(x, y, z) == TREE_LEAF && w.getBlock(x, y + 1, z) == AIR) { lx = x; ly = y; lz = z; }
        CHECK(ly >= 0, "Should find an exposed leaf voxel to carve");
        Chunk& c = *w.find(lx >> 4, lz >> 4);
        std::vector<Vertex> v0, v1;
        std::vector<uint32_t> i0, i1;
        emitTreeCanopy(w, c, nullptr, v0, i0);
        c.set(lx & 15, ly, lz & 15, AIR);
        emitTreeCanopy(w, c, nullptr, v1, i1);
        CHECK(i0 != i1, "Carving a leaf voxel must change the canopy surface");
        std::puts("  [PASS] Canopy surface: crack-free across chunks, carves with voxels");
    }

    // 1. Unified Terrain + Ordered CSG (carve hillside, then add stone pillar inside the cavity!)
    {
        SDFLandscape land;
        float floorH = std::floor(terrainHeight(16.0f, -300.0f));
        SDFState st;
        // Cut a 4x4x4 cavity into hillside
        SDFPrimitive cut = makeDefaultSDF(SDF_BOX, {16.0f, floorH + 0.5f, -300.0f}, STONE, SDF_SUBTRACT);
        cut.id = 1;
        cut.params[0] = 2.0f; cut.params[1] = 2.0f; cut.params[2] = 2.0f;
        computePrimitiveAABB(cut);
        st.primitives.push_back(cut);

        // Add a solid pillar INSIDE the carved cavity (order-preserving CSG must keep this pillar solid!)
        SDFPrimitive pillar = makeDefaultSDF(SDF_CYLINDER, {16.0f, floorH + 0.5f, -300.0f}, ASHLAR, SDF_UNION);
        pillar.id = 2;
        pillar.params[0] = 1.5f; pillar.params[1] = 0.6f;
        computePrimitiveAABB(pillar);
        st.primitives.push_back(pillar);

        land.setState(std::move(st));

        // Raymarch from inside the carved courtyard toward the pillar inside the carved hillside cavity
        Vec3 rayStart = {16.0f, floorH + 1.0f, -298.2f};
        SDFPick hitPillar = land.pick(rayStart, {0, 0, -1}, 12.0f, false);
        std::printf("  Test1 pick pillar: hit=%d pos=(%.2f,%.2f,%.2f) primId=%d mat=%d\n",
                    (int)hitPillar.hit, hitPillar.position.x, hitPillar.position.y, hitPillar.position.z,
                    hitPillar.primId, (int)hitPillar.material);
        CHECK(hitPillar.hit, "Ray should hit pillar inside carved hillside cavity");
        CHECK(hitPillar.primId == 2, "Pillar inside carved cavity must survive order-preserving CSG");
        CHECK(hitPillar.material == ASHLAR, "Pillar material should be ASHLAR");

        // Raymarch with selectCut=true aiming slightly left of pillar from outside the cutter opening
        SDFPick hitCutter = land.pick({14.8f, floorH + 2.8f, -296.0f}, normalize({0, -0.55f, -1.0f}), 12.0f, true);
        std::printf("  Test1 pick cutter: hit=%d pos=(%.2f,%.2f,%.2f) primId=%d cutterId=%d\n",
                    (int)hitCutter.hit, hitCutter.position.x, hitCutter.position.y, hitCutter.position.z,
                    hitCutter.primId, hitCutter.cutterId);
        CHECK(hitCutter.hit && hitCutter.cutterId == 1, "Build-mode pick should detect subtracted cutter opening");
        std::puts("  [PASS] Order-preserving terrain carving + interior solid + cutter picking");
    }

    // 2. CUDA ChunkSDFEngine GPU Extraction + Adaptive Refinement + Zero Topology Errors + Chunk Clip Bounds
    {
        SDFLandscape land;
        float floorH = std::floor(terrainHeight(16.0f, -300.0f));
        land.setState(createShowcaseScene(floorH));

        // Generate chunks around workshop (x=16, z=-300 => chunks (0,-19) and (1,-19))
        for (int cz = -20; cz <= -18; ++cz)
            for (int cx = -1; cx <= 2; ++cx)
                land.terrain.generate(cx, cz);

        Chunk* c = land.terrain.find(1, -19);
        CHECK(c != nullptr, "Workshop chunk (1,-19) should exist");
        CHECK(land.isSDFChunk(1, -19), "Workshop chunk (1,-19) must be promoted to SDF mode");

        std::vector<Vertex> verts;
        std::vector<uint32_t> indices;
        land.mesh(*c, verts, indices, true);

        const auto& m = land.engine.lastMetrics();
        const auto& tm = land.engine.lastTimings();
        std::printf("  Workshop chunk (1,-19): %zu tris exported (meshTris=%d, verts=%d, activeBlocks=%d), GPU %.2f ms, MaxErr=%.4f blk, RMS=%.4f blk, TopoErr=%d\n",
                    indices.size() / 3, m.numTris, m.numVerts, m.activeBlocks, tm.totalMs, m.maxSdfError, m.rmsSdfError, m.integrityErrors);

        CHECK(m.activeBlocks > 0, "Workshop SDF chunk must have active surface macro-blocks");
        CHECK(m.numTris >= 500, "CUDA SDFRefine must generate >= 500 triangles for workshop chunk");
        CHECK(verts.size() >= 1500, "Workshop SDF chunk should produce non-trivial triangle mesh");
        CHECK(indices.size() % 3 == 0, "Indices must be triangle multiples");
        CHECK(m.integrityErrors == 0, "Adaptive SDF mesh must have 0 topology integrity errors");
        CHECK(m.rmsSdfError < 0.02f, "RMS SDF error must be tight (< 0.02 blocks)");

        // Verify all SDF chunk-local vertices are cleanly clipped to [-0.03, 16.03]
        // (canopy surface vertices of border cells may overhang by up to one 2/3-block grid step;
        // bark tubes belong to the chunk holding their axis voxel, so a trunk may overhang by its radius)
        for (const Vertex& v : verts) {
            bool tree = v.layers[1] == FINISH_TREE;
            bool canopy = tree && v.layers[0] >= TREE_TEX_CANOPY_BROADLEAF;
            bool leafPuff = !tree && v.layers[0] == TEX_LEAVES;
            float margin = isTreeCardVertex(v) ? 2.2f : ((canopy || leafPuff) ? 0.70f : (tree ? 1.4f : 0.03f));
            CHECK(v.pos[0] >= -margin && v.pos[0] <= 16.0f + margin, "Vertex X clipped within chunk seam bounds");
            CHECK(v.pos[2] >= -margin && v.pos[2] <= 16.0f + margin, "Vertex Z clipped within chunk seam bounds");
        }
        auto objPath = (std::filesystem::temp_directory_path() / "minecraftsdf_test_chunk.obj").string();
        CHECK(land.engine.exportLastMeshOBJ(objPath), "exportLastMeshOBJ should succeed");
        std::filesystem::remove(objPath);
        std::puts("  [PASS] CUDA SDFRefine chunk extraction, accuracy, topology integrity, watertight clip, and OBJ export");
    }

    // 3. Stage 3.5 Flexi-GN Polish on Watchtower Chunk
    {
        SDFLandscape land;
        float floorH = std::floor(terrainHeight(16.0f, -300.0f));
        land.setState(createShowcaseScene(floorH));
        land.refineParams.useFlexiAdamPolish = true;
        land.refineParams.polishSteps = 10;

        for (int cz = -22; cz <= -20; ++cz)
            for (int cx = -2; cx <= 0; ++cx)
                land.terrain.generate(cx, cz);

        Chunk* tc = land.terrain.find(-1, -21);
        CHECK(tc != nullptr && land.isSDFChunk(-1, -21), "Watchtower chunk (-1,-21) should be SDF chunk");
        std::vector<Vertex> verts;
        std::vector<uint32_t> indices;
        land.mesh(*tc, verts, indices, true);

        const auto& m = land.engine.lastMetrics();
        const auto& tm = land.engine.lastTimings();
        std::printf("  Watchtower chunk (-1,-21) w/ Polish: %zu tris, GPU %.2f ms (polish %.2f ms), RMS=%.4f, TopoErr=%d\n",
                    indices.size() / 3, tm.totalMs, tm.polishMs, m.rmsSdfError, m.integrityErrors);
        CHECK(verts.size() >= 300, "Watchtower chunk should have geometry");
        CHECK(m.integrityErrors == 0, "Watchtower mesh topology must remain intact after polish");
        std::puts("  [PASS] Watchtower + Stage 3.5 Flexi-GN Polish");
    }

    // 4. Save / Load round-trip
    {
        float floorH = std::floor(terrainHeight(16.0f, -300.0f));
        SDFState orig = createShowcaseScene(floorH);
        orig.terrainPaint[{12, -295}] = Finish::Snow;
        orig.voxelEdits.push_back({10, (int)floorH, -295, AIR});

        auto tmpPath = std::filesystem::temp_directory_path() / "minecraftsdf_test_roundtrip.sdf";
        CHECK(saveSDFState(orig, tmpPath), "saveSDFState must succeed");

        SDFState loaded;
        CHECK(loadSDFState(loaded, tmpPath), "loadSDFState must succeed");
        CHECK(loaded.primitives.size() == orig.primitives.size(), "Primitive count matches after load");
        CHECK(loaded.terrainPaint.size() == orig.terrainPaint.size(), "Terrain paint count matches after load");
        CHECK(loaded.voxelEdits.size() == orig.voxelEdits.size(), "Voxel edit count matches after load");
        std::filesystem::remove(tmpPath);
        std::puts("  [PASS] world.sdf save/load round-trip");
    }

    // 5. Ordinary (non-SDF) CPU Terrain Chunk Mesher + Deep Digging (5 blocks straight down!)
    {
        SDFLandscape land;
        for (int cz = -1; cz <= 1; ++cz)
            for (int cx = -1; cx <= 1; ++cx)
                land.terrain.generate(cx, cz);
        Chunk* c = land.terrain.find(0, 0);
        CHECK(!land.isSDFChunk(0, 0), "Untouched chunk (0,0) should use fast CPU TerrainMesh");
        std::vector<Vertex> verts;
        std::vector<uint32_t> indices;
        land.mesh(*c, verts, indices);
        CHECK(verts.size() >= 512 && indices.size() >= 1536, "CPU terrain chunk should produce heightmap triangles");

        // Dig 5 blocks straight down at (8, z=8) on an ordinary chunk
        int prevY = 999;
        for (int d = 0; d < 5; ++d) {
            SDFPick p = land.pick({8.5f, 95.0f, 8.5f}, {0, -1, 0}, 80.0f, false);
            CHECK(p.hit, "Downward pick should hit terrain floor");
            CHECK(p.cellY < prevY, "Each consecutive mine on ordinary chunk must dig deeper");
            prevY = p.cellY;
            land.setVoxelEdit(p.cellX, p.cellY, p.cellZ, AIR);
        }
        std::puts("  [PASS] Ordinary terrain mesher + 5-block deep digging");
    }

    // 6. Deep digging in SDF chunk + Mining blocks out of Watchtower + Placing blocks inside carved Home courtyard
    {
        SDFLandscape land;
        float floorH = std::floor(terrainHeight(16.0f, -300.0f));
        land.setState(createShowcaseScene(floorH));
        for (int cz = -22; cz <= -18; ++cz)
            for (int cx = -2; cx <= 2; ++cx)
                land.terrain.generate(cx, cz);

        // 6a. Dig 4 blocks straight down inside an SDF-affected chunk (zero internal membrane stalls!)
        int prevY = 999;
        for (int d = 0; d < 4; ++d) {
            SDFPick p = land.pick({20.5f, floorH + 15.0f, -296.5f}, {0, -1, 0}, 40.0f, false);
            CHECK(p.hit, "Downward pick in SDF chunk should hit floor");
            CHECK(p.cellY < prevY, "Each consecutive mine in SDF chunk must dig strictly deeper");
            prevY = p.cellY;
            land.setVoxelEdit(p.cellX, p.cellY, p.cellZ, AIR);
        }

        // 6b. Mine blocks directly out of the Watchtower's cylindrical ashlar wall (2 clicks punch through the 0.9-blk wall)!
        float towerY = std::floor(terrainHeight(-12.0f, -331.0f));
        Vec3 towerRayO{-11.5f, towerY + 5.5f, -324.0f};
        SDFPick hitWall = land.pick(towerRayO, {0, 0, -1}, 12.0f, false);
        CHECK(hitWall.hit && hitWall.material == ASHLAR, "Should hit watchtower ashlar wall");
        float distBefore = length(hitWall.position - towerRayO);
        land.setVoxelEdit(hitWall.cellX, hitWall.cellY, hitWall.cellZ, AIR);
        SDFPick after1 = land.pick(towerRayO, {0, 0, -1}, 12.0f, false);
        CHECK(after1.hit, "First mine should expose deeper wall layer");
        float distAfter1 = length(after1.position - towerRayO);
        CHECK(distAfter1 > distBefore + 0.15f, "First mine on watchtower wall must carve inward");
        land.setVoxelEdit(after1.cellX, after1.cellY, after1.cellZ, AIR);
        SDFPick after2 = land.pick(towerRayO, {0, 0, -1}, 12.0f, false);
        float distAfter2 = after2.hit ? length(after2.position - towerRayO) : 99.0f;
        CHECK(distAfter2 > distBefore + 1.0f, "Second mine on watchtower wall must punch straight through into the interior");

        // 6c. Place a DIRT block inside the home area's carved courtyard (must NOT be eaten by the courtyard cutter!)
        int px = 16, py = (int)floorH + 1, pz = -298;
        land.setVoxelEdit(px, py, pz, DIRT);
        SDFPick hitPlaced = land.pick({16.5f, (float)py + 3.0f, -297.5f}, {0, -1, 0}, 8.0f, false);
        CHECK(hitPlaced.hit && hitPlaced.material == DIRT && hitPlaced.cellY == py,
              "Newly placed block inside carved home area must remain solid and unaffected by old cutters");

        std::puts("  [PASS] Deep SDF digging + Watchtower wall mining + Home courtyard block placement");
    }

    // 7. Ultra-fine Coarse Voxel Size = 0.05 blocks (dynamic GPU buffer scaling)
    {
        SDFLandscape land;
        float floorH = std::floor(terrainHeight(16.0f, -300.0f));
        land.setState(createShowcaseScene(floorH));
        land.refineParams.coarseCellSize = 0.05f;
        land.refineParams.maxRounds = 1;
        land.refineParams.maxTrisBudget = 800000;
        for (int cz = -20; cz <= -18; ++cz)
            for (int cx = 0; cx <= 2; ++cx)
                land.terrain.generate(cx, cz);

        Chunk* c = land.terrain.find(1, -19);
        std::vector<Vertex> verts;
        std::vector<uint32_t> indices;
        land.mesh(*c, verts, indices, true);
        const auto& m = land.engine.lastMetrics();
        const auto& tm = land.engine.lastTimings();
        std::printf("  Ultra-fine 0.05 blk workshop chunk: %zu tris exported (activeBlocks=%d), GPU %.2f ms, RMS=%.5f blk, TopoErr=%d\n",
                    indices.size() / 3, m.activeBlocks, tm.totalMs, m.rmsSdfError, m.integrityErrors);
        CHECK(m.numTris > 100000, "0.05 coarse voxel grid should generate high-density mesh");
        CHECK(m.integrityErrors == 0, "0.05 ultra-fine mesh must have 0 topology errors");
        std::puts("  [PASS] Ultra-fine 0.05 coarse voxel size");
    }

    std::puts("=== All MineCraftSDF tests PASSED! ===");
    return 0;
}
