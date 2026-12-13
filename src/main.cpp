// MineCraftSDF: Unified Heightmapped Voxel Terrain + Real-Time CUDA Adaptive SDF Engine (Vulkan).
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <algorithm>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>
#include <memory>
#include <set>

#include "renderer.h"
#include "sdf_editor.h"
#include "sdf_palette.h"
#include "trees/tree_lab.h"
#include "trees/forest_renderer.h"
#include "trees/tree_mesher.h"
#include "trees/clump_batch_cache.h"
#include "sdf_scenes.h"
#include "sprites.h"
#include "textures.h"
#include "world.h"
#include "terrain_gpu.h"
#include "source_jobs.h"
#include "terrain_mesh.h"
#include "memory_usage.h"

namespace {

struct App {
    GLFWwindow* window = nullptr;
    Renderer renderer;
    SDFEditor editor;
    TreeLab treeLab;
    std::unique_ptr<TreePrefabs::Library> catalog;
    ForestRenderer forest;
    World& world = editor.land.terrain;
    bool gpuTerrain = true;
    bool forestArrival = false;
    bool gpuSources = true;
    std::unique_ptr<SourceJobs> sourceJobs;
    std::unique_ptr<GpuTerrain> terrainGpu;

    Vec3 camPos{20.5f, 65.0f, -290.5f};
    float yaw = 0.0f, pitch = -0.12f;
    bool mouseCaptured = false;
    bool firstMouse = true;
    double lastMouseX = 0, lastMouseY = 0;

    int renderRadius = 8;
    float fogDistance = 1.0f;
    bool baseline = false, benchmark = false;
    bool profileTrees = false, drawLeafCards = true;
    ClumpBatches clumpBatches;
    ClumpBatchCache clumpCache;
    unsigned remeshes = 0;
    int smokeFrames = 0;
    bool streamSmoke = false;
    int lastSmokeStep = -1;
    std::string screenshotPath; // --screenshot: saved on the last smoke frame
    bool wireframe = false;
    MaterialMode materialMode = MaterialMode::Generated;

    bool leftPressed = false, rightPressed = false, middlePressed = false;
    double scroll = 0;
    bool keyPrev[GLFW_KEY_LAST + 1] = {};
    double nextMineTime = 0, nextPlaceTime = 0;

    bool computeChunkMetrics = false;
    float smoothedFps = 60.0f;
    MemoryUsage memoryUsage;
    double nextMemorySample = 0;

    std::vector<std::pair<int, int>> offsets;
    std::vector<Vertex> scratchVerts;
    std::vector<uint32_t> scratchIndices;
};

Vec3 forwardVector(float yaw, float pitch) {
    return Vec3(std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch));
}

void lookFrom(App& app, CameraView view) {
    app.camPos = view.eye;
    Vec3 aim = normalize(view.target - view.eye);
    app.yaw = std::atan2(aim.x, -aim.z);
    app.pitch = std::asin(clampf(aim.y, -0.999f, 0.999f));
}

void setMouseCapture(App& app, bool capture) {
    app.mouseCaptured = capture;
    app.firstMouse = true;
    glfwSetInputMode(app.window, GLFW_CURSOR, capture ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
    if (glfwRawMouseMotionSupported())
        glfwSetInputMode(app.window, GLFW_RAW_MOUSE_MOTION, capture ? GLFW_TRUE : GLFW_FALSE);
}

bool keyPressedOnce(App& app, int key) {
    bool down = glfwGetKey(app.window, key) == GLFW_PRESS;
    bool was = app.keyPrev[key];
    app.keyPrev[key] = down;
    return down && !was;
}

void createClumpMeshes(App& app) {
    for (unsigned i = 0; i < app.clumpBatches.size(); i += 2) {
        auto& full = app.clumpBatches[i];
        std::vector<Vertex> vertices;
        std::vector<uint32_t> indices;
        buildLeafClumpMesh(i >= 10, (i / 2) % 5, vertices, indices);
        full.mesh = app.renderer.createMesh(vertices, indices);
        full.indexCount = full.mesh->cutoutIndexCount;
        auto& sparse = app.clumpBatches[i + 1];
        sparse.mesh = full.mesh;
        sparse.indexCount = full.indexCount / 3;
    }
}

void remeshChunk(App& app, Chunk& c) {
    ++app.remeshes;
    if(app.gpuTerrain && !app.editor.land.isSDFChunk(c.cx,c.cz)) {
        app.editor.land.prepareTerrainChunk(c);
        TerrainMesh::meshGeneratedTrees(app.world,c,app.scratchVerts,app.scratchIndices);
    } else {
        app.editor.land.mesh(c, app.scratchVerts, app.scratchIndices, app.computeChunkMetrics);
    }
    app.clumpCache.remove(c.mesh);
    app.renderer.destroyMesh(c.mesh);
    c.mesh = app.renderer.createMesh(app.scratchVerts, app.scratchIndices);
    app.clumpCache.add(c, app.world.trees);
    c.dirty = c.urgent = c.pendingTreeMesh = false;
}

bool neighboursReady(const World& w, const Chunk& c) {
    for (int dz = -1; dz <= 1; ++dz)
        for (int dx = -1; dx <= 1; ++dx)
            if (!w.find(c.cx + dx, c.cz + dz))
                return false;
    return true;
}

void buildOffsets(App& app) {
    app.offsets.clear();
    int r = app.renderRadius + 2;
    for (int dz = -r; dz <= r; ++dz)
        for (int dx = -r; dx <= r; ++dx)
            if (dx * dx + dz * dz <= r * r)
                app.offsets.push_back({dx, dz});
    std::sort(app.offsets.begin(), app.offsets.end(),
              [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                  return a.first * a.first + a.second * a.second < b.first * b.first + b.second * b.second;
              });
}

bool streamCpuChunks(App& app) {
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    auto overBudget = [&] {
        return std::chrono::duration<double, std::milli>(clock::now() - start).count() > 8.0;
    };

    int ccx = floorToInt(app.camPos.x) >> 4, ccz = floorToInt(app.camPos.z) >> 4;

    // Immediate remesh for interactive SDF / mining edits
    std::vector<Chunk*> urgent;
    for (auto& kv : app.world.chunks)
        if (kv.second->urgent)
            urgent.push_back(kv.second.get());
    for (Chunk* c : urgent) {
        if (neighboursReady(app.world, *c))
            remeshChunk(app, *c);
    }

    bool complete = true;
    for (auto& o : app.offsets) {
        if (!app.world.find(ccx + o.first, ccz + o.second)) {
            complete = false;
            if (overBudget()) break;
            app.world.generate(ccx + o.first, ccz + o.second);
        }
    }
    int r2 = app.renderRadius * app.renderRadius;
    for (auto& o : app.offsets) {
        if (o.first * o.first + o.second * o.second > r2) continue;
        Chunk* c = app.world.find(ccx + o.first, ccz + o.second);
        if (!c || !c->dirty) continue;
        complete = false;
        if (overBudget()) break;
        if (neighboursReady(app.world, *c))
            remeshChunk(app, *c);
    }

    int drop = app.renderRadius + 3;
    for (auto it = app.world.chunks.begin(); it != app.world.chunks.end();) {
        Chunk& c = *it->second;
        if (std::abs(c.cx - ccx) <= drop && std::abs(c.cz - ccz) <= drop) {
            ++it;
            continue;
        }
        app.clumpCache.remove(c.mesh);
        app.renderer.destroyMesh(c.mesh);
        it = app.world.chunks.erase(it);
    }
    return complete;
}

bool streamChunks(App& app) {
    if(!app.gpuTerrain)return streamCpuChunks(app);
    const auto start=std::chrono::steady_clock::now();
    auto overBudget=[&]{return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()>8.0;};
    int ccx=floorToInt(app.camPos.x)>>4,ccz=floorToInt(app.camPos.z)>>4;
    std::vector<std::pair<int,int>> targets;
    std::set<std::pair<int,int>> seen;
    int radius2=app.renderRadius*app.renderRadius;
    for(auto o:app.offsets)if(o.first*o.first+o.second*o.second<=radius2) {
        auto tile=std::make_pair((ccx+o.first)>>2,(ccz+o.second)>>2);
        if(seen.insert(tile).second)targets.push_back(tile);
    }
    // Full 64-block render chunks plus a 16-block halo for shared terrain data.
    std::set<std::pair<int,int>> needed;
    for(auto tile:targets)for(int z=-1;z<=4;++z)for(int x=-1;x<=4;++x)
        needed.insert({tile.first*4+x,tile.second*4+z});
    for(auto it=app.world.chunks.begin();it!=app.world.chunks.end();) {
        auto& c=*it->second;
        if(needed.count({c.cx,c.cz})){++it;continue;}
        app.clumpCache.remove(c.mesh);
        app.renderer.destroyMesh(c.mesh);it=app.world.chunks.erase(it);
    }
    app.terrainGpu->retain(app.renderer,targets);
    bool complete=true;
    if (app.sourceJobs) {
        std::vector<std::unique_ptr<Chunk>> completed;
        app.sourceJobs->poll(completed);
        for (auto& chunk : completed) {
            if (!needed.count({chunk->cx, chunk->cz}) || app.world.find(chunk->cx, chunk->cz)) continue;
            app.editor.land.prepareTerrainChunk(*chunk);
            app.world.insertGenerated(std::move(chunk));
        }
    } else {
        for(auto tile:targets)for(int z=-1;z<=4;++z)for(int x=-1;x<=4;++x) {
            int cx=tile.first*4+x,cz=tile.second*4+z;
            if(app.world.find(cx,cz))continue;
            complete=false;
            if(!overBudget())app.editor.land.prepareTerrainChunk(*app.world.generate(cx,cz));
        }
    }
    std::vector<std::pair<int,int>> jobs;
    for(auto tile:targets) {
        bool ready=true,dirty=!app.terrainGpu->contains(tile.first,tile.second),urgent=false;
        for(int z=-1;z<=4;++z)for(int x=-1;x<=4;++x) {
            Chunk* c=app.world.find(tile.first*4+x,tile.second*4+z);
            if(!c){ready=false;continue;}
            if(x>=0&&x<4&&z>=0&&z<4){dirty|=c->dirty;urgent|=c->urgent;}
        }
        if(!ready){complete=false;continue;}
        if(!dirty)continue;
        complete=false;
        if (!urgent) {
            if (app.sourceJobs && !jobs.empty()) continue;
            if (!app.sourceJobs && (overBudget() || jobs.size() >= 4)) continue;
        }
        jobs.push_back(tile);
    }
    app.terrainGpu->build(app.editor.land,app.renderer,jobs);
    for(auto tile:jobs)for(int z=0;z<4;++z)for(int x=0;x<4;++x) {
        auto& c=*app.world.find(tile.first*4+x,tile.second*4+z);
        if(app.editor.land.isSDFChunk(c.cx,c.cz)) {
            if(c.dirty||!c.mesh)remeshChunk(app,c);
            c.terrainResident=false;
        }else {
            if (c.dirty || !c.terrainResident) {
                if (app.sourceJobs && !c.urgent)
                    c.pendingTreeMesh = !c.treeKeys.empty() || c.mesh;
                else
                    remeshChunk(app,c);
            }
            c.terrainResident=true;
        }
        c.dirty=c.urgent=false;
    }
    // Only enqueue missing chunks for the nearest incomplete tile. This keeps
    // tree descriptions local and bounds pinned memory while the camera moves.
    bool submitted = false;
    if (app.sourceJobs && !app.sourceJobs->busy() && (jobs.empty() || !overBudget())) {
        std::vector<SourceJobs::Coord> missing;
        for (auto [tx, tz] : targets) {
            for (int z = -1; z <= 4; ++z) for (int x = -1; x <= 4; ++x) {
                int cx = tx * 4 + x, cz = tz * 4 + z;
                if (!app.world.find(cx, cz)) missing.emplace_back(cx, cz);
            }
            if (!missing.empty()) {
                app.sourceJobs->submit(app.world, missing);
                submitted = true;
                break;
            }
        }
    }
    // Present the ground immediately. Build at most one ordinary tree mesh
    // per frame using the same source voxels; authored edits stay immediate.
    if (app.sourceJobs && (!overBudget() || (jobs.empty() && !submitted))) {
        bool builtTree = false;
        for (auto [tx, tz] : targets) {
            for (int z = 0; z < 4 && !builtTree; ++z) {
                for (int x = 0; x < 4; ++x) {
                    auto* c = app.world.find(tx * 4 + x, tz * 4 + z);
                    if (c && c->pendingTreeMesh && !c->dirty) {
                        remeshChunk(app, *c);
                        builtTree = true;
                        break;
                    }
                }
            }
            if (builtTree) break;
        }
    }
    // An urgent edit can be fully rebuilt above. Report the resulting state,
    // rather than keeping the streamer unready for the frame that did the work.
    complete=true;
    for(auto tile:targets) {
        if(!app.terrainGpu->contains(tile.first,tile.second))return false;
        for(int z=0;z<4;++z)for(int x=0;x<4;++x) {
            auto* c=app.world.find(tile.first*4+x,tile.second*4+z);
            if(!c||c->dirty||c->pendingTreeMesh)complete=false;
        }
    }
    return complete;
}

void releaseWorld(App& app) {
    if(app.terrainGpu)app.terrainGpu->clear(app.renderer);
    for (size_t i = 0; i < app.clumpBatches.size(); i += 2) app.renderer.destroyMesh(app.clumpBatches[i].mesh);
    app.clumpBatches = {};
    app.clumpCache = {};
    for (auto& kv : app.world.chunks)
        app.renderer.destroyMesh(kv.second->mesh);
    app.world.chunks.clear();
}

struct Frustum {
    float planes[6][4];
};

Frustum makeFrustum(const Mat4& vp) {
    auto row = [&](int r, float out[4]) {
        for (int c = 0; c < 4; ++c) out[c] = vp.m[c * 4 + r];
    };
    float r0[4], r1[4], r2[4], r3[4];
    row(0, r0); row(1, r1); row(2, r2); row(3, r3);
    Frustum f;
    for (int i = 0; i < 4; ++i) {
        f.planes[0][i] = r3[i] + r0[i];
        f.planes[1][i] = r3[i] - r0[i];
        f.planes[2][i] = r3[i] + r1[i];
        f.planes[3][i] = r3[i] - r1[i];
        f.planes[4][i] = r2[i];
        f.planes[5][i] = r3[i] - r2[i];
    }
    return f;
}

bool boxVisible(const Frustum& f, const Vec3& mn, const Vec3& mx) {
    for (auto& p : f.planes) {
        float x = p[0] >= 0 ? mx.x : mn.x;
        float y = p[1] >= 0 ? mx.y : mn.y;
        float z = p[2] >= 0 ? mx.z : mn.z;
        if (p[0] * x + p[1] * y + p[2] * z + p[3] < 0) return false;
    }
    return true;
}

void addLine(std::vector<LineVertex>& out, const Vec3& a, const Vec3& b, float r, float g, float bl) {
    out.push_back({{a.x, a.y, a.z}, {r, g, bl, 1}});
    out.push_back({{b.x, b.y, b.z}, {r, g, bl, 1}});
}

void printControls() {
    std::puts("MineCraftSDF | Unified Heightmapped Terrain + CUDA Adaptive SDFRefine (Vulkan)\n"
              "  Tab: Build / Paint / Mine | WASD fly, Space/Shift vertical, Ctrl fast\n"
              "  Build: Left select SDF or cutter opening; drag handles to resize; Alt+drag to slide (+X up, +Z depth)\n"
              "  Right place SDF | Q cycle shape/topper | C cycle CSG op (Add/Cut/Smooth) | G snap grid\n"
              "  R / Shift+R rotate | Ins duplicate | Del remove | Alt+1-8/wheel material | Ctrl+Z/Y undo/redo\n"
              "  I / ` / 1 SDF Inspector & GPU Engine | O / 6 Watchtower & Bridge | Ctrl+S / 5 save | Ctrl+L / 9 load\n"
              "  F wireframe | T materials | V VSync | 2 Tree lab (P places preview at crosshair)");
}

} // namespace

int main(int argc, char** argv) {
    const auto launchTime = std::chrono::steady_clock::now();
    App app;
    const float floorHeight = std::floor(terrainHeight(16.0f, -300.0f));
    lookFrom(app, hillsideView(floorHeight));
    bool customFile = false;
    TreeLayout requestedLayout=TreeLayout::Unspecified;
    double forestSetupMs=0;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--gpu-sources" || arg == "--cpu-sources") {
            app.gpuSources = arg == "--gpu-sources";
        } else if (arg == "--cpu-terrain") {
            app.gpuTerrain=false;
        } else if (arg == "--gpu-terrain") {
            app.gpuTerrain=true;
        } else if (arg == "--pos" && i + 3 < argc) {
            app.camPos.x = std::stof(argv[++i]);
            app.camPos.y = std::stof(argv[++i]);
            app.camPos.z = std::stof(argv[++i]);
        } else if (arg == "--tower" || arg == "--castle") {
            lookFrom(app, watchtowerView());
        } else if (arg == "--yaw" && i + 1 < argc) {
            app.yaw = std::stof(argv[++i]) * 0.01745329f;
        } else if (arg == "--pitch" && i + 1 < argc) {
            app.pitch = std::stof(argv[++i]) * 0.01745329f;
        } else if (arg == "--radius" && i + 1 < argc) {
            app.renderRadius = std::clamp(std::atoi(argv[++i]), 2, 40);
        } else if (arg == "--fog-distance" && i + 1 < argc) {
            const float distance = std::strtof(argv[++i], nullptr);
            app.fogDistance = std::isfinite(distance) ? std::clamp(distance, 0.5f, 4.0f) : 1.0f;
        } else if (arg == "--world" && i + 1 < argc) {
            app.editor.file = argv[++i];
            customFile = true;
        } else if (arg == "--benchmark") {
            app.benchmark = true;
            app.smokeFrames = 36;
        } else if (arg == "--tree-lod" && i + 1 < argc && std::string(argv[i+1]) == "clumps") {
            // Existing prototype-layout saves must regenerate the same tree voxels.
            ++i;
            requestedLayout=TreeLayout::CanopyPrototypes;
        } else if (arg == "--profile-trees") {
            app.profileTrees = true;
        } else if (arg == "--forest-arrival") {
            app.forestArrival=true;
            if(!app.smokeFrames) app.smokeFrames=2;
        } else if (arg == "--no-leaf-cards") {
            app.drawLeafCards = false;
        } else if (arg == "--baseline") {
            app.baseline = true;
        } else if (arg == "--legacy-trees") {
            requestedLayout=TreeLayout::BlockTrees;
        } else if (arg == "--procedural-trees" || arg=="--prefab-trees") {
            requestedLayout=arg=="--prefab-trees" ? TreeLayout::PrefabsV1 : TreeLayout::Procedural;
        } else if (arg == "--prefab-lab") {
            app.treeLab.open = app.treeLab.prefabs.open = true;
        } else if (arg == "--prefab-view" && i+1<argc) {
            app.treeLab.open = app.treeLab.prefabs.open = true;
            if (!app.treeLab.prefabs.setView(argv[++i])) {
                std::fputs("Prefab view must be near, far, cells or skeleton\n",stderr);
                return 1;
            }
        } else if (arg == "--prefab-rotation" && i+1<argc) {
            app.treeLab.open = app.treeLab.prefabs.open = true;
            if (!app.treeLab.prefabs.setRotation(argv[++i])) {
                std::fputs("Prefab rotation must be 0, 90, 180 or 270 degrees\n",stderr);
                return 1;
            }
        } else if (arg == "--prefab-recipe" && i+1<argc) {
            app.treeLab.open = app.treeLab.prefabs.open = true;
            app.treeLab.prefabs.openRecipe(argv[++i]);
            if (!app.treeLab.prefabs.lastError().empty()) {
                std::fprintf(stderr,"%s\n",app.treeLab.prefabs.lastError().c_str());
                return 1;
            }
        } else if (arg == "--treelab") {
            app.treeLab.open = true;
            app.treeLab.lineup = TreeLab::AllSpecies;
        } else if (arg == "--smoke" && i + 1 < argc) {
            app.smokeFrames = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--stream-smoke" && i + 1 < argc) {
            app.smokeFrames = std::max(1, std::atoi(argv[++i]));
            app.streamSmoke = true;
        } else if (arg == "--screenshot" && i + 1 < argc) {
            app.screenshotPath = argv[++i];
            if (!app.smokeFrames) app.smokeFrames = 60;
        } else if (arg == "--materials" && i + 1 < argc) {
            app.materialMode = MaterialMode(std::clamp(std::atoi(argv[++i]), 0, (int)MaterialMode::Count - 1));
        } else {
            std::puts("Options: --gpu-sources | --cpu-sources --prefab-trees | --procedural-trees | --legacy-trees | --tree-lod clumps --profile-trees --forest-arrival --no-leaf-cards --fog-distance 0.5-4 --cpu-terrain | --gpu-terrain (default), --world file --tower --baseline --benchmark --radius chunks --pos x y z --yaw deg --pitch deg --smoke frames --stream-smoke frames --treelab --prefab-lab --prefab-recipe file --prefab-view near|far|cells|skeleton --prefab-rotation 0|90|180|270 --screenshot file.png --materials 0-4");
            return 1;
        }
    }

    if (!customFile)
        app.editor.file = assetDirectory().parent_path() / "world.sdf";

    SDFState initial;
    bool loadedSave=false;
    if (!app.baseline && !app.benchmark && std::filesystem::exists(app.editor.file)) {
        if (!loadSDFState(initial, app.editor.file)) {
            std::fprintf(stderr, "Unable to read %s; starting showcase scene.\n", app.editor.file.string().c_str());
            initial = createShowcaseScene(floorHeight);
        } else loadedSave=true;
    } else if (!app.baseline) {
        initial = createShowcaseScene(floorHeight);
    }
    auto layout = requestedLayout == TreeLayout::Unspecified ? initial.treeLayout : requestedLayout;
    if (layout == TreeLayout::Unspecified) layout = TreeLayout::PrefabsV1;
    app.world.settings.legacyTrees = layout == TreeLayout::BlockTrees;
    app.world.trees.useCanopyPrototypes = layout == TreeLayout::CanopyPrototypes;
    if (layout == TreeLayout::PrefabsV1) {
        try {
            auto start = std::chrono::steady_clock::now();
            app.catalog = std::make_unique<TreePrefabs::Library>();
            TreePrefabs::loadLibrary(*app.catalog, TREE_PREFAB_DIR);
            app.world.trees.prefabs = app.catalog.get();
            if (loadedSave && initial.treeLayout == TreeLayout::Unspecified &&
                requestedLayout == TreeLayout::Unspecified && app.editor.land.legacyEditsTouchTrees(initial)) {
                layout = TreeLayout::Procedural;
                app.world.trees.prefabs = nullptr;
                app.catalog.reset();
                std::puts("Keeping the historical tree layout for an edited tree in this save.");
            }
            forestSetupMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "Cannot load forest prefab library: %s\n", ex.what());
            return 1;
        }
    }
    initial.treeLayout = layout;
    app.editor.requestedTreeLayout = requestedLayout;
    app.editor.land.setState(std::move(initial));

    SDFPrimitive benchCutter{};
    if (app.benchmark) {
        // Find the arched window cutter at the hillside workshop
        for (const auto& p : app.editor.land.state.primitives) {
            if (p.operation == SDF_SUBTRACT && p.type == SDF_CYLINDER && p.position.x > 16.5f) {
                benchCutter = p;
                break;
            }
        }
        if (benchCutter.id == 0) {
            std::fprintf(stderr, "Benchmark requires the showcase scene.\n");
            return 1;
        }
    }

    if (!glfwInit()) {
        std::fprintf(stderr, "Failed to initialise GLFW\n");
        return 1;
    }
    if (!glfwVulkanSupported()) {
        std::fprintf(stderr, "Vulkan is not available on this system\n");
        glfwTerminate();
        return 1;
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    if(app.smokeFrames)glfwWindowHint(GLFW_VISIBLE,GLFW_FALSE);
    if (app.smokeFrames) glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    if (app.profileTrees) app.renderer.setVsync(false);
    app.window = glfwCreateWindow(1280, 720, "MineCraftSDF", nullptr, nullptr);
    if (!app.window) {
        std::fprintf(stderr, "Failed to create window\n");
        glfwTerminate();
        return 1;
    }

    glfwSetWindowUserPointer(app.window, &app);
    glfwSetFramebufferSizeCallback(app.window, [](GLFWwindow* w, int, int) {
        ((App*)glfwGetWindowUserPointer(w))->renderer.notifyResized();
    });
    glfwSetScrollCallback(app.window, [](GLFWwindow* w, double, double dy) {
        ((App*)glfwGetWindowUserPointer(w))->scroll += dy;
    });
    glfwSetMouseButtonCallback(app.window, [](GLFWwindow* w, int button, int action, int) {
        App& a = *(App*)glfwGetWindowUserPointer(w);
        if (action != GLFW_PRESS) return;
        if (!a.mouseCaptured) {
            if (ImGui::GetCurrentContext() && ImGui::GetIO().WantCaptureMouse) return;
            setMouseCapture(a, true);
            return;
        }
        if (button == GLFW_MOUSE_BUTTON_LEFT)   a.leftPressed = true;
        if (button == GLFW_MOUSE_BUTTON_RIGHT)  a.rightPressed = true;
        if (button == GLFW_MOUSE_BUTTON_MIDDLE) a.middlePressed = true;
    });

    int exitCode = 0;
    try {
        app.renderer.init(app.window, generateClassicTextures(), TEX_SIZE, CLASSIC_LAYER_COUNT,
                          loadSprites(), SPRITE_SIZE, SPRITE_COUNT, app.gpuTerrain);
        if(app.gpuTerrain)app.terrainGpu=std::make_unique<GpuTerrain>((2*app.renderRadius+3)/4+8);
        if (app.gpuTerrain && app.gpuSources) app.sourceJobs = std::make_unique<SourceJobs>();
        styleSDFPalette();
        buildOffsets(app);
        setMouseCapture(app, !app.smokeFrames && !app.treeLab.open);
        printControls();
        if (app.catalog) {
            auto start = std::chrono::steady_clock::now();
            app.forest.upload(app.renderer, *app.catalog);
            forestSetupMs +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        } else
            createClumpMeshes(app);
        double lastTime = glfwGetTime(), titleTime = 0;
        int frames = 0, measured = 0;
        double measuredSeconds = 0;
        bool reportedPrefabFrame = false;
        bool inspectorOpen = false, warmed = false;
        std::array<std::vector<double>, 11> profileSamples;
        uint64_t settledRebuilds = 0, settledUploads = 0;
        double previousProfileStart = 0;
        const double streamBegin = glfwGetTime();
        double lastPresent = streamBegin, firstTileMs = -1, movementMaxMs = 0;
        double firstTreeMs=-1, settledForestMs=-1;
        const double setupFromLaunch=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-launchTime).count();
        std::vector<double> intervals;
        std::vector<std::pair<double,unsigned>> arrivals;
        std::vector<double> editTimes;
        std::vector<DrawItem> items;
        std::vector<LineVertex> worldLines, hudLines;

        while (!glfwWindowShouldClose(app.window)) {
            const auto profileTime = [&] { return app.profileTrees ? glfwGetTime() : 0.0; };
            double frameStart = profileTime();
            double frameWallMs = (frameStart - previousProfileStart) * 1000;
            previousProfileStart = frameStart;
            glfwPollEvents();
            ImGui_ImplVulkan_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();

            double now = glfwGetTime();
            float dt = (float)std::min(now - lastTime, 0.1);
            lastTime = now;

            double mx, my;
            glfwGetCursorPos(app.window, &mx, &my);
            if (app.mouseCaptured && !app.firstMouse && !app.editor.dragging) {
                app.yaw += (float)(mx - app.lastMouseX) * 0.0022f;
                app.pitch -= (float)(my - app.lastMouseY) * 0.0022f;
                app.pitch = clampf(app.pitch, -1.55f, 1.55f);
            }
            app.lastMouseX = mx;
            app.lastMouseY = my;
            app.firstMouse = false;

            auto key = [&](int k) { return glfwGetKey(app.window, k) == GLFW_PRESS; };
            bool imguiWantsKeyboard = ImGui::GetCurrentContext() && ImGui::GetIO().WantTextInput;
            const bool materialModifier = key(GLFW_KEY_LEFT_ALT) || key(GLFW_KEY_RIGHT_ALT);
            std::array<bool, 10> digits{}, shortcut{};
            for (int i = 1; i <= 9; ++i) {
                digits[i] = keyPressedOnce(app, GLFW_KEY_0 + i) && !imguiWantsKeyboard;
                shortcut[i] = digits[i] && !materialModifier;
            }
            if (((shortcut[6] || keyPressedOnce(app, GLFW_KEY_F6)) || (!imguiWantsKeyboard && keyPressedOnce(app, GLFW_KEY_O))) && !app.editor.dragging) {
                static bool atTower = false;
                atTower = !atTower;
                lookFrom(app, atTower ? watchtowerView() : hillsideView(floorHeight));
            }

            Vec3 fwd = forwardVector(app.yaw, app.pitch);
            Vec3 flat = normalize(Vec3(fwd.x, 0, fwd.z));
            Vec3 right = normalize(cross(fwd, Vec3(0, 1, 0)));
            Vec3 move;
            if (key(GLFW_KEY_W)) move += flat;
            if (key(GLFW_KEY_S) && !key(GLFW_KEY_LEFT_CONTROL)) move += flat * -1.0f;
            if (key(GLFW_KEY_D)) move += right;
            if (key(GLFW_KEY_A)) move += right * -1.0f;
            if (key(GLFW_KEY_SPACE)) move += Vec3(0, 1, 0);
            if (key(GLFW_KEY_LEFT_SHIFT)) move += Vec3(0, -1, 0);
            if (app.mouseCaptured && !app.editor.dragging && length(move) > 0.001f) {
                float speed = key(GLFW_KEY_LEFT_CONTROL) ? 55.0f : 12.0f;
                app.camPos += normalize(move) * (speed * dt);
            }
            app.camPos.y = clampf(app.camPos.y, 2.0f, 400.0f);

            SDFEditor& e = app.editor;
            if (keyPressedOnce(app, GLFW_KEY_ESCAPE)) {
                if (e.dragging) e.endDrag(true);
                else if (inspectorOpen) {
                    inspectorOpen = false;
                    setMouseCapture(app, true);
                } else {
                    setMouseCapture(app, false);
                }
            }
            bool toggleInspector = (shortcut[1] || keyPressedOnce(app, GLFW_KEY_F1)) ||
                                   (!imguiWantsKeyboard && (keyPressedOnce(app, GLFW_KEY_I) || keyPressedOnce(app, GLFW_KEY_GRAVE_ACCENT)));
            if (toggleInspector) {
                e.endDrag(true);
                inspectorOpen = !inspectorOpen;
                setMouseCapture(app, !inspectorOpen);
            }
            if ((shortcut[2] || keyPressedOnce(app, GLFW_KEY_F2)) && !e.dragging) {
                app.treeLab.open = !app.treeLab.open;
                setMouseCapture(app, !app.treeLab.open);
            }
            if (!imguiWantsKeyboard) {
                if (keyPressedOnce(app, GLFW_KEY_F)) app.wireframe = !app.wireframe;
                if (keyPressedOnce(app, GLFW_KEY_T)) app.materialMode = MaterialMode(((int)app.materialMode + 1) % (int)MaterialMode::Count);
                if (keyPressedOnce(app, GLFW_KEY_V)) app.renderer.setVsync(!app.renderer.vsyncEnabled());
                if ((shortcut[5] || keyPressedOnce(app, GLFW_KEY_F5)) || (key(GLFW_KEY_LEFT_CONTROL) && keyPressedOnce(app, GLFW_KEY_S)))
                    e.notice = saveSDFState(e.land.state, e.file) ? "Saved world.sdf" : "Save failed";
                if ((shortcut[9] || keyPressedOnce(app, GLFW_KEY_F9)) || (key(GLFW_KEY_LEFT_CONTROL) && keyPressedOnce(app, GLFW_KEY_L)))
                    e.notice = e.restore() ? "Loaded world.sdf" : "Load failed";
            }

            const bool isolatedPrefab = app.treeLab.open && app.treeLab.prefabs.open && app.treeLab.prefabs.isolate;
            if (!e.dragging && app.mouseCaptured && !isolatedPrefab) {
                if (keyPressedOnce(app, GLFW_KEY_TAB)) {
                    e.mode = SDFEditor::Mode(((int)e.mode + 1) % 3);
                    e.selected = 0;
                }
                if (keyPressedOnce(app, GLFW_KEY_Q)) {
                    if (e.mode == SDFEditor::Paint) {
                        e.finish = Finish(1 + (int)e.finish % 3);
                    } else {
                        e.shape = PrimitiveType(((int)e.shape + 1) % SDF_PRIM_COUNT);
                        e.selected = 0;
                    }
                }
                if (keyPressedOnce(app, GLFW_KEY_C)) e.cycleOperation();
                if (keyPressedOnce(app, GLFW_KEY_G)) {
                    e.grid = (e.grid >= 0.9f) ? 0.25f : (e.grid >= 0.2f ? 0.125f : (e.grid >= 0.1f ? 0.05f : 1.0f));
                }
                if (keyPressedOnce(app, GLFW_KEY_R)) e.rotateSelected(key(GLFW_KEY_LEFT_SHIFT));
                if (keyPressedOnce(app, GLFW_KEY_INSERT)) e.duplicateSelected();
                if (keyPressedOnce(app, GLFW_KEY_DELETE)) e.erase();
                if (keyPressedOnce(app, GLFW_KEY_BACKSPACE)) e.selected = 0;
                if (keyPressedOnce(app, GLFW_KEY_Z) && key(GLFW_KEY_LEFT_CONTROL)) e.undo(false);
                if (keyPressedOnce(app, GLFW_KEY_Y) && key(GLFW_KEY_LEFT_CONTROL)) e.undo(true);
                for (int i = 0; i < 8; ++i)
                    if (materialModifier && digits[1 + i])
                        e.material = (uint8_t)(DIRT + i);
                if (app.scroll != 0) {
                    int n = PLACEABLE_END - DIRT;
                    e.material = (uint8_t)(DIRT + (e.material - DIRT + (app.scroll > 0 ? 1 : -1) + n) % n);
                    app.scroll = 0;
                }
            }

            SDFPick hit{};
            int hover = -1;
            if (!isolatedPrefab) {
                hit = e.land.pick(app.camPos, fwd, 45.0f, e.mode == SDFEditor::Build, bool(app.sourceJobs));
                hover = e.hoverHandle(app.camPos, fwd);
            }

            if (app.treeLab.open) {
                bool placeKey = !imguiWantsKeyboard && keyPressedOnce(app, GLFW_KEY_P);
                if (placeKey && app.mouseCaptured && hit.hit) {
                    app.treeLab.place(hit.position, right);
                } else if (!app.treeLab.anchored) {
                    // First open: stand the preview on the ground a little ahead of the camera.
                    Vec3 ahead = app.camPos + flat * 18.0f;
                    ahead.y = terrainHeight(ahead.x, ahead.z);
                    app.treeLab.place(ahead, right);
                }
            }

            if (app.mouseCaptured && !isolatedPrefab) {
                if (app.leftPressed || (e.mode == SDFEditor::Mine &&
                                        glfwGetMouseButton(app.window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS &&
                                        now >= app.nextMineTime)) {
                    app.nextMineTime = now + 0.22;
                    e.left(hit, hover, key(GLFW_KEY_X), key(GLFW_KEY_LEFT_ALT), mx, my);
                }
                if (e.dragging) {
                    if (key(GLFW_KEY_LEFT_ALT) && key(GLFW_KEY_Z)) e.depthDrag();
                    int w, h;
                    glfwGetWindowSize(app.window, &w, &h);
                    Vec3 up = normalize(cross(right, fwd));
                    e.drag(mx, my, right, up, e.dragScale(app.camPos) / std::max(1, h));
                    if (glfwGetMouseButton(app.window, GLFW_MOUSE_BUTTON_LEFT) != GLFW_PRESS)
                        e.endDrag(false);
                }
                if (!e.dragging &&
                    (app.rightPressed || (e.mode == SDFEditor::Mine &&
                                          glfwGetMouseButton(app.window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS &&
                                          now >= app.nextPlaceTime))) {
                    app.nextPlaceTime = now + 0.22;
                    SDFPick surface = e.land.pick(app.camPos, fwd, 45.0f, false, bool(app.sourceJobs));
                    e.place(surface);
                }
                if (app.middlePressed && hit.hit && hit.material >= DIRT) {
                    e.material = placeableBlock(hit.material);
                    e.notice = std::string("Sampled ") + blockInfo(e.material).name;
                }
            }
            app.leftPressed = app.rightPressed = app.middlePressed = false;

            double editStart = 0;
            if(app.streamSmoke && measured>0 && measured%12==0 && app.lastSmokeStep!=measured) {
                app.camPos.x+=64.f;
                app.lastSmokeStep=measured;
            }
            if (app.benchmark && warmed) {
                SDFPrimitive moved = benchCutter;
                moved.position.x += float((measured % 9) - 4) * 0.15f;
                editStart = glfwGetTime();
                e.land.updatePrimitive(moved);
            }

            auto oldRevision = app.clumpCache.revision;
            auto oldUploads = app.renderer.clumpUploads;
            double streamStart = profileTime();
            bool loaded = isolatedPrefab || streamChunks(app);
            double visibilityStart = profileTime();
            warmed |= loaded;
            FrameParams fp;
            float range = (float)(app.renderRadius * CHUNK_SIZE);
            Mat4 proj = perspective(70.0f * 0.01745329f, app.renderer.aspect(), 0.1f, range * 1.6f + 220.0f);
            fp.viewProj = proj * lookDir(app.camPos, fwd, Vec3(0, 1, 0));
            fp.camPos = app.camPos;
            fp.sunDir = worldSunDirection();
            fp.skyColor = Vec3(0.36f, 0.58f, 0.88f);
            fp.fogStart = range * 0.70f * app.fogDistance;
            fp.fogEnd = range * 0.97f * app.fogDistance;
            fp.drawLeafCards = app.drawLeafCards;
            fp.timeFoliage = app.profileTrees;
            fp.wireframe = app.wireframe;
            fp.materialMode = app.materialMode;

            bool showForest=app.catalog && !isolatedPrefab;
            bool showClumps = !app.catalog && app.drawLeafCards && !app.wireframe && !isolatedPrefab;
            bool visibleTree=false;
            unsigned treeChunks=0;
            if(showForest) app.forest.beginFrame();
            if (showClumps) fp.clumps = &app.clumpBatches;
            items.clear();
            Frustum frustum = makeFrustum(fp.viewProj);
            const int cameraChunkX = floorToInt(app.camPos.x) >> 4;
            const int cameraChunkZ = floorToInt(app.camPos.z) >> 4;
            for (auto& kv : app.world.chunks) {
                Chunk& c = *kv.second;
                if (!c.mesh && !(showForest && c.terrainResident && !c.prefabTrees.empty())) continue;
                const int dx = c.cx - cameraChunkX, dz = c.cz - cameraChunkZ;
                if (dx * dx + dz * dz > app.renderRadius * app.renderRadius) continue;
                Vec3 mn((float)(c.cx * CHUNK_SIZE), 0, (float)(c.cz * CHUNK_SIZE));
                Vec3 mx2 = mn + Vec3((float)CHUNK_SIZE, (float)CHUNK_HEIGHT, (float)CHUNK_SIZE);
                if (boxVisible(frustum, mn, mx2)) {
                    if(c.mesh) items.push_back({c.mesh, mn});
                    if(c.mesh && !c.treeKeys.empty()) visibleTree=true;
                    if((c.mesh && !c.treeKeys.empty()) || (showForest && !c.prefabTrees.empty())) ++treeChunks;
                    if (showForest)
                        for (const auto& k : c.prefabTrees) {
                            auto box = TreePrefabs::bounds(k, (*app.catalog)[TreePrefabs::slot(k)].skeleton);
                            if (boxVisible(frustum, box.lo - Vec3(1, 1, 1), box.hi + Vec3(1, 1, 1)))
                                app.forest.place(app.renderer, e.land, k, app.camPos, items);
                        }
                }
            }
            const size_t itemsBeforeTerrain = items.size();
            if(showForest) {
                fp.forest=&app.forest.finish(app.renderer);
                visibleTree|=!fp.forest->draws.empty();
            }
            if(app.terrainGpu)for(auto tile:app.terrainGpu->tiles()) {
                if(!tile.mesh)continue;
                Vec3 mn{float(tile.x*64),0,float(tile.z*64)};
                if(boxVisible(frustum,mn,mn+Vec3(64,float(CHUNK_HEIGHT),64)))items.push_back({tile.mesh,mn});
            }
            const bool visibleTerrain = !isolatedPrefab && items.size() > itemsBeforeTerrain;
            if (isolatedPrefab) items.clear();
            double overlayStart = profileTime();
            worldLines.clear();
            hudLines.clear();
            if (!isolatedPrefab) e.buildOverlayLines(hit, app.camPos, fwd, hover, worldLines);
            if (app.treeLab.open && app.treeLab.prefabs.open) {
                app.treeLab.prefabs.append(app.renderer, app.treeLab.anchor, app.treeLab.lineupDir,
                                           app.camPos, fwd, items, worldLines);
            } else if (app.treeLab.open) {
                app.treeLab.rebuild();
                app.treeLab.updateWorld(app.camPos, hit.hit, hit.position, app.world.trees, app.world.settings.allowRaise);
                app.treeLab.buildLines(worldLines, app.world.trees);
            }
            const auto& drawItems = showClumps ? app.clumpCache.update(app.camPos, e.land, items,
                                                   app.clumpBatches) : items;
            fp.clumpRevision = app.clumpCache.revision;

            if (!isolatedPrefab) {
                const float ch = 0.022f;
                addLine(hudLines, Vec3(-ch, 0, 0), Vec3(ch, 0, 0), 1, 1, 1);
                addLine(hudLines, Vec3(0, -ch, 0), Vec3(0, ch, 0), 1, 1, 1);
            }

            if (app.mouseCaptured) inspectorOpen = false;
            app.computeChunkMetrics = inspectorOpen;
            if (dt > 1e-5f) app.smoothedFps = lerpf(app.smoothedFps, 1.0f / dt, 0.08f);
            if (now >= app.nextMemorySample) {
                app.memoryUsage = processMemoryUsage();
                app.nextMemorySample = now + 0.5;
            }
            const int previousRadius = app.renderRadius;
            PaletteContext pCtx{app.renderer.deviceName(), app.smoothedFps, &app.materialMode, &app.wireframe, &app.fogDistance};
            pCtx.generationDistance = &app.renderRadius;
            pCtx.memoryUsage = app.memoryUsage;
            pCtx.loadedChunks = (int)app.world.chunks.size();
            pCtx.forest=fp.forest;
            pCtx.hit = hit;
            PaletteAction pAct = PaletteAction::None;
            if (!isolatedPrefab || inspectorOpen)
                pAct = drawSDFPalette(e, inspectorOpen, app.mouseCaptured || app.smokeFrames, hover, pCtx);
            if (app.renderRadius != previousRadius) {
                buildOffsets(app);
                warmed = false;
            }
            if (pAct == PaletteAction::GoWorkshop) lookFrom(app, hillsideView(floorHeight));
            if (pAct == PaletteAction::GoWatchtower) lookFrom(app, watchtowerView());
            if (pAct == PaletteAction::RebuildWithMetrics) {
                app.computeChunkMetrics = true;
                e.land.invalidateAllSDFChunks();
            }
            if (pAct == PaletteAction::ExportOBJ) {
                std::string outPath = (assetDirectory().parent_path() / "chunk_export.obj").string();
                e.notice = e.land.engine.exportLastMeshOBJ(outPath) ? "Exported chunk_export.obj" : "Export failed (no SDF chunk)";
            }
            app.treeLab.drawUI();
            ImGui::Render();
            double drawStart = profileTime();
            app.renderer.drawFrame(fp, drawItems, worldLines, hudLines);
            if (app.forestArrival && settledForestMs < 0) {
                double ms = 1000 * (glfwGetTime() - streamBegin);
                arrivals.emplace_back(ms, treeChunks);
                if (loaded) {
                    settledForestMs = ms;
                    auto arrival = [&](unsigned target) {
                        for (auto [t, n] : arrivals)
                            if (n >= target) return t;
                        return -1.;
                    };
                    std::printf("Visible forest: chunks=%u first_ms=%.2f half_ms=%.2f all_ms=%.2f ready_ms=%.2f "
                                "catalog_setup_ms=%.2f\n",
                                treeChunks, arrival(1), arrival((treeChunks + 1) / 2), arrival(treeChunks), ms,
                                forestSetupMs);
                }
            }
            if (app.smokeFrames && isolatedPrefab && !reportedPrefabFrame && (!items.empty() || !worldLines.empty())) {
                const auto elapsed = std::chrono::steady_clock::now() - launchTime;
                std::printf("First prefab frame from launch: %.2f ms\n",
                            std::chrono::duration<double, std::milli>(elapsed).count());
                reportedPrefabFrame = true;
            }
            if (app.profileTrees && app.streamSmoke) {
                const double nowPresented = glfwGetTime();
                const double ms = (nowPresented - lastPresent) * 1000;
                lastPresent = nowPresented;
                intervals.push_back(ms);
                if (app.lastSmokeStep >= 0) movementMaxMs = std::max(movementMaxMs, ms);
                if (firstTileMs < 0 && visibleTerrain)
                    firstTileMs = (nowPresented - streamBegin) * 1000;
                if(firstTreeMs<0 && visibleTree) firstTreeMs=(nowPresented-streamBegin)*1000;
                if(settledForestMs<0 && loaded) settledForestMs=(nowPresented-streamBegin)*1000;
            }
            if (app.profileTrees && loaded && measured >= 24 && measured < app.smokeFrames) {
                settledRebuilds += app.clumpCache.revision - oldRevision;
                settledUploads += app.renderer.clumpUploads - oldUploads;
                const auto& r = app.renderer.frameCpu;
                const double stages[] = {frameWallMs, (streamStart - frameStart)*1000,
                    (visibilityStart - streamStart)*1000, (overlayStart - visibilityStart)*1000,
                    (drawStart - overlayStart)*1000, r.waitMs, r.recordMs, r.submitMs, r.presentMs,
                    app.renderer.sceneMs, app.renderer.cardMs};
                auto& samples = profileSamples;
                for (size_t s = 0; s < samples.size(); ++s) samples[s].push_back(stages[s]);
            }

            if (editStart) {
                app.renderer.waitIdle();
                editTimes.push_back(1000.0 * (glfwGetTime() - editStart));
            }

            ++frames;
            if (now - titleTime > 0.5) {
                char title[384];
                std::snprintf(title, sizeof(title),
                              "MineCraftSDF  |  %s %s  |  %s  |  %d fps  |  SDF %.1f ms  |  %s",
                              kOperationNames[(int)e.op], kPrimitiveNames[(int)e.shape],
                              materialModeName(app.materialMode), int(frames / (now - titleTime)),
                              e.land.lastSdfBuildMs(), loaded ? "Ready" : "Streaming");
                glfwSetWindowTitle(app.window, title);
                titleTime = now;
                frames = 0;
            }

            if (app.smokeFrames && loaded) {
                if (measured++) measuredSeconds += dt;
                if (measured == app.smokeFrames && !app.screenshotPath.empty())
                    app.renderer.requestScreenshot(app.screenshotPath); // drawn by the final frame
                if (measured > app.smokeFrames) {
                    if (app.treeLab.open && app.treeLab.prefabs.open) app.treeLab.prefabs.printStats();
                    std::printf("MineCraftSDF smoke: %d steady frames, %.2f ms/frame, %d SDF chunks active (last CUDA build %.2f ms, %d tris).\n",
                                measured - 1, 1000.0 * measuredSeconds / (measured - 1),
                                e.land.totalSDFChunks(), e.land.lastSdfBuildMs(), e.land.lastSdfTris());
                    if (!intervals.empty()) {
                        std::printf("Forest arrival: layout=%d first_tree_ms=%.2f settled_ms=%.2f first_from_launch_ms=%.2f catalog_setup_ms=%.2f skeleton_builds=%zu\n",
                            int(layout),firstTreeMs,settledForestMs,setupFromLaunch+firstTreeMs,forestSetupMs,app.world.trees.builds());
                        std::sort(intervals.begin(), intervals.end());
                        auto over = [&](double ms) { return size_t(intervals.end() - std::upper_bound(intervals.begin(), intervals.end(), ms)); };
                        std::printf("Source profile: backend=%s first_ms=%.2f frames=%zu p99_ms=%.2f max_ms=%.2f move_max_ms=%.2f over16=%zu over33=%zu\n",
                            app.sourceJobs ? "cuda" : "cpu", firstTileMs, intervals.size(),
                            intervals[size_t(std::ceil(.99 * intervals.size()))-1], intervals.back(),
                            movementMaxMs, over(1000./60), over(1000./30));
                    }
                    if (app.profileTrees) {
                        std::printf("Sampled steady frames: %llu clump repacks, %llu instance uploads.\n",
                                    (unsigned long long)settledRebuilds, (unsigned long long)settledUploads);
                        size_t cards = 0;
                        for (const auto& item : drawItems) {
                            if (!item.selectCards) cards += item.mesh->cutoutIndexCount / 3;
                            else for (const auto& r : item.visibleCards) cards += r.count / 3;
                        }
                        if (showClumps) {
                            size_t nearCount = 0, farCount = 0, instanceTris = 0;
                            for (size_t i = 0; i < app.clumpBatches.size(); ++i) {
                                const auto& batch = app.clumpBatches[i];
                                for (auto range : batch.visible) {
                                    (i % 2 ? farCount : nearCount) += range.count;
                                    instanceTris += size_t(range.count) * batch.indexCount / 3;
                                }
                            }
                            cards += instanceTris;
                            std::printf("Instanced %zu trees, %zu full and %zu sparse clumps (%zu tris).\n",
                                        app.clumpCache.visibleTrees, nearCount, farCount, instanceTris);
                        }
                        if(fp.forest) for(const auto& b:fp.forest->draws) cards+=size_t(b.count)*b.mesh->cutoutIndexCount/3;
                        std::printf("Card tris %zu, chunk builds %u.\n", app.drawLeafCards ? cards : 0, app.remeshes);
                    }
                    if (!profileSamples[0].empty()) {
                        auto& times = profileSamples;
                        std::printf("Profile (%zu frames)\n", times[0].size());
                        const char* names[] = {"frame", "input/editor", "stream scan", "visibility/LOD", "overlay/UI",
                                               "fence/acquire/retire", "command recording", "queue submit", "present",
                                               "GPU scene", "GPU leaf cards"};
                        for (size_t s = 0; s < times.size(); ++s) {
                            auto& samples = times[s];
                            std::sort(samples.begin(), samples.end());
                            std::printf("  %-20s median %.3f ms  p95 %.3f ms\n", names[s],
                                        samples[samples.size()/2], samples[(samples.size()-1)*95/100]);
                        }
                    }
                    if (app.profileTrees) {
                        size_t drawCalls = 0;
                        for (const auto& item : drawItems) {
                            drawCalls += item.mesh->indexCount != 0;
                            if (app.drawLeafCards && item.mesh->cutoutIndexCount)
                                drawCalls += item.selectCards ? item.visibleCards.size() : 1;
                        }
                        if (showClumps) for (const auto& batch : app.clumpBatches) drawCalls += batch.visible.size();
                        if(fp.forest) {
                            for(const auto& b:fp.forest->draws) {
                                drawCalls+=b.mesh->indexCount!=0;
                                drawCalls+=app.drawLeafCards && b.mesh->cutoutIndexCount!=0;
                            }
                            std::printf("Forest instances: %zu in %zu variant/LOD batches\n",
                                        fp.forest->transforms.size(),fp.forest->draws.size());
                        }
                        std::printf("Terrain and foliage draws: %zu\n", drawCalls);
                    }
                    if (!editTimes.empty()) {
                        std::sort(editTimes.begin(), editTimes.end());
                        std::printf("Live cross-chunk SDF cutter edit through Vulkan GPU frame: median %.2f ms, p95 %.2f ms.\n",
                                    editTimes[editTimes.size() / 2],
                                    editTimes[(size_t)(0.95 * (editTimes.size() - 1))]);
                    }
                    if(app.terrainGpu)std::printf("Resident terrain: %llu batches, %llu input bytes uploaded, %llu count bytes read back, 0 geometry bytes read back.\n",
                        (unsigned long long)app.terrainGpu->batches,(unsigned long long)app.terrainGpu->uploadedBytes,(unsigned long long)app.terrainGpu->readbackBytes);
                    std::fflush(stdout);
                    glfwSetWindowShouldClose(app.window, 1);
                }
            }
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "Fatal: %s\n", ex.what());
        exitCode = 1;
    }

    app.treeLab.prefabs.release(app.renderer);
    app.forest.release(app.renderer);
    app.sourceJobs.reset();
    releaseWorld(app);
    app.renderer.shutdown();
    glfwDestroyWindow(app.window);
    glfwTerminate();
    return exitCode;
}
