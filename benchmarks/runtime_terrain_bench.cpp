#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include "renderer.h"
#include "terrain_gpu.h"
#include "terrain_mesh.h"
#include "sdf_world.h"
#include "sdf_scenes.h"
#include "sprites.h"
#include "textures.h"
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_vulkan.h"
#include "../tests/terrain_mining_fixture.h"
#include "../tests/source_jobs_fixture.h"
#include "../tests/forest_fixture.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Clock=std::chrono::steady_clock;
static double elapsed(Clock::time_point start){return std::chrono::duration<double,std::milli>(Clock::now()-start).count();}
static double percentile(std::vector<double> values,double p){std::sort(values.begin(),values.end());return values[size_t(p*(values.size()-1))];}

int main(int argc,char** argv) {
    Renderer renderer;SDFLandscape land;std::unique_ptr<GpuTerrain> gpu;
    GLFWwindow* window=nullptr;int result=0;
    try {
        if (argc == 2 && std::string(argv[1]) == "--bench-source-tile") {
            // Same hillside tile and one-chunk halo as the first interactive frame.
            std::vector<SourceJobs::Coord> coords;
            for (int z = -21; z <= -16; ++z)
                for (int x = -1; x <= 4; ++x) coords.emplace_back(x,z);
            SourceJobs queue;
            for (int pass = 0; pass < 8; ++pass) {
                for (int order = 0; order < 2; ++order) {
                    const bool cuda = (pass + order) % 2 != 0;
                    World world;
                    auto start = Clock::now();
                    if (cuda) {
                        queue.submit(world, coords);
                        std::vector<std::unique_ptr<Chunk>> ready;
                        while (!queue.poll(ready)) std::this_thread::yield();
                        for (auto& c : ready) world.insertGenerated(std::move(c));
                    } else {
                        for (auto [x,z] : coords) world.generate(x,z);
                    }
                    std::printf("Source tile: pass=%d backend=%s ms=%.2f\n",
                                pass, cuda ? "cuda" : "cpu", elapsed(start));
                }
            }
            return 0;
        }
        if (argc == 2 && std::string(argv[1]) == "--check-source-jobs") {
            checkSourceJobs();
            return 0;
        }
        if(argc==3 && std::string(argv[1])=="--check-prefab-forest") {
            auto catalog=std::make_unique<TreePrefabs::Library>();
            TreePrefabs::loadLibrary(*catalog,argv[2]);
            checkSourceJobs(catalog.get());
            checkForestEdits(*catalog,land);
            return 0;
        }
        std::string backend=argc>1?argv[1]:"gpu64",scene=argc>2?argv[2]:"hillside";
        int repeats=argc>3?std::atoi(argv[3]):30;
        bool validate=argc>4&&std::string(argv[4])=="--validate";
        bool useGPU=backend=="gpu64";
        if((!useGPU&&backend!="cpu16")||repeats<1||(scene!="hillside"&&scene!="mountain"&&scene!="showcase"&&scene!="mining"&&scene!="cache"))throw std::runtime_error("Usage: RuntimeTerrainBench cpu16|gpu64 hillside|mountain|showcase|mining|cache [repetitions] [--validate]");
        if(scene=="cache"&&!useGPU)throw std::runtime_error("The cache regression requires gpu64");
        if(!glfwInit())throw std::runtime_error("GLFW init failed");
        glfwWindowHint(GLFW_CLIENT_API,GLFW_NO_API);glfwWindowHint(GLFW_VISIBLE,GLFW_FALSE);
        window=glfwCreateWindow(960,540,"Terrain runtime benchmark",nullptr,nullptr);
        if(!window)throw std::runtime_error("Cannot create benchmark window");
        renderer.init(window,generateClassicTextures(),TEX_SIZE,CLASSIC_LAYER_COUNT,loadSprites(),SPRITE_SIZE,SPRITE_COUNT,useGPU);
        renderer.setVsync(false);
        int originX=scene=="mountain"?-64:0,originZ=scene=="mountain"?-384:-320;
        if(scene=="mining"){originX=-128;originZ=-448;}
        if(scene=="cache"){originX=-64;originZ=-384;land.terrain.settings.legacyTrees=true;}
        int area=128;
        if(scene=="showcase")land.setState(createShowcaseScene(std::floor(terrainHeight(16,-300))));
        std::vector<Vertex> vertices;std::vector<uint32_t> indices;std::vector<DrawItem> items;
        auto frame=[&](int x0,int z0) {
            FrameParams fp;fp.camPos={float(x0+64),terrainHeight(float(x0+64),float(z0+64))+65.f,float(z0+area+70)};
            Vec3 target{float(x0+64),terrainHeight(float(x0+64),float(z0+64)),float(z0+64)};
            fp.viewProj=perspective(1.2f,renderer.aspect(),.1f,900.f)*lookDir(fp.camPos,normalize(target-fp.camPos),{0,1,0});
            fp.sunDir=normalize({.45f,.8f,.32f});fp.skyColor={.36f,.58f,.88f};fp.fogStart=500;fp.fogEnd=800;
            glfwPollEvents();ImGui_ImplVulkan_NewFrame();ImGui_ImplGlfw_NewFrame();ImGui::NewFrame();ImGui::Render();
            renderer.drawFrame(fp,items,{},{});renderer.waitIdle();
        };
        frame(originX,originZ); // apply uncapped presentation before timing
        auto rebuild=[&](int x0,int z0,bool force) {
            for(auto it=land.terrain.chunks.begin();it!=land.terrain.chunks.end();) {
                auto& c=*it->second;
                if(c.cx*16<x0-16||c.cz*16<z0-16||c.cx*16>=x0+area+16||c.cz*16>=z0+area+16) {
                    renderer.destroyMesh(c.mesh);it=land.terrain.chunks.erase(it);
                }else ++it;
            }
            for(int z=z0-16;z<z0+area+16;z+=16)for(int x=x0-16;x<x0+area+16;x+=16)
                land.prepareTerrainChunk(*land.terrain.generate(x>>4,z>>4));
            std::vector<std::pair<int,int>> targets,jobs;
            if(useGPU) {
                for(int z=z0;z<z0+area;z+=64)for(int x=x0;x<x0+area;x+=64) {
                    targets.push_back({x>>6,z>>6});bool dirty=force||!gpu->contains(x>>6,z>>6);
                    for(int dz=0;dz<4;++dz)for(int dx=0;dx<4;++dx)dirty|=land.terrain.find((x>>4)+dx,(z>>4)+dz)->dirty;
                    if(dirty)jobs.push_back(targets.back());
                }
                gpu->retain(renderer,targets);
                gpu->build(land,renderer,jobs);
            }
            for(int z=z0;z<z0+area;z+=16)for(int x=x0;x<x0+area;x+=16) {
                auto& c=*land.terrain.find(x>>4,z>>4);
                if(!useGPU||land.isSDFChunk(c.cx,c.cz)) {
                    if(force||c.dirty||!c.mesh) {
                        land.mesh(c,vertices,indices);renderer.destroyMesh(c.mesh);c.mesh=renderer.createMesh(vertices,indices);
                    }
                    c.terrainResident=false;
                }else {
                    if(force||c.dirty||!c.terrainResident) {
                        TerrainMesh::meshGeneratedTrees(land.terrain,c,vertices,indices);
                        renderer.destroyMesh(c.mesh);c.mesh=renderer.createMesh(vertices,indices);
                    }
                    c.terrainResident=true;
                }
                c.dirty=c.urgent=false;
            }
            items.clear();
            for(int z=z0;z<z0+area;z+=16)for(int x=x0;x<x0+area;x+=16) {
                auto& c=*land.terrain.find(x>>4,z>>4);if(c.mesh)items.push_back({c.mesh,{float(x),0,float(z)}});
            }
            if(gpu)for(auto tile:gpu->tiles())if(tile.mesh)items.push_back({tile.mesh,{float(tile.x*64),0,float(tile.z*64)}});
        };
        auto measure=[&](const char* name,const std::vector<double>& values) {
            printf("RESULT,%s,%s,%s,%zu,%.6f,%.6f,%zu\n",backend.c_str(),scene.c_str(),name,values.size(),percentile(values,.5),percentile(values,.95),items.size());
            for(size_t i=0;i<values.size();++i)printf("SAMPLE,%s,%s,%s,%zu,%.6f\n",backend.c_str(),scene.c_str(),name,i,values[i]);
            fflush(stdout);
        };
        auto start=Clock::now();
        if(useGPU){gpu=std::make_unique<GpuTerrain>(scene=="cache"?2:12);gpu->validate=validate;}
        rebuild(originX,originZ,false);frame(originX,originZ);measure("initial_load",{elapsed(start)});
        if(scene=="cache") {
            auto meshAt=[&](int x,int z)->const Mesh* {
                for(auto tile:gpu->tiles())if(tile.x==x&&tile.z==z)return tile.mesh;
                return nullptr;
            };
            const Mesh* original=meshAt(originX>>6,originZ>>6);
            if(!original)throw std::runtime_error("Cache regression requires an initial resident mesh");
            area=192;rebuild(originX,originZ,false);frame(originX,originZ);
            if(meshAt(originX>>6,originZ>>6)!=original)
                throw std::runtime_error("Growing the input cache replaced an unchanged resident mesh");
            uint64_t uploaded=gpu->uploadedBytes;
            rebuild(originX,originZ,true);frame(originX,originZ);
            if(gpu->uploadedBytes!=uploaded)
                throw std::runtime_error("An unchanged expanded world lost its resident input data");
            area=64;rebuild(originX,originZ,false);frame(originX,originZ);
            rebuild(originX-5*64,originZ-3*64,false);frame(originX-5*64,originZ-3*64);
            area=192;rebuild(originX,originZ,false);frame(originX,originZ);
            fprintf(stderr,"PASS input cache growth, preserved meshes, residency, shrink, negative coordinates and reload\n");
        } else if(scene=="mining") {
            auto probe=TerrainMiningFixture::findNaturalUndercut(land,originX,originZ,area);
            int nx=probe.x+probe.dx,nz=probe.z+probe.dz;
            for(int y=probe.y-1;y<=probe.y+1;++y)land.setVoxelEdit(nx,y,nz,AIR);
            if(!TerrainMiningFixture::sourceWallExists(land,probe.x,probe.z,probe.dx,probe.dz,float(probe.y)+.5f))
                throw std::runtime_error("Natural mountain excavation has no enclosing wall");
            rebuild(originX,originZ,false);frame(originX,originZ);
            for(int y=probe.y-1;y<=probe.y+1;++y)land.setVoxelEdit(nx,y,nz,STONE);
            rebuild(originX,originZ,false);frame(originX,originZ);
            // Put the same stretched-cap geometry exactly at both negative
            // 64-block boundaries. CPU probes establish the required faces;
            // --validate compares the resident CUDA output against that core.
            land.setState({});TerrainMiningFixture::flattenLoadedWorld(land.terrain);
            int x=originX+63,z=originZ+63;
            TerrainMiningFixture::stretchCap(land.terrain,x,z);
            land.setVoxelEdit(x+1,7,z,AIR);land.setVoxelEdit(x,7,z+1,AIR);
            if(!TerrainMiningFixture::sourceWallExists(land,x,z,1,0)||!TerrainMiningFixture::sourceWallExists(land,x,z,0,1))
                throw std::runtime_error("Mining at a 64-block boundary has no enclosing wall");
            rebuild(originX,originZ,true);frame(originX,originZ);
            land.setVoxelEdit(x+1,7,z,STONE);land.setVoxelEdit(x,7,z+1,STONE);
            if(TerrainMiningFixture::sourceWallExists(land,x,z,1,0)||TerrainMiningFixture::sourceWallExists(land,x,z,0,1))
                throw std::runtime_error("Refilling the boundary excavation left internal walls");
            rebuild(originX,originZ,false);frame(originX,originZ);
            fprintf(stderr,"PASS mountain mining walls, retained caps, refill and negative 64-block boundaries\n");
        } else {
        std::vector<double> bulk,edits,streaming,steady;
        uint64_t residentUploads=gpu?gpu->uploadedBytes:0;
        for(int k=-3;k<repeats;++k) {
            start=Clock::now();rebuild(originX,originZ,true);frame(originX,originZ);
            if(k>=0)bulk.push_back(elapsed(start));
        }
        measure("full_remesh",bulk);
        if(gpu && gpu->uploadedBytes!=residentUploads)throw std::runtime_error("Unchanged terrain was unnecessarily uploaded again");
        for(int k=-3;k<repeats;++k) {
            int x=originX+63,z=originZ+48,y=int(terrainHeight(float(x),float(z)))+4;
            start=Clock::now();
            land.setVoxelEdit(x,y,z,(k&1)?BRICK:AIR);land.setVoxelEdit(x+1,y,z,(k&1)?BRICK:AIR);
            land.setTerrainPaint(x+1,z+1,(k&1)?Finish::Snow:Finish::Grass);
            rebuild(originX,originZ,false);frame(originX,originZ);
            if(k>=0)edits.push_back(elapsed(start));
        }
        measure("cross_64_border_edit",edits);
        if(gpu && gpu->uploadedBytes==residentUploads)throw std::runtime_error("Terrain edits did not update resident input data");
        // Exercise promotion and demotion in the real SDF/GPU split, including
        // the new seam skirts and input cache updates. Not part of timed edits.
        if(validate) {
            auto p=makeDefaultSDF(SDF_SPHERE,{float(originX+64),terrainHeight(float(originX+64),float(originZ+48))+2,float(originZ+48)},STONE,SDF_UNION);
            p.id=10000;land.updatePrimitive(p);rebuild(originX,originZ,false);frame(originX,originZ);
            land.removePrimitive(p.id);rebuild(originX,originZ,false);frame(originX,originZ);
        }
        for(int k=1;k<=6;++k) {
            start=Clock::now();rebuild(originX+k*64,originZ,false);frame(originX+k*64,originZ);
            streaming.push_back(elapsed(start));
        }
        measure("stream_64_blocks",streaming);
        for(int k=-3;k<repeats;++k) {
            start=Clock::now();frame(originX+6*64,originZ);
            if(k>=0)steady.push_back(elapsed(start));
        }
        measure("steady_frame",steady);
        // Return to the original coordinates to test eviction/reload identity.
        if(validate){rebuild(originX,originZ,false);frame(originX,originZ);}
        }
        if(gpu)printf("COUNTERS,batches=%llu,input_upload_bytes=%llu,count_readback_bytes=%llu,geometry_readback=%s\n",(unsigned long long)gpu->batches,(unsigned long long)gpu->uploadedBytes,(unsigned long long)gpu->readbackBytes,validate?"validation-only":"0");
        fflush(stdout);
        fprintf(stderr,"PASS %s %s%s\n",backend.c_str(),scene.c_str(),validate?" geometry, masks, borders, edits, promotion/demotion and reload validated":"");
    }catch(const std::exception& ex){fprintf(stderr,"FAIL: %s\n",ex.what());result=1;}
    if(gpu)gpu->clear(renderer);
    for(auto& kv:land.terrain.chunks)renderer.destroyMesh(kv.second->mesh);
    renderer.shutdown();if(window)glfwDestroyWindow(window);glfwTerminate();return result;
}
