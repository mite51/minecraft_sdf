#pragma once

#include "sdf_world.h"
#include "terrain_mesh.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace TerrainMiningFixture {

// A mountain cap can represent solid rock from y=5 to y=10 in one column,
// beside an ordinary column with its cap at y=9. Mining y=7 in the latter
// must expose the former's side, even though their top edge heights agree.
inline void flattenLoadedWorld(World& world) {
    for(auto& kv:world.chunks) {
        auto& c=*kv.second;
        c.blocks.assign(CHUNK_SIZE*CHUNK_SIZE*CHUNK_HEIGHT,AIR);
        std::fill(std::begin(c.cornerH),std::end(c.cornerH),10.f);
        std::fill(std::begin(c.shapedY),std::end(c.shapedY),int16_t(9));
        std::fill(std::begin(c.mountain),std::end(c.mountain),true);
        std::fill(std::begin(c.finish),std::end(c.finish),uint8_t(2));
        for(int z=0;z<16;++z)for(int x=0;x<16;++x)for(int y=0;y<=9;++y)c.set(x,y,z,STONE);
        ++c.revision;c.dirty=true;
    }
}

inline void stretchCap(World& world,int x,int z) {
    auto& c=*world.find(x>>4,z>>4);
    c.shapedY[(z&15)*16+(x&15)]=5;
    for(int y=6;y<=9;++y)c.set(x&15,y,z&15,AIR);
    ++c.revision;c.dirty=true;
}

inline bool hasWallAt(const std::vector<Vertex>& vertices,const std::vector<uint32_t>& indices,
                      Vec3 point,Vec3 outward) {
    for(size_t i=0;i<indices.size();i+=3) {
        auto position=[&](uint32_t k){const auto& p=vertices[k].pos;return Vec3{p[0],p[1],p[2]};};
        Vec3 a=position(indices[i]),b=position(indices[i+1]),c=position(indices[i+2]);
        Vec3 u=b-a,v=c-a,n=cross(u,v),p=point-a;
        if(dot(n,outward)<=1e-6f||std::fabs(dot(n,p))>1e-4f)continue;
        float uu=dot(u,u),uv=dot(u,v),vv=dot(v,v),pu=dot(p,u),pv=dot(p,v);
        float determinant=uu*vv-uv*uv;if(determinant<1e-8f)continue;
        float s=(pu*vv-pv*uv)/determinant,t=(pv*uu-pu*uv)/determinant;
        if(s>=-1e-5f&&t>=-1e-5f&&s+t<=1.f+1e-5f)return true;
    }
    return false;
}

inline bool sourceWallExists(SDFLandscape& land,int x,int z,int dx,int dz,float height=7.5f) {
    std::vector<Vertex> vertices;std::vector<uint32_t> indices;
    auto& c=*land.terrain.find(x>>4,z>>4);
    TerrainMesh::meshChunk(land.terrain,c,vertices,indices);
    Vec3 point{float(x&15)+.5f+.5f*dx,height,float(z&15)+.5f+.5f*dz};
    return hasWallAt(vertices,indices,point,{float(dx),0,float(dz)});
}

inline void checkCpuUndercuts() {
    for(int root:{-1,15,63})for(auto direction:{std::pair<int,int>{1,0},{-1,0},{0,1},{0,-1}}) {
        SDFLandscape land;int cx=root>>4,cz=root>>4;
        for(int z=cz-2;z<=cz+2;++z)for(int x=cx-2;x<=cx+2;++x)land.terrain.generate(x,z);
        flattenLoadedWorld(land.terrain);stretchCap(land.terrain,root,root);
        int nx=root+direction.first,nz=root+direction.second;
        land.setVoxelEdit(nx,7,nz,AIR);
        if(!sourceWallExists(land,root,root,direction.first,direction.second))
            throw std::runtime_error("Mining beneath a neighboring mountain cap leaves a missing rock wall");
        // The same wall must close a taller excavation without removing the cap.
        land.setVoxelEdit(nx,8,nz,AIR);
        land.setVoxelEdit(nx,6,nz,AIR);
        if(!sourceWallExists(land,root,root,direction.first,direction.second))
            throw std::runtime_error("Deep mountain excavation lost its neighboring rock wall");
        for(int y=6;y<=8;++y) {
            if(!sourceWallExists(land,root,root,direction.first,direction.second,float(y)+.5f))
                throw std::runtime_error("A level of the mined mountain wall is missing");
            land.setVoxelEdit(nx,y,nz,STONE);
        }
        if(sourceWallExists(land,root,root,direction.first,direction.second))
            throw std::runtime_error("Refilling the excavation did not hide the internal mountain wall");
    }
}

struct Probe { int x,z,dx,dz,y; };

inline Probe findNaturalUndercut(SDFLandscape& land,int x0,int z0,int size) {
    struct Side {int dx,dz,a,b;};
    const Side sides[]={{1,0,1,3},{-1,0,0,2},{0,1,2,3},{0,-1,0,1}};
    for(int z=z0+1;z<z0+size-1;++z)for(int x=x0+1;x<x0+size-1;++x) {
        auto* c=land.terrain.find(x>>4,z>>4);
        int sy=c->shapedY[(z&15)*16+(x&15)];
        if(sy<1||!c->mountain[(z&15)*16+(x&15)])continue;
        for(const auto& side:sides) {
            int nx=x+side.dx,nz=z+side.dz;
            auto* nc=land.terrain.find(nx>>4,nz>>4);
            int nsy=nc->shapedY[(nz&15)*16+(nx&15)];
            int y=sy+1;
            if(nsy<sy+3||nc->get(nx&15,y,nz&15)==AIR)continue;
            auto shape=land.terrain.columnShape(x,z);
            if(sy+std::min(shape.h[side.a],shape.h[side.b])>float(y+1)+.01f)
                return {x,z,side.dx,side.dz,y};
        }
    }
    throw std::runtime_error("No steep mountain undercut candidate found");
}

inline void checkNaturalUndercut() {
    SDFLandscape land;
    for(int z=-464;z<-304;z+=16)for(int x=-144;x<16;x+=16)land.terrain.generate(x>>4,z>>4);
    auto p=findNaturalUndercut(land,-128,-448,128);
    land.setVoxelEdit(p.x+p.dx,p.y,p.z+p.dz,AIR);
    if(!sourceWallExists(land,p.x,p.z,p.dx,p.dz,float(p.y)+.5f))
        throw std::runtime_error("Mining the generated alpine mountain leaves a missing rock wall");
    std::printf("  Alpine mining reproduction: mined (%d,%d,%d), exposed cap at (%d,%d)\n",p.x+p.dx,p.y,p.z+p.dz,p.x,p.z);
}
}
