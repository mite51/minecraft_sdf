#include "terrain_gpu.h"
#include "sdf_world.h"
#include "renderer.h"
#include <cuda_runtime.h>
#include <cub/device/device_scan.cuh>
#include <array>
#include <algorithm>
#include <climits>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>

#define BENCH_CHUNK_SIZE 64
#define TERRAIN_RESIDENT_RUNTIME
#define HD __host__ __device__
#define SINK_HD HD
#include "terrain_bench_core.inl"
static_assert(sizeof(Vertex)==32,"Resident Vulkan terrain requires 32-byte vertices");

namespace {
void check(cudaError_t e) {if(e!=cudaSuccess)throw std::runtime_error(std::string("GPU terrain: ")+cudaGetErrorString(e));}
template<class T> struct DeviceBuffer {
    T* p=nullptr;size_t capacity=0;
    ~DeviceBuffer(){if(p)cudaFree(p);}
    void reserve(size_t n) {
        if(n<=capacity)return;
        T* next=nullptr;check(cudaMalloc(&next,n*sizeof(T)));
        if(p)cudaFree(p);p=next;capacity=n;
    }
    void swap(DeviceBuffer& other) noexcept {
        std::swap(p,other.p);std::swap(capacity,other.capacity);
    }
};
struct Counts {
    uint32_t v=0,i=0;
    HD Counts operator+(Counts b) const {return {v+b.v,i+b.i};}
};
template<class T,bool Emit> struct Sink {
    T* p;uint32_t base,count=0;
    __device__ uint32_t size()const{return base+count;}
    __device__ void push_back(const T& value){if constexpr(Emit)p[base+count]=value;++count;}
};
template<class T> struct HostSink {
    std::vector<T>* p;
    HD size_t size()const {
#ifndef __CUDA_ARCH__
        return p->size();
#else
        asm("trap;");return 0;
#endif
    }
    HD void push_back(const T& v) {
#ifndef __CUDA_ARCH__
        p->push_back(v);
#else
        asm("trap;");
#endif
    }
};
__global__ void initSlots(Bench::Chunk* slots,int n) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t<n){slots[t].cx=INT_MIN;slots[t].cz=INT_MIN;}
}
template<bool Emit> __global__ void meshColumns(Bench::World w,const int* jobs,int columns,
                                               Counts* counts,const Counts* offsets,Vertex* v,uint32_t* i) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=columns)return;
    Counts base{};if constexpr(Emit)base=offsets[t];
    Sink<Vertex,Emit> vs{v,base.v};Sink<uint32_t,Emit> is{i,base.i};
    Bench::meshColumn(w,w.chunks[jobs[t/4096]],t%64,(t/64)%64,vs,is);
    if constexpr(!Emit)counts[t]={vs.count,is.count};
}
__global__ void gatherCounts(const Counts* offsets,Counts* totals,int jobs) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<=jobs)totals[t]=offsets[t*4096];
}
}

struct GpuTerrain::Impl {
    struct Version {uint64_t identity=0,revision=0;};
    int width;
    // Allocate source snapshots only as tiles arrive. Reserving/growing the
    // index grid must not zero or copy hundreds of MB on the render thread.
    std::vector<std::unique_ptr<Bench::Chunk>> host;
    std::vector<std::array<Version,16>> versions;
    DeviceBuffer<Bench::Chunk> chunks;
    DeviceBuffer<int> jobs;
    DeviceBuffer<Counts> counts,offsets,totals;
    DeviceBuffer<char> scanScratch;
    std::map<std::pair<int,int>,Mesh*> meshes;
    explicit Impl(int w):width(w),host(size_t(w)*w),versions(size_t(w)*w) {
        chunks.reserve(host.size());
        initSlots<<<(int(host.size())+127)/128,128>>>(chunks.p,int(host.size()));
        check(cudaGetLastError());
    }
    static int slotAt(int x,int z,int w){return ((z%w+w)%w)*w+(x%w+w)%w;}
    int slot(int x,int z)const{return slotAt(x,z,width);}
    void ensureCapacity(const World& world) {
        if(world.chunks.empty())return;
        int minX=INT_MAX,minZ=INT_MAX,maxX=INT_MIN,maxZ=INT_MIN;
        for(const auto& kv:world.chunks) {
            int x=kv.second->cx>>2,z=kv.second->cz>>2;
            minX=std::min(minX,x);maxX=std::max(maxX,x);
            minZ=std::min(minZ,z);maxZ=std::max(maxZ,z);
        }
        // Modulo slots are unique when the grid covers the complete loaded
        // coordinate span, including partially populated halo tiles.
        int required=std::max(maxX-minX+1,maxZ-minZ+1);
        if(required<=width)return;
        int nextWidth=std::max(required,width+std::max(1,width/2));
        size_t nextSize=size_t(nextWidth)*nextWidth;
        std::vector<std::unique_ptr<Bench::Chunk>> nextHost(nextSize);
        std::vector<std::array<Version,16>> nextVersions(nextSize);
        DeviceBuffer<Bench::Chunk> nextChunks;nextChunks.reserve(nextSize);
        initSlots<<<(int(nextSize)+127)/128,128>>>(nextChunks.p,int(nextSize));
        check(cudaGetLastError());
        std::set<std::pair<int,int>> live;
        for(const auto& kv:world.chunks)live.insert({kv.second->cx>>2,kv.second->cz>>2});
        for(size_t old=0;old<host.size();++old) {
            if(!host[old])continue;
            const auto& c=*host[old];
            if(c.cx==INT_MIN||!live.count({c.cx,c.cz}))continue;
            int next=slotAt(c.cx,c.cz,nextWidth);
            nextVersions[next]=versions[old];
            check(cudaMemcpy(nextChunks.p+next,chunks.p+old,sizeof(Bench::Chunk),cudaMemcpyDeviceToDevice));
        }
        for(auto& cached:host)if(cached&&live.count({cached->cx,cached->cz})) {
            int next=slotAt(cached->cx,cached->cz,nextWidth);
            nextHost[next]=std::move(cached);
        }
        // Input buffers are private to CUDA; rendered meshes own independent
        // Vulkan allocations and remain valid during the cache replacement.
        // Commit only after allocation and copies succeed, keeping live data
        // and revision tracking resident instead of forcing a full re-upload.
        host.swap(nextHost);versions.swap(nextVersions);chunks.swap(nextChunks);
        width=nextWidth;
    }
    void sync(SDFLandscape& land,uint64_t& uploaded) {
        ensureCapacity(land.terrain);
        std::vector<bool> changed(host.size(),false);
        std::map<int,std::pair<int,int>> occupied;
        for(auto& kv:land.terrain.chunks) {
            auto& c=*kv.second;land.prepareTerrainChunk(c);
            int x=c.cx>>2,z=c.cz>>2,s=slot(x,z);
            auto key=std::make_pair(x,z);
            auto [it,inserted]=occupied.emplace(s,key);
            if(!inserted&&it->second!=key)throw std::runtime_error("GPU terrain input cache is too small for loaded world");
            if(!host[s]) {
                host[s]=std::unique_ptr<Bench::Chunk>(new Bench::Chunk);
                host[s]->cx=INT_MIN;host[s]->cz=INT_MIN;
            }
            auto& b=*host[s];
            if(b.cx!=x||b.cz!=z) {
                std::memset(&b,0,sizeof(b));b.cx=x;b.cz=z;
                std::fill(std::begin(b.shapedY),std::end(b.shapedY),int16_t(-1));
                versions[s]={};changed[s]=true;
            }
            int lx=(c.cx&3)*16,lz=(c.cz&3)*16,part=(c.cz&3)*4+(c.cx&3);
            uint16_t mask=uint16_t(1u<<part);
            bool enabled=!land.isSDFChunk(c.cx,c.cz);
            if(bool(b.enabledMask&mask)!=enabled) {
                b.enabledMask=enabled?uint16_t(b.enabledMask|mask):uint16_t(b.enabledMask&~mask);changed[s]=true;
            }
            auto& version=versions[s][part];
            if(version.identity==c.identity&&version.revision==c.revision)continue;
            for(int y=0;y<128;++y)for(int row=0;row<16;++row)
                std::memcpy(b.blocks+(y*64+lz+row)*64+lx,c.blocks.data()+(y*16+row)*16,16);
            for(int row=0;row<16;++row)for(int col=0;col<16;++col) {
                int src=row*16+col,dst=(lz+row)*64+lx+col;
                b.shapedY[dst]=c.shapedY[src];b.finish[dst]=c.finish[src];b.mountain[dst]=c.mountain[src];
            }
            for(int row=0;row<=16;++row)
                std::memcpy(b.cornerH+(lz+row)*65+lx,c.cornerH+row*17,17*sizeof(float));
            version={c.identity,c.revision};changed[s]=true;
        }
        for(size_t s=0;s<changed.size();++s)if(changed[s]) {
            check(cudaMemcpy(chunks.p+s,host[s].get(),sizeof(Bench::Chunk),cudaMemcpyHostToDevice));
            uploaded+=sizeof(Bench::Chunk);
        }
    }
};
GpuTerrain::GpuTerrain(int width):impl(std::make_unique<Impl>(width)){}
GpuTerrain::~GpuTerrain()=default;
bool GpuTerrain::contains(int x,int z)const{return impl->meshes.count({x,z})!=0;}
std::vector<GpuTerrain::Tile> GpuTerrain::tiles()const {
    std::vector<Tile> out;
    for(auto& kv:impl->meshes)out.push_back({kv.first.first,kv.first.second,kv.second});return out;
}
void GpuTerrain::retain(Renderer& renderer,const std::vector<std::pair<int,int>>& tiles) {
    std::set<std::pair<int,int>> keep(tiles.begin(),tiles.end());
    for(auto it=impl->meshes.begin();it!=impl->meshes.end();) {
        if(keep.count(it->first)){++it;continue;}
        renderer.destroyMesh(it->second);it=impl->meshes.erase(it);
    }
}
void GpuTerrain::clear(Renderer& renderer){retain(renderer,{});}
void GpuTerrain::build(SDFLandscape& land,Renderer& renderer,const std::vector<std::pair<int,int>>& tiles) {
    if(tiles.empty())return;
    auto& p=*impl;p.sync(land,uploadedBytes);
    std::vector<int> slots;
    for(auto xy:tiles) {
        int s=p.slot(xy.first,xy.second);
        if(!p.host[s]||p.host[s]->cx!=xy.first||p.host[s]->cz!=xy.second)throw std::runtime_error("GPU terrain target was not generated");
        slots.push_back(s);
    }
    int columns=int(slots.size())*4096;
    p.jobs.reserve(slots.size());p.counts.reserve(columns+1);p.offsets.reserve(columns+1);p.totals.reserve(slots.size()+1);
    check(cudaMemcpy(p.jobs.p,slots.data(),slots.size()*sizeof(int),cudaMemcpyHostToDevice));
    check(cudaMemset(p.counts.p+columns,0,sizeof(Counts)));
    Bench::World w{p.chunks.p,0,0,p.width};w.settings={land.terrain.settings.smoothing,land.terrain.settings.allowRaise};
    meshColumns<false><<<(columns+127)/128,128>>>(w,p.jobs.p,columns,p.counts.p,nullptr,nullptr,nullptr);
    check(cudaGetLastError());
    size_t scratchBytes=0;
    check(cub::DeviceScan::ExclusiveSum(nullptr,scratchBytes,p.counts.p,p.offsets.p,columns+1));
    p.scanScratch.reserve(scratchBytes);
    check(cub::DeviceScan::ExclusiveSum(p.scanScratch.p,scratchBytes,p.counts.p,p.offsets.p,columns+1));
    gatherCounts<<<(int(slots.size())+128)/128,128>>>(p.offsets.p,p.totals.p,int(slots.size()));check(cudaGetLastError());
    std::vector<Counts> totals(slots.size()+1);
    check(cudaMemcpy(totals.data(),p.totals.p,totals.size()*sizeof(Counts),cudaMemcpyDeviceToHost));
    readbackBytes+=totals.size()*sizeof(Counts);
    Counts total=totals.back();
    ResidentMeshBatch batch;
    if(total.i) {
        batch=renderer.createResidentBatch(total.v,total.i);
        meshColumns<true><<<(columns+127)/128,128>>>(w,p.jobs.p,columns,nullptr,p.offsets.p,(Vertex*)batch.cudaVertices,(uint32_t*)batch.cudaIndices);
        check(cudaGetLastError());
        if(validate) {
            std::unique_ptr<Bench::Chunk[]> cpuChunks(new Bench::Chunk[p.host.size()]);
            for(size_t s=0;s<p.host.size();++s) {
                if(p.host[s])cpuChunks[s]=*p.host[s];
                else {cpuChunks[s].cx=INT_MIN;cpuChunks[s].cz=INT_MIN;}
            }
            Bench::World cpu=w;cpu.chunks=cpuChunks.get();
            std::vector<Vertex> reference,actual(total.v);std::vector<uint32_t> indices,actualI(total.i);
            HostSink<Vertex> vs{&reference};HostSink<uint32_t> is{&indices};
            for(int s:slots)for(int z=0;z<64;++z)for(int x=0;x<64;++x)Bench::meshColumn(cpu,cpuChunks[s],x,z,vs,is);
            check(cudaMemcpy(actual.data(),batch.cudaVertices,total.v*sizeof(Vertex),cudaMemcpyDeviceToHost));
            check(cudaMemcpy(actualI.data(),batch.cudaIndices,total.i*sizeof(uint32_t),cudaMemcpyDeviceToHost));
            if(reference.size()!=actual.size()||indices!=actualI)throw std::runtime_error("Resident terrain indices differ from CPU");
            for(size_t i=0;i<actual.size();++i) {
                for(int j=0;j<3;++j)if(!std::isfinite(actual[i].pos[j])||fabsf(reference[i].pos[j]-actual[i].pos[j])>0.0002f)throw std::runtime_error("Resident terrain positions differ from CPU");
                for(int j=0;j<2;++j)if(!std::isfinite(actual[i].uv[j])||fabsf(reference[i].uv[j]-actual[i].uv[j])>0.0002f)throw std::runtime_error("Resident terrain UVs differ from CPU");
                for(int j=0;j<4;++j)if(abs(int(reference[i].normal[j])-int(actual[i].normal[j]))>1)throw std::runtime_error("Resident terrain normals differ from CPU");
                if(std::memcmp(reference[i].blend,actual[i].blend,4)||std::memcmp(reference[i].layers,actual[i].layers,4))throw std::runtime_error("Resident terrain materials differ from CPU");
            }
        }
        cudaExternalSemaphoreSignalParams signal{};
        auto ready=(cudaExternalSemaphore_t)batch.cudaReady;
        check(cudaSignalExternalSemaphoresAsync(&ready,&signal,1));
        // The CPU only waits for completion, never reads the mesh. The exported
        // semaphore supplies visibility and the Vulkan queue ownership acquire.
        check(cudaDeviceSynchronize());
        renderer.publishResidentBatch(batch);
    }
    for(size_t i=0;i<tiles.size();++i) {
        Mesh* next=total.i?renderer.createResidentView(batch,totals[i].i,totals[i+1].i-totals[i].i):nullptr;
        auto [it,inserted]=p.meshes.emplace(tiles[i],nullptr);
        renderer.destroyMesh(it->second);it->second=next;
    }
    ++batches;
}
