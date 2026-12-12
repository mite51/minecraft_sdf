// Headless, production-derived CPU/CUDA terrain meshing comparison.
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "terrain_mesh.h"
#define HD __host__ __device__
#define SINK_HD HD
#include "terrain_bench_core.inl"

static void ck(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> struct Sink {
    T* p; uint32_t base=0, count=0;
    __device__ uint32_t size() const {return base+count;}
    __device__ void push_back(const T& v) {if(p) p[base+count]=v; ++count;}
};
template<class T> struct HostSink {
    std::vector<T>* p;
    HD size_t size() const {
#ifndef __CUDA_ARCH__
        return p->size();
#else
        asm("trap;"); return 0;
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
__global__ void columns(Bench::World w, const int* chunkIds, int n, uint32_t* vc, uint32_t* ic,
                        const uint32_t* vo, const uint32_t* io, Vertex* vs, uint32_t* is) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n) return;
    constexpr int N=BENCH_CHUNK_SIZE;
    const auto& c=w.chunks[chunkIds[t/(N*N)]];
    Sink<Vertex> v{vs,vo?vo[t]:0,0}; Sink<uint32_t> i{is,io?io[t]:0,0};
    Bench::meshColumn(w,c,t%N,(t/N)%N,v,i);
    if(vc) {vc[t]=v.count;ic[t]=i.count;}
}
using Clock=std::chrono::steady_clock;
static FILE* samples=nullptr;
static double ms(Clock::time_point a) {return std::chrono::duration<double,std::milli>(Clock::now()-a).count();}
static double pct(std::vector<double> v,double p) {std::sort(v.begin(),v.end());return v[size_t(p*(v.size()-1))];}
template<class T> struct Device {
    T* p=nullptr; size_t n;
    explicit Device(size_t count):n(count) {ck(cudaMalloc(&p,count*sizeof(T)));}
    ~Device(){cudaFree(p);}
    void upload(const T* h){ck(cudaMemcpy(p,h,n*sizeof(T),cudaMemcpyHostToDevice));}
};
static void checkMesh(const std::vector<Vertex>& a,const std::vector<uint32_t>& ai,
                      const std::vector<Vertex>& b,const std::vector<uint32_t>& bi) {
    if(a.size()!=b.size() || ai!=bi) throw std::runtime_error("Mesh count/index mismatch");
    for(size_t k=0;k<a.size();++k) {
        for(int j=0;j<3;++j) if(fabsf(a[k].pos[j]-b[k].pos[j])>2e-4f) throw std::runtime_error("Position mismatch");
        for(int j=0;j<2;++j) if(fabsf(a[k].uv[j]-b[k].uv[j])>2e-4f) throw std::runtime_error("UV mismatch");
        for(int j=0;j<4;++j) if(abs(int(a[k].normal[j])-int(b[k].normal[j]))>1) throw std::runtime_error("Normal mismatch");
        if(memcmp(a[k].blend,b[k].blend,4)||memcmp(a[k].layers,b[k].layers,4)) throw std::runtime_error("Material mismatch");
    }
}
static void run(const char* scene,int x0,int z0,bool mined,int repeats) {
    constexpr int N=BENCH_CHUNK_SIZE, area=64;
    ::World source;
    // The microbenchmark measures the column mesher. Skeleton geometry is
    // emitted separately and covered by the runtime and tree integration tests.
    source.settings.legacyTrees=true;
    int firstX=x0/N-1,firstZ=z0/N-1,width=area/N+2;
    for(int z=firstZ*N/16;z<(firstZ+width)*N/16;++z)
        for(int x=firstX*N/16;x<(firstX+width)*N/16;++x) source.generate(x,z);
    if(mined) for(int z=z0+4;z<z0+area;z+=11) for(int x=x0+4;x<x0+area;x+=11) {
        auto* c=source.find(x>>4,z>>4); int top=c->shapedY[(z&15)*16+(x&15)];
        for(int y=top-5;y<=top;++y) if(y>=0) c->set(x&15,y,z&15,AIR);
        c->shapedY[(z&15)*16+(x&15)]=-1;
        source.find((x+1)>>4,z>>4)->set((x+1)&15,top+3,z&15,BRICK);
    }
    std::vector<Bench::Chunk> snapshots(width*width);
    std::vector<int> ids;
    for(int cz=0;cz<width;++cz) for(int cx=0;cx<width;++cx) {
        auto& b=snapshots[cz*width+cx]; b.cx=firstX+cx;b.cz=firstZ+cz;
        for(int z=0;z<N;++z) for(int x=0;x<N;++x) {
            int wx=b.cx*N+x,wz=b.cz*N+z;
            auto* c=source.find(wx>>4,wz>>4);int q=(wz&15)*16+(wx&15),p=z*N+x;
            b.shapedY[p]=c->shapedY[q];b.finish[p]=c->finish[q];b.mountain[p]=c->mountain[q];
            for(int y=0;y<128;++y)b.blocks[(y*N+z)*N+x]=c->get(wx&15,y,wz&15);
        }
        for(int z=0;z<=N;++z) for(int x=0;x<=N;++x) {
            int wx=b.cx*N+x,wz=b.cz*N+z;
            // Inclusive outer corners can be read from the previous source chunk.
            int sx=std::min(wx>>4,(firstX+width)*N/16-1),sz=std::min(wz>>4,(firstZ+width)*N/16-1);
            b.cornerH[z*(N+1)+x]=source.find(sx,sz)->cornerH[(wz-sz*16)*17+wx-sx*16];
        }
        if(cx>0&&cz>0&&cx<width-1&&cz<width-1)ids.push_back(cz*width+cx);
    }
    Bench::World host{snapshots.data(),firstX,firstZ,width};
    auto cpu=[&](std::vector<Vertex>& v,std::vector<uint32_t>& i,bool single) {
        v.clear();i.clear();
        HostSink<Vertex> vs{&v};HostSink<uint32_t> ix{&i};
        int limit=single?1:int(ids.size());
        for(int k=0;k<limit;++k)for(int z=0;z<N;++z)for(int x=0;x<N;++x)
            Bench::meshColumn(host,snapshots[ids[k]],x,z,vs,ix);
    };
    std::vector<Vertex> ref;std::vector<uint32_t> ri;cpu(ref,ri,false);
    // At the production chunk size, require parity with the actual CPU mesher,
    // not just the shared benchmark code.
    if(N==16) {
        std::vector<Vertex> oracle;std::vector<uint32_t> oi;
        for(int id:ids) {
            std::vector<Vertex> v;std::vector<uint32_t> i;
            const auto& c=snapshots[id];TerrainMesh::meshChunk(source,*source.find(c.cx,c.cz),v,i);
            uint32_t base=uint32_t(oracle.size());oracle.insert(oracle.end(),v.begin(),v.end());
            for(auto ix:i)oi.push_back(ix+base);
        }
        checkMesh(ref,ri,oracle,oi);
    }
    Device<Bench::Chunk> dc(snapshots.size());dc.upload(snapshots.data());
    Device<int> di(ids.size());di.upload(ids.data());
    const int n=int(ids.size())*N*N;
    Device<uint32_t> vc(n+1),ic(n+1),vo(n+1),io(n+1);
    ck(cudaMemset(vc.p,0,(n+1)*4));ck(cudaMemset(ic.p,0,(n+1)*4));
    Device<Vertex> dv(std::max(size_t(1),ref.size()));Device<uint32_t> dix(std::max(size_t(1),ri.size()));
    Bench::World gpu=host;gpu.chunks=dc.p;
    auto meshGPU=[&](bool single,int idStart=0) {
        int count=single?N*N:n;
        columns<<<(count+127)/128,128>>>(gpu,di.p+idStart,count,vc.p,ic.p,nullptr,nullptr,nullptr,nullptr);
        ck(cudaGetLastError());
        thrust::exclusive_scan(thrust::device_pointer_cast(vc.p),thrust::device_pointer_cast(vc.p+count+1),thrust::device_pointer_cast(vo.p));
        thrust::exclusive_scan(thrust::device_pointer_cast(ic.p),thrust::device_pointer_cast(ic.p+count+1),thrust::device_pointer_cast(io.p));
        columns<<<(count+127)/128,128>>>(gpu,di.p+idStart,count,nullptr,nullptr,vo.p,io.p,dv.p,dix.p);
        ck(cudaGetLastError());
    };
    meshGPU(false);ck(cudaDeviceSynchronize());
    uint32_t nv=0,ni=0;ck(cudaMemcpy(&nv,vo.p+n,4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(&ni,io.p+n,4,cudaMemcpyDeviceToHost));
    if(nv!=ref.size()||ni!=ri.size()) {
        uint32_t sample[8];ck(cudaMemcpy(sample,vc.p,sizeof(sample),cudaMemcpyDeviceToHost));
        fprintf(stderr,"First counts: %u %u %u %u; first sy=%d; id=%d; chunks=%zu\n",sample[0],sample[1],sample[2],sample[3],snapshots[ids[0]].shapedY[0],ids[0],snapshots.size());
        fprintf(stderr,"Counts GPU %u/%u CPU %zu/%zu\n",nv,ni,ref.size(),ri.size());
        throw std::runtime_error("CUDA count mismatch");
    }
    std::vector<Vertex> gv(nv);std::vector<uint32_t> gi(ni);
    ck(cudaMemcpy(gv.data(),dv.p,nv*sizeof(Vertex),cudaMemcpyDeviceToHost));ck(cudaMemcpy(gi.data(),dix.p,ni*4,cudaMemcpyDeviceToHost));
    checkMesh(ref,ri,gv,gi);
    // Validate separate dispatches too, including chunk-local index bases.
    for(int k=0;k<int(ids.size());++k) {
        std::vector<Vertex> one;std::vector<uint32_t> oi;
        HostSink<Vertex> vs{&one};HostSink<uint32_t> ix{&oi};
        for(int z=0;z<N;++z)for(int x=0;x<N;++x)Bench::meshColumn(host,snapshots[ids[k]],x,z,vs,ix);
        meshGPU(true,k);ck(cudaDeviceSynchronize());
        uint32_t vcount,icount;
        ck(cudaMemcpy(&vcount,vo.p+N*N,4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(&icount,io.p+N*N,4,cudaMemcpyDeviceToHost));
        if(vcount!=one.size()||icount!=oi.size())throw std::runtime_error("Per-chunk count mismatch");
        std::vector<Vertex> ov(vcount);std::vector<uint32_t> oix(icount);
        ck(cudaMemcpy(ov.data(),dv.p,vcount*sizeof(Vertex),cudaMemcpyDeviceToHost));ck(cudaMemcpy(oix.data(),dix.p,icount*4,cudaMemcpyDeviceToHost));
        checkMesh(one,oi,ov,oix);
    }
    const char* modes[]={"cpu_mesh","cpu_mesh_upload","gpu_resident","gpu_readback","gpu_snapshot_upload_readback","gpu_per_chunk_resident","cpu_production_mesh"};
    for(bool single:{false,true}) {
        std::vector<Vertex> cv;std::vector<uint32_t> ci;cpu(cv,ci,single);
        size_t vb=cv.size()*sizeof(Vertex),ib=ci.size()*4;
        std::vector<double> times[7];
        int modesCount=N==16?7:6;
        std::vector<Vertex> productionV;std::vector<uint32_t> productionI;
        productionV.reserve(ref.size());productionI.reserve(ri.size());
        // Each mode is warmed, then rotated across repetitions to reduce drift.
        for(int rep=-5;rep<repeats;++rep)for(int step=0;step<modesCount;++step) {
            int mode=(step+std::max(rep,0))%modesCount;
            auto start=Clock::now();
            if(mode==0||mode==1) {
                cpu(cv,ci,single);
                if(mode==1) {ck(cudaMemcpy(dv.p,cv.data(),vb,cudaMemcpyHostToDevice));ck(cudaMemcpy(dix.p,ci.data(),ib,cudaMemcpyHostToDevice));}
            } else if(mode==6) {
                for(int k=0;k<(single?1:int(ids.size()));++k) {
                    const auto& c=snapshots[ids[k]];
                    TerrainMesh::meshChunk(source,*source.find(c.cx,c.cz),productionV,productionI);
                }
            } else if(mode==5) {
                for(int k=0;k<(single?1:int(ids.size()));++k)meshGPU(true,k);
                ck(cudaDeviceSynchronize());
            } else {
                if(mode==4)dc.upload(snapshots.data());
                meshGPU(single);
                if(mode>=3) {ck(cudaMemcpy(gv.data(),dv.p,vb,cudaMemcpyDeviceToHost));ck(cudaMemcpy(gi.data(),dix.p,ib,cudaMemcpyDeviceToHost));}
                else ck(cudaDeviceSynchronize());
            }
            double elapsed=ms(start);if(rep>=0) {
                times[mode].push_back(elapsed);
                if(samples)fprintf(samples,"%s,%d,%s,%s,%d,%.6f\n",scene,N,single?"one_chunk":"area_64x64",modes[mode],rep,elapsed);
            }
        }
        for(int m=0;m<modesCount;++m)printf("%s,%d,%s,%d,%zu,%zu,%s,%.6f,%.6f\n",scene,N,single?"one_chunk":"area_64x64",single?1:int(ids.size()),cv.size(),ci.size()/3,modes[m],pct(times[m],.5),pct(times[m],.95));
        fflush(stdout);
    }
    fprintf(stderr,"Validated %s N=%d: %zu vertices, %zu triangles%s\n",scene,N,ref.size(),ri.size()/3,N==16?"; production oracle passed":"");
}
int main(int argc,char** argv) {
    try {
        int repeats=argc>1?atoi(argv[1]):40;
        if(repeats<5)throw std::runtime_error("Use at least 5 repetitions");
        if(argc>2) {
            samples=fopen(argv[2],"w");if(!samples)throw std::runtime_error("Cannot open sample CSV");
            fprintf(samples,"scene,chunk_size,workload,mode,repetition,ms\n");
        }
        cudaDeviceProp prop{};ck(cudaGetDeviceProperties(&prop,0));
        fprintf(stderr,"GPU: %s; chunk=%d; repeats=%d; warmups=5\n",prop.name,BENCH_CHUNK_SIZE,repeats);
        printf("scene,chunk_size,workload,chunks,vertices,triangles,mode,median_ms,p95_ms\n");
        run("hillside",0,-320,false,repeats);
        run("mountain",-64,-384,false,repeats);
        run("mined",0,-320,true,repeats);
        if(samples)fclose(samples);
    } catch(const std::exception& e) {fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
