#include "source_jobs.h"
#include "source_columns.h"
#include "trees/tree_placement.h"
#include "trees/forest_library.h"
#include "trees/tree_raster.h"
#include <cuda_runtime.h>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("CUDA source jobs: ") + cudaGetErrorString(result));
}

struct Job {
    int cx, cz;
    int branchStart, branchEnd, clumpStart, clumpEnd;
    int instanceStart, instanceEnd;
};
struct Stamp {
    int x, y, z, turns, first, count;
};
struct Branch { TreeNode a, b; };
struct Canopy { TreeClump clump; float noise; };
struct Output {
    int cx, cz;
    float heights[CORNERS * CORNERS];
    int16_t top[256];
    uint8_t finish[256];
    bool steep[256];
    uint8_t blocks[256 * CHUNK_HEIGHT];
    SOURCE_HD uint8_t get(int x, int y, int z) const { return blocks[y * 256 + z * 16 + x]; }
    SOURCE_HD void set(int x, int y, int z, uint8_t b) { blocks[y * 256 + z * 16 + x] = b; }
};
static_assert(CHUNK_SIZE == 16 && CORNERS == 17);

__global__ void generate(const Job* jobs, const Branch* branches, const Canopy* clumps,
                         const Stamp* instances,const TreePrefabs::Cell* atlas,
                         bool allowRaise, bool legacy, Output* chunks) {
    const Job job = jobs[blockIdx.x];
    Output& out = chunks[blockIdx.x];
    const int x0 = job.cx * 16, z0 = job.cz * 16, lane = threadIdx.x;
    __shared__ bool raised[17 * 17];
    // Each (y,z) row packs 16 leaf bits and 16 wood bits. Wood takes precedence.
    __shared__ unsigned occupancy[CHUNK_HEIGHT * 16];
    for (int i = lane; i < CHUNK_HEIGHT * 16; i += blockDim.x) occupancy[i] = 0;
    for (int i = lane; i < 17 * 17; i += blockDim.x)
        out.heights[i] = SourceColumns::sampleHeight(float(x0 + i % 17), float(z0 + i / 17), raised[i]);
    __syncthreads();
    const TreeRaster::Box box{x0, 0, z0, x0 + 15, CHUNK_HEIGHT - 1, z0 + 15};
    auto mark = [&](int x, int y, int z, bool wood) {
        atomicOr(&occupancy[y * 16 + z - z0], 1u << (x - x0 + (wood ? 16 : 0)));
    };
    for (int n = job.branchStart + lane; n < job.branchEnd; n += blockDim.x)
        TreeRaster::rasterBranch(branches[n].a, branches[n].b, box, mark);
    for (int n = job.clumpStart + lane; n < job.clumpEnd; n += blockDim.x)
        TreeRaster::rasterClump(clumps[n].clump, clumps[n].noise, box, mark);
    for (int n = job.instanceStart; n < job.instanceEnd; ++n) {
        const Stamp s = instances[n];
        for (int i = lane; i < s.count; i += blockDim.x) {
            auto c = atlas[s.first + i];
            auto p = TreePrefabs::placedCell(s.x, s.y, s.z, s.turns, c);
            if (box.contains(p.x, p.y, p.z)) mark(p.x, p.y, p.z, c.material == TREE_WOOD);
        }
    }
    __syncthreads();
    const int x = lane % 16, z = lane / 16, i = z * 17 + x;
    const float heights[] = {out.heights[i], out.heights[i+1], out.heights[i+17], out.heights[i+18]};
    const auto column = SourceColumns::classifyColumn(heights, allowRaise, raised[i] || raised[i+1] || raised[i+17] || raised[i+18]);
    out.top[lane] = column.top;
    out.finish[lane] = column.finish;
    out.steep[lane] = column.steep;
    for (int y = 0; y < CHUNK_HEIGHT; ++y) {
        uint8_t b = column.blockAt(y);
        unsigned mask = occupancy[y * 16 + z] >> x;
        if (b == AIR) b = mask & 0x10000 ? TREE_WOOD : mask & 1 ? TREE_LEAF : AIR;
        out.set(x, y, z, b);
    }
    __syncthreads();
    if (lane == 0) {
        out.cx = job.cx;
        out.cz = job.cz;
        if (legacy) SourceColumns::plantTrees(out, allowRaise);
    }
}

// Both sides live through stream completion. Grow only between batches.
template<class T> struct Transfer {
    T* host = nullptr;
    T* device = nullptr;
    size_t capacity = 0;
    ~Transfer() {
        if (device) cudaFree(device);
        if (host) cudaFreeHost(host);
    }
    void reserve(size_t count) {
        static_assert(std::is_trivially_copyable_v<T>);
        if (count <= capacity) return;
        size_t size = std::max(count, capacity * 2);
        T* h = nullptr; T* d = nullptr;
        check(cudaMallocHost(&h, size * sizeof(T)));
        try { check(cudaMalloc(&d, size * sizeof(T))); }
        catch (...) { cudaFreeHost(h); throw; }
        if (device) cudaFree(device);
        if (host) cudaFreeHost(host);
        host = h; device = d; capacity = size;
    }
    void upload(const std::vector<T>& data, cudaStream_t stream) {
        if (data.empty()) return;
        reserve(data.size());
        size_t bytes = data.size() * sizeof(T);
        std::memcpy(host, data.data(), bytes);
        check(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream));
    }
};
}

struct SourceJobs::Impl {
    cudaStream_t stream = nullptr;
    Transfer<Job> jobs;
    Transfer<Branch> branches;
    Transfer<Canopy> clumps;
    Transfer<TreePrefabs::Cell> atlas;
    Transfer<Stamp> stamps;
    std::vector<Stamp> placements;
    std::array<int,TreePrefabs::slotCount> firstCell{};
    const TreePrefabs::Library* library=nullptr;
    bool prefabBatch=false;
    Transfer<Output> outputs;
    std::vector<std::vector<TreeKey>> keys;
    std::vector<Job> descriptors;
    std::vector<Branch> limbs;
    std::vector<Canopy> leaves;
    size_t pending = 0;
    Impl() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~Impl() { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); }
};

SourceJobs::SourceJobs() : impl(std::make_unique<Impl>()) {}
SourceJobs::~SourceJobs() = default;
bool SourceJobs::busy() const { return impl->pending != 0; }

void SourceJobs::submit(World& world, const std::vector<Coord>& missing) {
    if (busy() || missing.empty() || missing.size() > capacity)
        throw std::logic_error("Invalid source generation batch");
    auto& p = *impl;
    p.placements.clear();
    p.prefabBatch = world.trees.prefabs != nullptr;
    if (p.prefabBatch && p.library != world.trees.prefabs) {
        std::vector<TreePrefabs::Cell> cells;
        for (int slot = 0; slot < TreePrefabs::slotCount; ++slot) {
            p.firstCell[slot] = int(cells.size());
            auto& bake = (*world.trees.prefabs)[slot];
            cells.insert(cells.end(), bake.cells.begin(), bake.cells.end());
        }
        p.atlas.upload(cells, p.stream);
        p.library = world.trees.prefabs;
    }
    p.keys.clear(); p.descriptors.clear(); p.limbs.clear(); p.leaves.clear();
    int x0 = missing.front().first * 16, x1 = x0 + 16;
    int z0 = missing.front().second * 16, z1 = z0 + 16;
    for (auto [cx, cz] : missing) {
        x0 = std::min(x0, cx * 16); x1 = std::max(x1, cx * 16 + 16);
        z0 = std::min(z0, cz * 16); z1 = std::max(z1, cz * 16 + 16);
    }
    std::vector<PlacedTree> placed;
    if (!world.settings.legacyTrees)
        placeTrees(x0-TREE_REACH, z0-TREE_REACH, x1+TREE_REACH, z1+TREE_REACH, world.settings.allowRaise, world.trees, placed);
    for (auto [cx, cz] : missing) {
        const int x = cx * 16, z = cz * 16;
        Job job{cx, cz, int(p.limbs.size()), 0, int(p.leaves.size()), 0};
        job.instanceStart=int(p.placements.size());
        auto& keys = p.keys.emplace_back();
        for (const auto& placement : placed) {
            const auto& key = placement.key;
            if (key.x < x-TREE_REACH || key.x >= x+16+TREE_REACH ||
                key.z < z-TREE_REACH || key.z >= z+16+TREE_REACH) continue;
            if (p.prefabBatch) {
                int slot = TreePrefabs::slot(key);
                const auto& bake = (*p.library)[slot];
                auto box = TreePrefabs::bounds(key, bake.skeleton);
                if (box.hi.x < x || box.lo.x >= x + 16 || box.hi.z < z || box.lo.z >= z + 16) continue;
                keys.push_back(key);
                p.placements.push_back(
                    {key.x, key.y, key.z, TreePrefabs::turns(key), p.firstCell[slot], int(bake.cells.size())});
                continue;
            }
            const auto& tree = world.trees.get(key);
            if (tree.boundsMax.x < x || tree.boundsMin.x >= x+16 ||
                tree.boundsMax.z < z || tree.boundsMin.z >= z+16) continue;
            keys.push_back(key);
            for (const auto& segment : tree.segments) {
                if (segment.kind == SEG_TWIG) continue;
                for (uint32_t i = 1; i < segment.nodeCount; ++i)
                    p.limbs.push_back({tree.node(segment,i-1), tree.node(segment,i)});
            }
            for (const auto& clump : tree.clumps)
                p.leaves.push_back({clump, treeSpecies(key.species).clumpNoise});
        }
        job.branchEnd = int(p.limbs.size()); job.clumpEnd = int(p.leaves.size());
        job.instanceEnd=int(p.placements.size());
        p.descriptors.push_back(job);
    }
    p.outputs.reserve(missing.size());
    p.jobs.upload(p.descriptors, p.stream);
    p.branches.upload(p.limbs, p.stream);
    p.clumps.upload(p.leaves, p.stream);
    p.stamps.upload(p.placements,p.stream);
    generate<<<unsigned(missing.size()),256,0,p.stream>>>(p.jobs.device, p.branches.device, p.clumps.device,
        p.stamps.device,p.atlas.device,world.settings.allowRaise, world.settings.legacyTrees, p.outputs.device);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(p.outputs.host, p.outputs.device, missing.size() * sizeof(Output), cudaMemcpyDeviceToHost, p.stream));
    p.pending = missing.size();
}

bool SourceJobs::poll(std::vector<std::unique_ptr<Chunk>>& completed) {
    auto& p = *impl;
    if (!p.pending) return false;
    auto status = cudaStreamQuery(p.stream);
    if (status == cudaErrorNotReady) return false;
    check(status);
    for (size_t i = 0; i < p.pending; ++i) {
        const auto& out = p.outputs.host[i];
        auto c = std::make_unique<Chunk>();
        c->cx = out.cx; c->cz = out.cz;
        c->blocks.assign(std::begin(out.blocks), std::end(out.blocks));
        std::memcpy(c->cornerH, out.heights, sizeof(c->cornerH));
        std::memcpy(c->mountain, out.steep, sizeof(c->mountain));
        std::memcpy(c->finish, out.finish, sizeof(c->finish));
        std::memcpy(c->shapedY, out.top, sizeof(c->shapedY));
        (p.prefabBatch ? c->prefabTrees : c->treeKeys) = std::move(p.keys[i]);
        completed.push_back(std::move(c));
    }
    p.pending = 0;
    return true;
}
