#include "trees/tree_prefab.h"
#include "trees/tree_raster.h"
#include "world.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>

// Check the baked local grid against the same device rasterizers used in source_jobs.cu.
// Bake-space Y=8 is the sampling origin used for deterministic leaf noise.
struct Branch {
    TreeNode a, b;
};
static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <class T> struct Buffer {
    T *p = nullptr;
    explicit Buffer(size_t n) {
        if (n) check(cudaMalloc(&p, n * sizeof(T)));
    }
    ~Buffer() {
        if (p) cudaFree(p);
    }
    void upload(const std::vector<T> &v) {
        if (!v.empty()) check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
};
__global__ void raster(const Branch *branches, int nb, const TreeClump *clumps, int nc, float noise,
                       TreeRaster::Box box, unsigned *cells) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto mark = [&](int x, int y, int z, bool wood) {
        unsigned index = ((y - box.y0) * (box.z1 - box.z0 + 1) + (z - box.z0)) * (box.x1 - box.x0 + 1) + (x - box.x0);
        atomicMax(cells + index, wood ? 2u : 1u);
    };
    if (i < nb) TreeRaster::rasterBranch(branches[i].a, branches[i].b, box, mark);
    if (i < nc) TreeRaster::rasterClump(clumps[i], noise, box, mark);
}
static void verify(const TreePrefabs::Bake &b) {
    const auto &t = b.skeleton;
    TreeRaster::Box box{
        floorToInt(t.boundsMin.x) - 1, std::max(0, floorToInt(t.boundsMin.y + 8) - 1),   floorToInt(t.boundsMin.z) - 1,
        floorToInt(t.boundsMax.x) + 1, std::min(127, floorToInt(t.boundsMax.y + 8) + 1), floorToInt(t.boundsMax.z) + 1};
    std::vector<Branch> limbs;
    for (const auto &s : t.segments) {
        if (s.kind == SEG_TWIG) continue;
        for (uint32_t i = 1; i < s.nodeCount; ++i) {
            auto a = t.node(s, i - 1), end = t.node(s, i);
            a.p.y += 8;
            end.p.y += 8;
            limbs.push_back({a, end});
        }
    }
    auto clumps = t.clumps;
    for (auto &c : clumps)
        c.center.y += 8;
    const int width = box.x1 - box.x0 + 1, depth = box.z1 - box.z0 + 1;
    std::vector<unsigned> expected(width * depth * (box.y1 - box.y0 + 1)), actual(expected.size());
    for (auto c : b.cells) {
        if (!box.contains(c.x, c.y + 8, c.z)) throw std::runtime_error("Prefab cell outside bounds");
        expected[((c.y + 8 - box.y0) * depth + c.z - box.z0) * width + c.x - box.x0] = c.material == TREE_WOOD ? 2 : 1;
    }
    Buffer<Branch> branchBuffer(limbs.size());
    branchBuffer.upload(limbs);
    Buffer<TreeClump> clumpBuffer(clumps.size());
    clumpBuffer.upload(clumps);
    Buffer<unsigned> output(actual.size());
    check(cudaMemset(output.p, 0, actual.size() * sizeof(unsigned)));
    raster<<<(std::max(limbs.size(), clumps.size()) + 127) / 128, 128>>>(
        branchBuffer.p, int(limbs.size()), clumpBuffer.p, int(clumps.size()), treeSpecies(t.species).clumpNoise, box,
        output.p);
    check(cudaGetLastError());
    check(cudaMemcpy(actual.data(), output.p, actual.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
    if (actual != expected)
        throw std::runtime_error("CPU/CUDA prefab mismatch: " + TreePrefabs::filename(b.recipe).string());
}
int main(int argc, char **argv) {
    try {
        if (argc != 2) return 1;
        int count = 0;
        for (int sp = 0; sp < TREE_SPECIES_COUNT; ++sp)
            for (int age = 0; age < AGE_COUNT; ++age) {
                if (!TreePrefabs::supported(sp, age)) continue;
                for (int i = 0; i < TreePrefabs::variations; ++i) {
                    auto r = TreePrefabs::catalogRecipe(sp, age, i);
                    verify(TreePrefabs::load(std::filesystem::path(argv[1]) / TreePrefabs::filename(r), r));
                    ++count;
                }
            }
        std::printf("CUDA occupancy matched all %d baked variants.\n", count);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
