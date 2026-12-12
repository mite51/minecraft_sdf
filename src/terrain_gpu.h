#pragma once
#include <memory>
#include <utility>
#include <vector>
#include <cstdint>

class SDFLandscape;
class Renderer;
struct Mesh;

// Ordinary terrain renders in 64x64 chunks; editing and adaptive SDF chunks
// retain their 16-block storage granularity. Output stays in Vulkan/CUDA memory.
class GpuTerrain {
public:
    static constexpr int SIZE = 64;
    struct Tile { int x, z; Mesh* mesh; };
    explicit GpuTerrain(int cacheWidth);
    ~GpuTerrain();
    void build(SDFLandscape& land, Renderer& renderer, const std::vector<std::pair<int,int>>& tiles);
    void retain(Renderer& renderer, const std::vector<std::pair<int,int>>& tiles);
    void clear(Renderer& renderer);
    std::vector<Tile> tiles() const;
    bool contains(int x,int z) const;
    // Optional expensive correctness check: compares the CUDA result against
    // the shared CPU core, including mixed SDF masks, before publishing it.
    bool validate = false;
    uint64_t uploadedBytes = 0, readbackBytes = 0, batches = 0;
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
