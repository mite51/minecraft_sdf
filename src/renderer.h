// Small Vulkan 1.0 renderer: one terrain pipeline (texture array), one line
// pipeline (block outline + crosshair), per-chunk device-local meshes.
#pragma once
#include <vulkan/vulkan.h>

#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <memory>

#include "vecmath.h"
#include "vertex.h"

struct GLFWwindow;
struct SharedMeshStorage;
struct ResidentMeshBatch {
    std::shared_ptr<SharedMeshStorage> storage;
    void* cudaVertices = nullptr;
    void* cudaIndices = nullptr;
    void* cudaReady = nullptr;
};

struct CardRange {
    uint32_t first, count;
    int treeSlot; // -1 for foliage without a prototype
};

struct Mesh {
    VkBuffer buffer = VK_NULL_HANDLE; // vertices followed by indices
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize indexOffset = 0;
    std::vector<CardRange> cardRanges;
    uint32_t indexCount = 0;       // opaque triangles
    uint32_t cutoutIndexCount = 0; // leaf cards, right after the opaque indices
    std::shared_ptr<SharedMeshStorage> shared;
};

struct DrawItem {
    const Mesh* mesh;
    Vec3 offset;
    // Empty by default: submit the original contiguous cutout draw.
    bool selectCards = false;
    std::vector<CardRange> visibleCards;
    uint8_t quarterTurns = 0; // prefab rotation about the root block centre
};

struct ClumpInstance {
    Vec3 center, radii;
    float cosine, sine;
    Vec3 tint;
};
struct InstanceRange { uint32_t first, count; };
struct ClumpBatch {
    std::vector<InstanceRange> visible;
    Mesh* mesh = nullptr;
    uint32_t indexCount = 0;
    std::vector<ClumpInstance> instances;
};
// Two species, five variations, two index counts per shared mesh.
using ClumpBatches = std::array<ClumpBatch, 20>;
struct ForestDraw { const Mesh* mesh; uint32_t first, count; };
struct ForestFrame {
    std::vector<std::array<float,4>> transforms;
    std::vector<ForestDraw> draws;
    uint64_t revision=0;
};

enum class MaterialMode { Procedural, Classic, Baked, Generated, FeatureOverlay, Count };
inline const char* materialModeName(MaterialMode mode) {
    switch (mode) {
        case MaterialMode::Classic: return "classic 16x16";
        case MaterialMode::Baked: return "baked 512x512";
        case MaterialMode::Generated: return "generated 512x512";
        case MaterialMode::FeatureOverlay: return "feature overlay";
        default: return "procedural";
    }
}

struct FrameParams {
    Mat4 viewProj;
    Vec3 camPos;
    Vec3 sunDir;
    Vec3 skyColor;
    float fogStart = 100, fogEnd = 200;
    uint64_t clumpRevision = 0;
    const ClumpBatches* clumps = nullptr;
    const ForestFrame* forest = nullptr;
    bool drawLeafCards = true;
    bool timeFoliage = false;
    bool wireframe = false;
    MaterialMode materialMode = MaterialMode::Procedural;
};

class Renderer {
public:
    // textures: `layerCount` square RGBA8 images of `texSize` pixels, back to back.
    // textures: the block texture layers. sprites: the stamped sprite layers (see sprites.h). Both RGBA8.
    void init(GLFWwindow* window, const std::vector<uint8_t>& textures, int texSize, int layerCount,
              const std::vector<uint8_t>& sprites, int spriteSize, int spriteCount, bool residentTerrain = false);
    void shutdown();
    void waitIdle() { vkDeviceWaitIdle(device_); }

    Mesh* createMesh(const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices);
    void destroyMesh(Mesh* mesh); // safe while frames are in flight (deferred)
    ResidentMeshBatch createResidentBatch(uint32_t vertices, uint32_t indices);
    Mesh* createResidentView(const ResidentMeshBatch& batch, uint32_t firstIndex, uint32_t indexCount);
    void publishResidentBatch(const ResidentMeshBatch& batch);

    void drawFrame(const FrameParams& params, const std::vector<DrawItem>& items,
                   const std::vector<LineVertex>& worldLines, const std::vector<LineVertex>& hudLines);

    uint64_t clumpUploads = 0;
    double cardMs = 0, sceneMs = 0;
    struct FrameCpuTimes {
        double waitMs = 0, recordMs = 0, submitMs = 0, presentMs = 0;
    } frameCpu;
    void notifyResized() { resized_ = true; }
    // Saves the next frame drawn to `path` as a PNG (debugging / --screenshot).
    void requestScreenshot(const std::string& path) { screenshotPath_ = path; }
    void setVsync(bool enabled) {
        vsync_ = enabled;
        resized_ = true; // apply the new presentation mode on the next frame
    }
    bool vsyncEnabled() const { return presentMode_ == VK_PRESENT_MODE_FIFO_KHR; }
    float aspect() const { return extent_.height ? (float)extent_.width / (float)extent_.height : 1.0f; }
    bool wireframeSupported() const { return wireframePipeline_ != VK_NULL_HANDLE; }
    const char* deviceName() const { return deviceName_; }

private:
    static constexpr int FRAMES = 2;
    char deviceName_[256] = "GPU";
    size_t lineCapacity_[FRAMES]{};

    GLFWwindow* window_ = nullptr;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t queueFamily_ = 0;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool commandPool_ = VK_NULL_HANDLE;

    VkSurfaceFormatKHR surfaceFormat_{};
    VkFormat depthFormat_ = VK_FORMAT_D32_SFLOAT;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    bool vsync_ = true;
    VkPresentModeKHR presentMode_ = VK_PRESENT_MODE_FIFO_KHR;
    VkExtent2D extent_{};
    std::vector<VkImage> swapImages_;
    std::vector<VkImageView> swapViews_;
    std::vector<VkFramebuffer> framebuffers_;
    std::vector<VkSemaphore> renderFinished_; // one per swapchain image
    VkImage depthImage_ = VK_NULL_HANDLE;
    VkDeviceMemory depthMemory_ = VK_NULL_HANDLE;
    VkImageView depthView_ = VK_NULL_HANDLE;
    VkRenderPass renderPass_ = VK_NULL_HANDLE;

    VkImage texImage_ = VK_NULL_HANDLE;
    VkDeviceMemory texMemory_ = VK_NULL_HANDLE;
    VkImageView texView_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;
    VkImage spriteImage_ = VK_NULL_HANDLE;
    VkDeviceMemory spriteMemory_ = VK_NULL_HANDLE;
    VkImageView spriteView_ = VK_NULL_HANDLE;
    VkSampler spriteSampler_ = VK_NULL_HANDLE;
    VkImage materialImage_ = VK_NULL_HANDLE;
    VkDeviceMemory materialMemory_ = VK_NULL_HANDLE;
    VkImageView materialView_ = VK_NULL_HANDLE;
    VkImage treeImage_ = VK_NULL_HANDLE;
    VkDeviceMemory treeMemory_ = VK_NULL_HANDLE;
    VkImageView treeView_ = VK_NULL_HANDLE;
    VkSampler materialSampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet_ = VK_NULL_HANDLE;

    VkPipelineLayout terrainLayout_ = VK_NULL_HANDLE;
    VkPipeline terrainPipeline_ = VK_NULL_HANDLE;
    VkPipeline wireframePipeline_ = VK_NULL_HANDLE;
    VkPipeline clumpPipeline_ = VK_NULL_HANDLE;
    VkPipeline forestSolid_ = VK_NULL_HANDLE, forestCards_ = VK_NULL_HANDLE, forestWire_ = VK_NULL_HANDLE;
    bool uploadedForest_[FRAMES]{};
    VkBuffer clumpBuffers_[FRAMES]{};
    VkDeviceMemory clumpMemory_[FRAMES]{};
    void* clumpMapped_[FRAMES]{};
    uint64_t uploadedClumps_[FRAMES]{};
    size_t clumpCapacity_[FRAMES]{};
    VkPipeline cutoutPipeline_ = VK_NULL_HANDLE; // double-sided, alpha-tested leaf cards
    VkPipelineLayout lineLayout_ = VK_NULL_HANDLE;
    VkPipeline linePipeline_ = VK_NULL_HANDLE;

    VkCommandBuffer commandBuffers_[FRAMES]{};
    VkSemaphore imageAvailable_[FRAMES]{};
    VkFence inFlight_[FRAMES]{};
    VkBuffer lineBuffers_[FRAMES]{};
    VkDeviceMemory lineMemory_[FRAMES]{};
    void* lineMapped_[FRAMES]{};

    VkQueryPool foliageQueries_ = VK_NULL_HANDLE;
    float timestampPeriod_ = 0;
    uint64_t timestampMask_ = 0;
    bool timedFrame_[FRAMES]{};
    int frame_ = 0;
    uint64_t frameCounter_ = 0;
    bool resized_ = false;
    std::string screenshotPath_;
    bool swapchainReadable_ = false;
    bool hasFillModeNonSolid_ = false;
    bool residentTerrain_ = false;
    std::vector<std::shared_ptr<SharedMeshStorage>> pendingResident_;

    struct Retired {
        uint64_t frame;
        Mesh* mesh;
    };
    std::vector<Retired> retired_;

    void createInstance();
    void pickDevice();
    void createDevice();
    void createRenderPass();
    void createSwapchain();
    void destroySwapchain();
    void recreateSwapchain();
    void createTextures(const std::vector<uint8_t>& textures, int texSize, int layerCount,
                        const std::vector<uint8_t>& sprites, int spriteSize, int spriteCount);
    int createTextureArray(const std::vector<uint8_t>& textures, int texSize, int layerCount, VkFormat format,
                           VkImage& image, VkDeviceMemory& memory, VkImageView& view);
    void createPipelines();
    void createFrameResources();

    uint32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags props) const;
    void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                      VkBuffer& buffer, VkDeviceMemory& memory);
    VkCommandBuffer beginOneShot();
    void endOneShot(VkCommandBuffer cmd);
    VkShaderModule makeShader(const uint32_t* code, size_t bytes);
    void freeMeshNow(Mesh* mesh);
    void collectRetired(bool all);
};
