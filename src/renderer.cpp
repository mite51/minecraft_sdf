#include "renderer.h"
#include "imgui.h"
#include "imgui_impl_vulkan.h"
#include "imgui_impl_glfw.h"
#include "sprites.h"
#include "blocks.h"
#include "trees/tree_textures.h"
#include "texture_mips.h"

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>

struct SharedMeshStorage {
    VkDevice device = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize indexOffset = 0;
    cudaExternalMemory_t external = nullptr;
    void* mapped = nullptr;
    VkSemaphore ready = VK_NULL_HANDLE;
    cudaExternalSemaphore_t cudaReady = nullptr;
    ~SharedMeshStorage() {
        if (cudaReady) cudaDestroyExternalSemaphore(cudaReady);
        if (mapped) cudaFree(mapped);
        if (external) cudaDestroyExternalMemory(external);
        if (ready) vkDestroySemaphore(device, ready, nullptr);
        if (buffer) vkDestroyBuffer(device, buffer, nullptr);
        if (memory) vkFreeMemory(device, memory, nullptr);
    }
};

namespace {

// SPIR-V generated from shaders/*.vert|frag at build time (see CMakeLists.txt).
const uint32_t TERRAIN_VERT[] = {
#include "terrain.vert.inc"
};
const uint32_t CLUMP_VERT[] = {
#include "clump.vert.inc"
};
const uint32_t FOREST_VERT[] = {
#include "forest.vert.inc"
};
const uint32_t TERRAIN_FRAG[] = {
#include "terrain.frag.inc"
};
const uint32_t TERRAIN_CUTOUT_FRAG[] = {
#include "terrain_cutout.frag.inc"
};
const uint32_t LINE_VERT[] = {
#include "line.vert.inc"
};
const uint32_t LINE_FRAG[] = {
#include "line.frag.inc"
};

struct TerrainPush {
    float viewProj[16];
    float chunkOffset[4];
    float camPos[4];
    float sunDir[4];
    float fogColor[4];
};
static_assert(sizeof(TerrainPush) == 128, "push constant block must be 128 bytes");

void check(VkResult r, const char* what) {
    if (r != VK_SUCCESS) throw std::runtime_error(std::string("Vulkan error in ") + what + " (" + std::to_string((int)r) + ")");
}

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                             VkDebugUtilsMessageTypeFlagsEXT,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT)
        std::fprintf(stderr, "[vulkan] %s\n", data->pMessage);
    return VK_FALSE;
}

} // namespace

// ------------------------------------------------------------------ setup --

void Renderer::init(GLFWwindow* window, const std::vector<uint8_t>& textures, int texSize, int layerCount,
                    const std::vector<uint8_t>& sprites, int spriteSize, int spriteCount, bool residentTerrain) {
    window_ = window;
    residentTerrain_ = residentTerrain;
    createInstance();
    check(glfwCreateWindowSurface(instance_, window_, nullptr, &surface_), "glfwCreateWindowSurface");
    pickDevice();
    createDevice();
    createRenderPass();
    createSwapchain();
    createTextures(textures, texSize, layerCount, sprites, spriteSize, spriteCount);
    createPipelines();
    createFrameResources();
    ImGui::CreateContext();
    ImGui::GetIO().IniFilename=nullptr;
    ImGui_ImplGlfw_InitForVulkan(window_,true);
    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion=VK_API_VERSION_1_0;
    info.Instance=instance_;info.PhysicalDevice=physical_;info.Device=device_;
    info.QueueFamily=queueFamily_;info.Queue=queue_;info.DescriptorPoolSize=32;
    info.MinImageCount=2;info.ImageCount=uint32_t(swapImages_.size());
    info.PipelineInfoMain.RenderPass=renderPass_;
    if(!ImGui_ImplVulkan_Init(&info))throw std::runtime_error("Could not initialize tool palette");

}

void Renderer::createInstance() {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "MineCraftSDF";
    app.apiVersion = VK_API_VERSION_1_1;

    uint32_t glfwCount = 0;
    const char** glfwExt = glfwGetRequiredInstanceExtensions(&glfwCount);
    if (!glfwExt) throw std::runtime_error("GLFW could not find Vulkan surface extensions");
    std::vector<const char*> extensions(glfwExt, glfwExt + glfwCount);
    std::vector<const char*> layers;

    // Set MINECRAFTSDF_VALIDATION=1 to turn on the Khronos validation layer.
    bool wantValidation = std::getenv("MINECRAFTSDF_VALIDATION") != nullptr;
    bool validation = false;
    if (wantValidation) {
        uint32_t n = 0;
        vkEnumerateInstanceLayerProperties(&n, nullptr);
        std::vector<VkLayerProperties> props(n);
        vkEnumerateInstanceLayerProperties(&n, props.data());
        for (auto& p : props)
            if (std::strcmp(p.layerName, "VK_LAYER_KHRONOS_validation") == 0) validation = true;
        if (validation) {
            layers.push_back("VK_LAYER_KHRONOS_validation");
            extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        } else {
            std::fprintf(stderr, "Validation layer requested but not installed.\n");
        }
    }

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = (uint32_t)extensions.size();
    ci.ppEnabledExtensionNames = extensions.data();
    ci.enabledLayerCount = (uint32_t)layers.size();
    ci.ppEnabledLayerNames = layers.data();
    check(vkCreateInstance(&ci, nullptr, &instance_), "vkCreateInstance");

    if (validation) {
        VkDebugUtilsMessengerCreateInfoEXT di{};
        di.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        di.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        di.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                         VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        di.pfnUserCallback = debugCallback;
        auto create = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT");
        if (create) create(instance_, &di, nullptr, &debugMessenger_);
    }
}

void Renderer::pickDevice() {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance_, &n, nullptr);
    if (n == 0) throw std::runtime_error("No Vulkan-capable GPU found");
    std::vector<VkPhysicalDevice> devices(n);
    vkEnumeratePhysicalDevices(instance_, &n, devices.data());

    int bestScore = -1;
    for (VkPhysicalDevice d : devices) {
        // Needs the swapchain extension...
        uint32_t en = 0;
        vkEnumerateDeviceExtensionProperties(d, nullptr, &en, nullptr);
        std::vector<VkExtensionProperties> exts(en);
        vkEnumerateDeviceExtensionProperties(d, nullptr, &en, exts.data());
        bool hasSwapchain = false;
        for (auto& e : exts)
            if (std::strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) hasSwapchain = true;
        if (!hasSwapchain) continue;

        // ...and one queue family that can both draw and present.
        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qf(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, qf.data());
        int family = -1;
        for (uint32_t i = 0; i < qn; ++i) {
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(d, i, surface_, &present);
            if ((qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) {
                family = (int)i;
                break;
            }
        }
        if (family < 0) continue;

        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(d, &props);
        int score = 1;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 4;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 3;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 2;
        if (score > bestScore) {
            bestScore = score;
            physical_ = d;
            queueFamily_ = (uint32_t)family;
        }
    }
    if (physical_ == VK_NULL_HANDLE) throw std::runtime_error("No GPU supports drawing to this window");
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physical_, &props);
    uint32_t familyCount;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &familyCount, families.data());
    unsigned bits = families[queueFamily_].timestampValidBits;
    timestampMask_ = bits ? UINT64_MAX >> (64 - bits) : 0;
    timestampPeriod_ = props.limits.timestampPeriod;
    std::strncpy(deviceName_, props.deviceName, sizeof(deviceName_) - 1);
    deviceName_[sizeof(deviceName_) - 1] = '\0';
    if (residentTerrain_) {
        VkPhysicalDeviceIDProperties ids{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p.pNext = &ids;
        vkGetPhysicalDeviceProperties2(physical_, &p);
        int count = 0, match = -1;
        cudaGetDeviceCount(&count);
        for (int i=0;i<count;++i) {
            cudaDeviceProp c{};
            if (cudaGetDeviceProperties(&c,i)==cudaSuccess && std::memcmp(c.uuid.bytes,ids.deviceUUID,VK_UUID_SIZE)==0) match=i;
        }
        if (match<0 || cudaSetDevice(match)!=cudaSuccess)
            throw std::runtime_error("Resident terrain requires CUDA and Vulkan on the same GPU; use --cpu-terrain.");
    }
    std::printf("GPU: %s\n", props.deviceName);
    std::fflush(stdout);
}

void Renderer::createDevice() {
    float priority = 1.0f;
    VkDeviceQueueCreateInfo qi{};
    qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qi.queueFamilyIndex = queueFamily_;
    qi.queueCount = 1;
    qi.pQueuePriorities = &priority;

    VkPhysicalDeviceFeatures supported;
    vkGetPhysicalDeviceFeatures(physical_, &supported);
    VkPhysicalDeviceFeatures enabled{};
    hasFillModeNonSolid_ = supported.fillModeNonSolid == VK_TRUE;
    enabled.fillModeNonSolid = supported.fillModeNonSolid;

    std::vector<const char*> ext{VK_KHR_SWAPCHAIN_EXTENSION_NAME};
#ifdef _WIN32
    if (residentTerrain_) {
        ext.push_back(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
        ext.push_back(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
    }
#else
    if (residentTerrain_) throw std::runtime_error("Resident terrain currently requires Win32 external memory; use --cpu-terrain.");
#endif
    VkDeviceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    ci.queueCreateInfoCount = 1;
    ci.pQueueCreateInfos = &qi;
    ci.enabledExtensionCount = (uint32_t)ext.size();
    ci.ppEnabledExtensionNames = ext.data();
    ci.pEnabledFeatures = &enabled;
    check(vkCreateDevice(physical_, &ci, nullptr, &device_), "vkCreateDevice");
    vkGetDeviceQueue(device_, queueFamily_, 0, &queue_);

    VkCommandPoolCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pi.queueFamilyIndex = queueFamily_;
    check(vkCreateCommandPool(device_, &pi, nullptr, &commandPool_), "vkCreateCommandPool");
}

void Renderer::createRenderPass() {
    // Surface format: prefer 8-bit sRGB.
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &n, formats.data());
    if (formats.empty()) throw std::runtime_error("Surface reports no formats");
    surfaceFormat_ = formats[0];
    for (auto& f : formats)
        if ((f.format == VK_FORMAT_B8G8R8A8_SRGB || f.format == VK_FORMAT_R8G8B8A8_SRGB) &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            surfaceFormat_ = f;
            break;
        }

    for (VkFormat f : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_X8_D24_UNORM_PACK32, VK_FORMAT_D16_UNORM}) {
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(physical_, f, &fp);
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
            depthFormat_ = f;
            break;
        }
    }

    VkAttachmentDescription att[2]{};
    att[0].format = surfaceFormat_.format;
    att[0].samples = VK_SAMPLE_COUNT_1_BIT;
    att[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[0].finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    att[1].format = depthFormat_;
    att[1].samples = VK_SAMPLE_COUNT_1_BIT;
    att[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference colorRef{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depthRef{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &colorRef;
    sub.pDepthStencilAttachment = &depthRef;

    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dep.srcAccessMask = 0;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    ci.attachmentCount = 2;
    ci.pAttachments = att;
    ci.subpassCount = 1;
    ci.pSubpasses = &sub;
    ci.dependencyCount = 1;
    ci.pDependencies = &dep;
    check(vkCreateRenderPass(device_, &ci, nullptr, &renderPass_), "vkCreateRenderPass");
}

void Renderer::createSwapchain() {
    VkSurfaceCapabilitiesKHR caps;
    check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_, surface_, &caps), "surface capabilities");

    extent_ = caps.currentExtent;
    if (extent_.width == 0xFFFFFFFFu) {
        int w, h;
        glfwGetFramebufferSize(window_, &w, &h);
        extent_.width = std::min(std::max((uint32_t)w, caps.minImageExtent.width), caps.maxImageExtent.width);
        extent_.height = std::min(std::max((uint32_t)h, caps.minImageExtent.height), caps.maxImageExtent.height);
    }
    uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount > 0 && imageCount > caps.maxImageCount) imageCount = caps.maxImageCount;

    VkCompositeAlphaFlagBitsKHR alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & alpha)) {
        for (VkCompositeAlphaFlagBitsKHR a : {VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR, VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
                                              VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR})
            if (caps.supportedCompositeAlpha & a) {
                alpha = a;
                break;
            }
    }

    VkSwapchainCreateInfoKHR ci{};
    ci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    ci.surface = surface_;
    ci.minImageCount = imageCount;
    ci.imageFormat = surfaceFormat_.format;
    ci.imageColorSpace = surfaceFormat_.colorSpace;
    ci.imageExtent = extent_;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    swapchainReadable_ = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
    if (swapchainReadable_) ci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT; // screenshots
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = alpha;
    presentMode_ = VK_PRESENT_MODE_FIFO_KHR; // vsync, always available
    if (!vsync_) {
        uint32_t count = 0;
        check(vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &count, nullptr), "present mode count");
        std::vector<VkPresentModeKHR> modes(count);
        check(vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &count, modes.data()), "present modes");
        modes.resize(count);
        // Immediate removes the refresh-rate cap. Mailbox also allows rendering
        // without waiting for refresh, and avoids tearing where supported.
        if (std::find(modes.begin(), modes.end(), VK_PRESENT_MODE_IMMEDIATE_KHR) != modes.end())
            presentMode_ = VK_PRESENT_MODE_IMMEDIATE_KHR;
        else if (std::find(modes.begin(), modes.end(), VK_PRESENT_MODE_MAILBOX_KHR) != modes.end())
            presentMode_ = VK_PRESENT_MODE_MAILBOX_KHR;
    }
    ci.presentMode = presentMode_;
    ci.clipped = VK_TRUE;
    check(vkCreateSwapchainKHR(device_, &ci, nullptr, &swapchain_), "vkCreateSwapchainKHR");

    uint32_t n = 0;
    vkGetSwapchainImagesKHR(device_, swapchain_, &n, nullptr);
    swapImages_.resize(n);
    vkGetSwapchainImagesKHR(device_, swapchain_, &n, swapImages_.data());

    // Depth buffer.
    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = depthFormat_;
    ii.extent = {extent_.width, extent_.height, 1};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    check(vkCreateImage(device_, &ii, nullptr, &depthImage_), "depth image");
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device_, depthImage_, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(vkAllocateMemory(device_, &ai, nullptr, &depthMemory_), "depth memory");
    vkBindImageMemory(device_, depthImage_, depthMemory_, 0);

    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.subresourceRange.levelCount = 1;
    vi.subresourceRange.layerCount = 1;
    vi.image = depthImage_;
    vi.format = depthFormat_;
    vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    check(vkCreateImageView(device_, &vi, nullptr, &depthView_), "depth view");

    swapViews_.resize(n);
    framebuffers_.resize(n);
    renderFinished_.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        vi.image = swapImages_[i];
        vi.format = surfaceFormat_.format;
        vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        check(vkCreateImageView(device_, &vi, nullptr, &swapViews_[i]), "swapchain view");

        VkImageView views[2] = {swapViews_[i], depthView_};
        VkFramebufferCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fi.renderPass = renderPass_;
        fi.attachmentCount = 2;
        fi.pAttachments = views;
        fi.width = extent_.width;
        fi.height = extent_.height;
        fi.layers = 1;
        check(vkCreateFramebuffer(device_, &fi, nullptr, &framebuffers_[i]), "framebuffer");

        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        check(vkCreateSemaphore(device_, &si, nullptr, &renderFinished_[i]), "semaphore");
    }
}

void Renderer::destroySwapchain() {
    for (auto f : framebuffers_) vkDestroyFramebuffer(device_, f, nullptr);
    for (auto v : swapViews_) vkDestroyImageView(device_, v, nullptr);
    for (auto s : renderFinished_) vkDestroySemaphore(device_, s, nullptr);
    framebuffers_.clear();
    swapViews_.clear();
    renderFinished_.clear();
    if (depthView_) vkDestroyImageView(device_, depthView_, nullptr);
    if (depthImage_) vkDestroyImage(device_, depthImage_, nullptr);
    if (depthMemory_) vkFreeMemory(device_, depthMemory_, nullptr);
    if (swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    depthView_ = VK_NULL_HANDLE;
    depthImage_ = VK_NULL_HANDLE;
    depthMemory_ = VK_NULL_HANDLE;
    swapchain_ = VK_NULL_HANDLE;
}

void Renderer::recreateSwapchain() {
    vkDeviceWaitIdle(device_);
    destroySwapchain();
    createSwapchain();
    resized_ = false;
}

// --------------------------------------------------------------- textures --

// Uploads layerCount square RGBA8 images as one array texture with a full mip
// chain. Returns the number of mip levels.
int Renderer::createTextureArray(const std::vector<uint8_t>& textures, int texSize, int layerCount, VkFormat format,
                                 VkImage& image, VkDeviceMemory& memory, VkImageView& view) {
    // Build the mip chain in linear light for sRGB RGB, with linear alpha.
    int mipLevels = 1;
    while ((texSize >> mipLevels) > 0) ++mipLevels;

    struct Region {
        VkDeviceSize offset;
        int mip, layer, size;
    };
    std::vector<uint8_t> data;
    std::vector<Region> regions;
    for (int layer = 0; layer < layerCount; ++layer) {
        std::vector<uint8_t> level(textures.begin() + (size_t)layer * texSize * texSize * 4,
                                   textures.begin() + (size_t)(layer + 1) * texSize * texSize * 4);
        int size = texSize;
        for (int mip = 0; mip < mipLevels; ++mip) {
            regions.push_back({(VkDeviceSize)data.size(), mip, layer, size});
            data.insert(data.end(), level.begin(), level.end());
            if (size == 1) break;
            int half = size / 2;
            auto next = downsampleRgba(level, size, format == VK_FORMAT_R8G8B8A8_SRGB);
            level.swap(next);
            size = half;
        }
    }

    VkBuffer staging;
    VkDeviceMemory stagingMem;
    createBuffer(data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, staging, stagingMem);
    void* mapped;
    vkMapMemory(device_, stagingMem, 0, data.size(), 0, &mapped);
    std::memcpy(mapped, data.data(), data.size());
    vkUnmapMemory(device_, stagingMem);

    VkImageCreateInfo ii{};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {(uint32_t)texSize, (uint32_t)texSize, 1};
    ii.mipLevels = (uint32_t)mipLevels;
    ii.arrayLayers = (uint32_t)layerCount;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    check(vkCreateImage(device_, &ii, nullptr, &image), "texture image");
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device_, image, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(vkAllocateMemory(device_, &ai, nullptr, &memory), "texture memory");
    vkBindImageMemory(device_, image, memory, 0);

    VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, (uint32_t)mipLevels, 0, (uint32_t)layerCount};
    VkCommandBuffer cmd = beginOneShot();
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange = all;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);

    std::vector<VkBufferImageCopy> copies;
    for (auto& r : regions) {
        VkBufferImageCopy c{};
        c.bufferOffset = r.offset;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)r.mip, (uint32_t)r.layer, 1};
        c.imageExtent = {(uint32_t)r.size, (uint32_t)r.size, 1};
        copies.push_back(c);
    }
    vkCmdCopyBufferToImage(cmd, staging, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, (uint32_t)copies.size(), copies.data());

    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    endOneShot(cmd);
    vkDestroyBuffer(device_, staging, nullptr);
    vkFreeMemory(device_, stagingMem, nullptr);

    VkImageViewCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vi.image = image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    vi.format = format;
    vi.subresourceRange = all;
    check(vkCreateImageView(device_, &vi, nullptr, &view), "texture view");
    return mipLevels;
}

void Renderer::createTextures(const std::vector<uint8_t>& textures, int texSize, int layerCount,
                              const std::vector<uint8_t>& sprites, int spriteSize, int spriteCount) {
    int mipLevels = createTextureArray(textures, texSize, layerCount, VK_FORMAT_R8G8B8A8_SRGB, texImage_, texMemory_, texView_);
    // The sprites stay in their authored (sRGB) values: the procedural
    // materials do their colour maths in that space and convert at the end.
    int spriteMips = createTextureArray(sprites, spriteSize, spriteCount, VK_FORMAT_R8G8B8A8_UNORM, spriteImage_, spriteMemory_, spriteView_);

    VkSamplerCreateInfo ssi{};
    ssi.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    ssi.magFilter = VK_FILTER_LINEAR;
    ssi.minFilter = VK_FILTER_LINEAR;
    ssi.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    ssi.addressModeU = ssi.addressModeV = ssi.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    ssi.maxLod = (float)(spriteMips - 1);
    check(vkCreateSampler(device_, &ssi, nullptr, &spriteSampler_), "sprite sampler");

    VkSamplerCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    si.magFilter = VK_FILTER_NEAREST; // crisp pixels up close
    si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    si.addressModeU = si.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT; // V may run past 1
    si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = (float)(mipLevels - 1);
    check(vkCreateSampler(device_, &si, nullptr, &sampler_), "sampler");

    std::vector<uint8_t> materials = loadMaterialTextures();
    int materialMips = createTextureArray(materials, MATERIAL_SIZE, 2 * TEX_COUNT,
                                          VK_FORMAT_R8G8B8A8_SRGB, materialImage_, materialMemory_, materialView_);
    si.magFilter = VK_FILTER_LINEAR;
    si.maxLod = float(materialMips - 1);
    check(vkCreateSampler(device_, &si, nullptr, &materialSampler_), "material sampler");
    // Same size and mip count as the materials, so the material sampler fits.
    createTextureArray(loadTreeTextures(materials, sprites), MATERIAL_SIZE, TREE_TEXTURE_ARRAY_LAYERS, VK_FORMAT_R8G8B8A8_SRGB,
                       treeImage_, treeMemory_, treeView_);

    // Binding 0 = classic blocks (+ classic tree layers), 1 = sprites,
    // 2 = 512px material packs, 3 = 512px tree textures for those packs.
    constexpr uint32_t kBindings = 4;
    VkDescriptorSetLayoutBinding bindings[kBindings]{};
    for (uint32_t i = 0; i < kBindings; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo li{};
    li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    li.bindingCount = kBindings;
    li.pBindings = bindings;
    check(vkCreateDescriptorSetLayout(device_, &li, nullptr, &setLayout_), "set layout");

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kBindings};
    VkDescriptorPoolCreateInfo pi{};
    pi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pi.maxSets = 1;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &ps;
    check(vkCreateDescriptorPool(device_, &pi, nullptr, &descriptorPool_), "descriptor pool");

    VkDescriptorSetAllocateInfo dai{};
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = descriptorPool_;
    dai.descriptorSetCount = 1;
    dai.pSetLayouts = &setLayout_;
    check(vkAllocateDescriptorSets(device_, &dai, &descriptorSet_), "descriptor set");

    VkDescriptorImageInfo imgs[kBindings] = {{sampler_, texView_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                             {spriteSampler_, spriteView_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                             {materialSampler_, materialView_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                                             {materialSampler_, treeView_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
    VkWriteDescriptorSet w[kBindings]{};
    for (uint32_t i = 0; i < kBindings; ++i) {
        w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[i].dstSet = descriptorSet_;
        w[i].dstBinding = i;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[i].pImageInfo = &imgs[i];
    }
    vkUpdateDescriptorSets(device_, kBindings, w, 0, nullptr);
}

// -------------------------------------------------------------- pipelines --

VkShaderModule Renderer::makeShader(const uint32_t* code, size_t bytes) {
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = bytes;
    ci.pCode = code;
    VkShaderModule m;
    check(vkCreateShaderModule(device_, &ci, nullptr, &m), "shader module");
    return m;
}

void Renderer::createPipelines() {
    // Layouts.
    {
        VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(TerrainPush)};
        VkPipelineLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        ci.setLayoutCount = 1;
        ci.pSetLayouts = &setLayout_;
        ci.pushConstantRangeCount = 1;
        ci.pPushConstantRanges = &range;
        check(vkCreatePipelineLayout(device_, &ci, nullptr, &terrainLayout_), "terrain layout");
    }
    {
        VkPushConstantRange range{VK_SHADER_STAGE_VERTEX_BIT, 0, 64};
        VkPipelineLayoutCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        ci.pushConstantRangeCount = 1;
        ci.pPushConstantRanges = &range;
        check(vkCreatePipelineLayout(device_, &ci, nullptr, &lineLayout_), "line layout");
    }

    auto build = [&](VkShaderModule vs, VkShaderModule fs, const VkVertexInputBindingDescription& binding,
                     const std::vector<VkVertexInputAttributeDescription>& attrs, VkPrimitiveTopology topology,
                     VkPolygonMode polygonMode, VkCullModeFlags cull, VkPipelineLayout layout, uint32_t instanceStride = 0) {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1] = stages[0];
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;

        VkPipelineVertexInputStateCreateInfo vin{};
        vin.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkVertexInputBindingDescription bindings[] = {binding, {1, instanceStride, VK_VERTEX_INPUT_RATE_INSTANCE}};
        vin.vertexBindingDescriptionCount = instanceStride ? 2 : 1;
        vin.pVertexBindingDescriptions = bindings;
        vin.vertexAttributeDescriptionCount = (uint32_t)attrs.size();
        vin.pVertexAttributeDescriptions = attrs.data();

        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = topology;

        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1;
        vp.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = polygonMode;
        rs.cullMode = cull;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = VK_TRUE;
        ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

        VkPipelineColorBlendAttachmentState blendAtt{};
        blendAtt.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        VkPipelineColorBlendStateCreateInfo blend{};
        blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        blend.attachmentCount = 1;
        blend.pAttachments = &blendAtt;

        VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 2;
        dyn.pDynamicStates = dynStates;

        VkGraphicsPipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.stageCount = 2;
        ci.pStages = stages;
        ci.pVertexInputState = &vin;
        ci.pInputAssemblyState = &ia;
        ci.pViewportState = &vp;
        ci.pRasterizationState = &rs;
        ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &ds;
        ci.pColorBlendState = &blend;
        ci.pDynamicState = &dyn;
        ci.layout = layout;
        ci.renderPass = renderPass_;
        ci.subpass = 0;
        VkPipeline p;
        check(vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, &p), "graphics pipeline");
        return p;
    };

    VkShaderModule tv = makeShader(TERRAIN_VERT, sizeof(TERRAIN_VERT));
    VkShaderModule tf = makeShader(TERRAIN_FRAG, sizeof(TERRAIN_FRAG));
    VkShaderModule tc = makeShader(TERRAIN_CUTOUT_FRAG, sizeof(TERRAIN_CUTOUT_FRAG));
    VkShaderModule lv = makeShader(LINE_VERT, sizeof(LINE_VERT));
    VkShaderModule lf = makeShader(LINE_FRAG, sizeof(LINE_FRAG));

    VkVertexInputBindingDescription tb{0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    std::vector<VkVertexInputAttributeDescription> ta = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(Vertex, pos)},
        {1, 0, VK_FORMAT_R8G8B8A8_SNORM, (uint32_t)offsetof(Vertex, normal)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, (uint32_t)offsetof(Vertex, uv)},
        {3, 0, VK_FORMAT_R8G8B8A8_UINT, (uint32_t)offsetof(Vertex, layers)},
        {4, 0, VK_FORMAT_R8G8B8A8_UNORM, (uint32_t)offsetof(Vertex, blend)},
    };
    terrainPipeline_ = build(tv, tf, tb, ta, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_POLYGON_MODE_FILL,
                             VK_CULL_MODE_BACK_BIT, terrainLayout_);
    cutoutPipeline_ = build(tv, tc, tb, ta, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_POLYGON_MODE_FILL,
                            VK_CULL_MODE_NONE, terrainLayout_);
    if (hasFillModeNonSolid_)
        wireframePipeline_ = build(tv, tf, tb, ta, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_POLYGON_MODE_LINE,
                                   VK_CULL_MODE_BACK_BIT, terrainLayout_);

    auto ca = ta;
    ca.push_back({5, 1, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ClumpInstance, center)});
    ca.push_back({6, 1, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ClumpInstance, radii)});
    ca.push_back({7, 1, VK_FORMAT_R32G32_SFLOAT, offsetof(ClumpInstance, cosine)});
    ca.push_back({8, 1, VK_FORMAT_R32G32B32_SFLOAT, offsetof(ClumpInstance, tint)});
    VkShaderModule cv = makeShader(CLUMP_VERT, sizeof(CLUMP_VERT));
    clumpPipeline_ = build(cv, tc, tb, ca, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_POLYGON_MODE_FILL,
                           VK_CULL_MODE_NONE, terrainLayout_, sizeof(ClumpInstance));
    vkDestroyShaderModule(device_, cv, nullptr);
    auto fa=ta;
    fa.push_back({5,1,VK_FORMAT_R32G32B32A32_SFLOAT,0});
    VkShaderModule fv=makeShader(FOREST_VERT,sizeof(FOREST_VERT));
    forestSolid_=build(fv,tf,tb,fa,VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,VK_POLYGON_MODE_FILL,VK_CULL_MODE_BACK_BIT,terrainLayout_,16);
    forestCards_=build(fv,tc,tb,fa,VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,VK_POLYGON_MODE_FILL,VK_CULL_MODE_NONE,terrainLayout_,16);
    if(hasFillModeNonSolid_) forestWire_=build(fv,tf,tb,fa,VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,VK_POLYGON_MODE_LINE,VK_CULL_MODE_BACK_BIT,terrainLayout_,16);
    vkDestroyShaderModule(device_,fv,nullptr);

    VkVertexInputBindingDescription lb{0, sizeof(LineVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    std::vector<VkVertexInputAttributeDescription> la = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, (uint32_t)offsetof(LineVertex, pos)},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, (uint32_t)offsetof(LineVertex, color)},
    };
    linePipeline_ = build(lv, lf, lb, la, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, lineLayout_);

    vkDestroyShaderModule(device_, tv, nullptr);
    vkDestroyShaderModule(device_, tf, nullptr);
    vkDestroyShaderModule(device_, tc, nullptr);
    vkDestroyShaderModule(device_, lv, nullptr);
    vkDestroyShaderModule(device_, lf, nullptr);
}

void Renderer::createFrameResources() {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = commandPool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = FRAMES;
    check(vkAllocateCommandBuffers(device_, &ai, commandBuffers_), "command buffers");

    VkSemaphoreCreateInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (int i = 0; i < FRAMES; ++i) {
        check(vkCreateSemaphore(device_, &si, nullptr, &imageAvailable_[i]), "semaphore");
        check(vkCreateFence(device_, &fi, nullptr, &inFlight_[i]), "fence");
        lineCapacity_[i]=1024;
        createBuffer(lineCapacity_[i] * sizeof(LineVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, lineBuffers_[i], lineMemory_[i]);
        vkMapMemory(device_, lineMemory_[i], 0, VK_WHOLE_SIZE, 0, &lineMapped_[i]);
    }
}

// ---------------------------------------------------------------- helpers --

uint32_t Renderer::findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags props) const {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(physical_, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((typeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
    throw std::runtime_error("No suitable GPU memory type");
}

void Renderer::createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, VkBuffer& buffer,
                            VkDeviceMemory& memory) {
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device_, &bi, nullptr, &buffer), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(device_, buffer, &req);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = findMemoryType(req.memoryTypeBits, props);
    check(vkAllocateMemory(device_, &ai, nullptr, &memory), "vkAllocateMemory");
    vkBindBufferMemory(device_, buffer, memory, 0);
}

VkCommandBuffer Renderer::beginOneShot() {
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = commandPool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd;
    check(vkAllocateCommandBuffers(device_, &ai, &cmd), "one-shot command buffer");
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    return cmd;
}

void Renderer::endOneShot(VkCommandBuffer cmd) {
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    check(vkQueueSubmit(queue_, 1, &si, VK_NULL_HANDLE), "one-shot submit");
    vkQueueWaitIdle(queue_);
    vkFreeCommandBuffers(device_, commandPool_, 1, &cmd);
}

// ----------------------------------------------------------------- meshes --

ResidentMeshBatch Renderer::createResidentBatch(uint32_t vertices, uint32_t indices) {
#ifdef _WIN32
    if (!residentTerrain_) throw std::runtime_error("Resident terrain interop was not enabled");
    auto s = std::make_shared<SharedMeshStorage>();
    s->device = device_;
    s->indexOffset = VkDeviceSize(vertices)*sizeof(Vertex);
    VkDeviceSize bytes=s->indexOffset+VkDeviceSize(indices)*sizeof(uint32_t);
    VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    external.handleTypes=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.pNext=&external; bi.size=bytes;
    bi.usage=VK_BUFFER_USAGE_VERTEX_BUFFER_BIT|VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device_,&bi,nullptr,&s->buffer),"create resident buffer");
    VkMemoryRequirements req{};vkGetBufferMemoryRequirements(device_,s->buffer,&req);
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.buffer=s->buffer;
    VkExportMemoryAllocateInfo exportInfo{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
    exportInfo.handleTypes=external.handleTypes;exportInfo.pNext=&dedicated;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext=&exportInfo;ai.allocationSize=req.size;
    ai.memoryTypeIndex=findMemoryType(req.memoryTypeBits,VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check(vkAllocateMemory(device_,&ai,nullptr,&s->memory),"allocate resident memory");
    check(vkBindBufferMemory(device_,s->buffer,s->memory,0),"bind resident memory");
    auto cudaCheck=[](cudaError_t e) {if(e!=cudaSuccess)throw std::runtime_error(std::string("CUDA interop: ")+cudaGetErrorString(e));};
    struct Handle { HANDLE value=nullptr; ~Handle(){if(value)CloseHandle(value);} } memoryHandle, semaphoreHandle;
    auto getMemory=(PFN_vkGetMemoryWin32HandleKHR)vkGetDeviceProcAddr(device_,"vkGetMemoryWin32HandleKHR");
    auto getSemaphore=(PFN_vkGetSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(device_,"vkGetSemaphoreWin32HandleKHR");
    if(!getMemory||!getSemaphore)throw std::runtime_error("Vulkan Win32 external handles unavailable");
    VkMemoryGetWin32HandleInfoKHR hi{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
    hi.memory=s->memory;hi.handleType=VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    check(getMemory(device_,&hi,&memoryHandle.value),"export resident memory");
    cudaExternalMemoryHandleDesc md{};md.type=cudaExternalMemoryHandleTypeOpaqueWin32;
    md.handle.win32.handle=memoryHandle.value;md.size=req.size;md.flags=cudaExternalMemoryDedicated;
    cudaCheck(cudaImportExternalMemory(&s->external,&md));
    cudaExternalMemoryBufferDesc bd{};bd.size=bytes;
    cudaCheck(cudaExternalMemoryGetMappedBuffer(&s->mapped,s->external,&bd));
    VkExportSemaphoreCreateInfo es{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    es.handleTypes=VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};si.pNext=&es;
    check(vkCreateSemaphore(device_,&si,nullptr,&s->ready),"create resident semaphore");
    VkSemaphoreGetWin32HandleInfoKHR sh{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
    sh.semaphore=s->ready;sh.handleType=VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
    check(getSemaphore(device_,&sh,&semaphoreHandle.value),"export resident semaphore");
    cudaExternalSemaphoreHandleDesc sd{};sd.type=cudaExternalSemaphoreHandleTypeOpaqueWin32;
    sd.handle.win32.handle=semaphoreHandle.value;
    cudaCheck(cudaImportExternalSemaphore(&s->cudaReady,&sd));
    // New allocations are released to CUDA before it writes. Existing render
    // meshes are immutable and retired only after their frame fences complete.
    VkCommandBuffer cmd=beginOneShot();
    VkBufferMemoryBarrier release{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    release.srcQueueFamilyIndex=queueFamily_;release.dstQueueFamilyIndex=VK_QUEUE_FAMILY_EXTERNAL;
    release.buffer=s->buffer;release.offset=0;release.size=VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,0,0,nullptr,1,&release,0,nullptr);
    endOneShot(cmd);
    return {s,s->mapped,(char*)s->mapped+s->indexOffset,(void*)s->cudaReady};
#else
    throw std::runtime_error("Win32 CUDA/Vulkan interop required");
#endif
}

Mesh* Renderer::createResidentView(const ResidentMeshBatch& batch,uint32_t firstIndex,uint32_t count) {
    if(!count)return nullptr;
    auto* m=new Mesh();m->shared=batch.storage;m->buffer=batch.storage->buffer;
    m->indexOffset=batch.storage->indexOffset+VkDeviceSize(firstIndex)*4;m->indexCount=count;
    return m;
}

void Renderer::publishResidentBatch(const ResidentMeshBatch& batch) {
    pendingResident_.push_back(batch.storage);
}

Mesh* Renderer::createMesh(const std::vector<Vertex>& vertices, const std::vector<uint32_t>& sourceIndices) {
    if (vertices.empty() || sourceIndices.empty()) return nullptr;
    // Leaf-card triangles go last so they can be drawn with the cutout pipeline.
    std::vector<uint32_t> indices;
    indices.reserve(sourceIndices.size());
    std::vector<uint32_t> cards;
    std::vector<CardRange> ranges;
    for (size_t i = 0; i + 2 < sourceIndices.size(); i += 3) {
        const Vertex& v = vertices[sourceIndices[i]];
        bool card = isTreeCardVertex(v);
        if (card) {
            int slot = ((int)(uint8_t)v.normal[3] << 8 | v.blend[3]) - 1;
            if (ranges.empty() || ranges.back().treeSlot != slot)
                ranges.push_back({(uint32_t)cards.size(), 0, slot});
            ranges.back().count += 3;
        }
        auto& dst = card ? cards : indices;
        dst.insert(dst.end(), sourceIndices.begin() + (std::ptrdiff_t)i, sourceIndices.begin() + (std::ptrdiff_t)i + 3);
    }
    const uint32_t opaqueCount = (uint32_t)indices.size();
    indices.insert(indices.end(), cards.begin(), cards.end());
    VkDeviceSize vbytes = vertices.size() * sizeof(Vertex);
    VkDeviceSize ibytes = indices.size() * sizeof(uint32_t);
    VkDeviceSize total = vbytes + ibytes;

    VkBuffer staging;
    VkDeviceMemory stagingMem;
    createBuffer(total, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, staging, stagingMem);
    void* mapped;
    vkMapMemory(device_, stagingMem, 0, total, 0, &mapped);
    std::memcpy(mapped, vertices.data(), (size_t)vbytes);
    std::memcpy((char*)mapped + vbytes, indices.data(), (size_t)ibytes);
    vkUnmapMemory(device_, stagingMem);

    Mesh* m = new Mesh();
    m->cardRanges = std::move(ranges);
    m->indexOffset = vbytes; // sizeof(Vertex) is a multiple of 4, so indices stay aligned
    m->indexCount = opaqueCount;
    m->cutoutIndexCount = (uint32_t)cards.size();
    createBuffer(total, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, m->buffer, m->memory);

    VkCommandBuffer cmd = beginOneShot();
    VkBufferCopy copy{0, 0, total};
    vkCmdCopyBuffer(cmd, staging, m->buffer, 1, &copy);
    endOneShot(cmd);
    vkDestroyBuffer(device_, staging, nullptr);
    vkFreeMemory(device_, stagingMem, nullptr);
    return m;
}

void Renderer::destroyMesh(Mesh* mesh) {
    if (mesh) retired_.push_back({frameCounter_, mesh});
}

void Renderer::freeMeshNow(Mesh* mesh) {
    if (!mesh->shared) {
        vkDestroyBuffer(device_, mesh->buffer, nullptr);
        vkFreeMemory(device_, mesh->memory, nullptr);
    }
    delete mesh;
}

void Renderer::collectRetired(bool all) {
    size_t keep = 0;
    for (size_t i = 0; i < retired_.size(); ++i) {
        // A mesh may still be referenced by command buffers of the frames in flight.
        if (all || frameCounter_ >= retired_[i].frame + FRAMES + 1) freeMeshNow(retired_[i].mesh);
        else retired_[keep++] = retired_[i];
    }
    retired_.resize(keep);
}

// ------------------------------------------------------------------ frame --

namespace {
// Minimal PNG writer (RGB, uncompressed deflate) for screenshots.
bool writePng(const std::string& path, const uint8_t* rgba, int w, int h, bool bgr) {
    static uint32_t crcTable[256];
    if (!crcTable[1])
        for (uint32_t n = 0; n < 256; ++n) {
            uint32_t c = n;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            crcTable[n] = c;
        }
    std::vector<uint8_t> raw;
    raw.reserve((size_t)h * (w * 3 + 1));
    for (int y = 0; y < h; ++y) {
        raw.push_back(0); // filter: none
        for (int x = 0; x < w; ++x) {
            const uint8_t* p = rgba + ((size_t)y * w + x) * 4;
            raw.push_back(bgr ? p[2] : p[0]);
            raw.push_back(p[1]);
            raw.push_back(bgr ? p[0] : p[2]);
        }
    }
    std::vector<uint8_t> z = {0x78, 0x01};
    uint32_t a = 1, b = 0;
    for (uint8_t v : raw) {
        a = (a + v) % 65521u;
        b = (b + a) % 65521u;
    }
    for (size_t off = 0; off < raw.size() || off == 0;) {
        size_t n = std::min<size_t>(65535, raw.size() - off);
        bool last = off + n == raw.size();
        z.push_back(last ? 1 : 0);
        z.push_back((uint8_t)(n & 0xFF));
        z.push_back((uint8_t)(n >> 8));
        z.push_back((uint8_t)(~n & 0xFF));
        z.push_back((uint8_t)((~n >> 8) & 0xFF));
        z.insert(z.end(), raw.begin() + off, raw.begin() + off + n);
        off += n;
        if (last) break;
    }
    uint32_t adler = (b << 16) | a;
    for (int i = 3; i >= 0; --i) z.push_back((uint8_t)(adler >> (8 * i)));

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    auto be32 = [&](uint32_t v) {
        uint8_t q[4] = {(uint8_t)(v >> 24), (uint8_t)(v >> 16), (uint8_t)(v >> 8), (uint8_t)v};
        std::fwrite(q, 1, 4, f);
    };
    auto chunk = [&](const char* type, const std::vector<uint8_t>& data) {
        be32((uint32_t)data.size());
        uint32_t c = 0xFFFFFFFFu;
        for (int i = 0; i < 4; ++i) c = crcTable[(c ^ (uint8_t)type[i]) & 0xFF] ^ (c >> 8);
        for (uint8_t v : data) c = crcTable[(c ^ v) & 0xFF] ^ (c >> 8);
        std::fwrite(type, 1, 4, f);
        if (!data.empty()) std::fwrite(data.data(), 1, data.size(), f);
        be32(c ^ 0xFFFFFFFFu);
    };
    const uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::fwrite(sig, 1, 8, f);
    std::vector<uint8_t> ihdr = {(uint8_t)(w >> 24), (uint8_t)(w >> 16), (uint8_t)(w >> 8), (uint8_t)w,
                                 (uint8_t)(h >> 24), (uint8_t)(h >> 16), (uint8_t)(h >> 8), (uint8_t)h,
                                 8, 2, 0, 0, 0};
    chunk("IHDR", ihdr);
    chunk("IDAT", z);
    chunk("IEND", {});
    return std::fclose(f) == 0;
}
} // namespace

void Renderer::drawFrame(const FrameParams& params, const std::vector<DrawItem>& items,
                         const std::vector<LineVertex>& worldLines, const std::vector<LineVertex>& hudLines) {
    int fbw, fbh;
    glfwGetFramebufferSize(window_, &fbw, &fbh);
    if (fbw == 0 || fbh == 0) return; // minimised

    const auto profileTime = [&] { return params.timeFoliage ? glfwGetTime() : 0.0; };
    double waitStart = profileTime();
    vkWaitForFences(device_, 1, &inFlight_[frame_], VK_TRUE, UINT64_MAX);
    if (params.timeFoliage && timestampMask_ && !foliageQueries_) {
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = 3 * FRAMES;
        check(vkCreateQueryPool(device_, &info, nullptr, &foliageQueries_), "foliage timestamp pool");
    }
    uint32_t query = 3 * frame_;
    if (timedFrame_[frame_]) {
        uint64_t ticks[3];
        if (vkGetQueryPoolResults(device_, foliageQueries_, query, 3, sizeof(ticks), ticks, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            cardMs = ((ticks[2] - ticks[1]) & timestampMask_) * double(timestampPeriod_) * 1e-6;
            sceneMs = ((ticks[2] - ticks[0]) & timestampMask_) * double(timestampPeriod_) * 1e-6;
        }
    }
    collectRetired(false);

    uint32_t imageIndex = 0;
    VkResult acq = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, imageAvailable_[frame_], VK_NULL_HANDLE, &imageIndex);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
        recreateSwapchain();
        return;
    }
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) check(acq, "vkAcquireNextImageKHR");
    double recordStart = profileTime();
    vkResetFences(device_, 1, &inFlight_[frame_]);

    // This frame's fence has signalled, so its instance buffer can be reused or grown.
    const bool forest=params.forest!=nullptr;
    const uint64_t revision=forest ? params.forest->revision : params.clumpRevision;
    if ((forest || params.clumps) && (uploadedClumps_[frame_] != revision || uploadedForest_[frame_]!=forest)) {
        uploadedClumps_[frame_] = revision;
        uploadedForest_[frame_]=forest;
        ++clumpUploads;
        size_t count = 0;
        if(forest) count=params.forest->transforms.size();
        else for (const auto& batch : *params.clumps) count += batch.instances.size();
        if (count > clumpCapacity_[frame_]) {
            if (clumpMapped_[frame_]) vkUnmapMemory(device_, clumpMemory_[frame_]);
            vkDestroyBuffer(device_, clumpBuffers_[frame_], nullptr);
            vkFreeMemory(device_, clumpMemory_[frame_], nullptr);
            clumpCapacity_[frame_] = std::max(count, 2 * clumpCapacity_[frame_]);
            createBuffer(clumpCapacity_[frame_] * sizeof(ClumpInstance), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         clumpBuffers_[frame_], clumpMemory_[frame_]);
            check(vkMapMemory(device_, clumpMemory_[frame_], 0, VK_WHOLE_SIZE, 0, &clumpMapped_[frame_]), "map foliage instances");
        }
        auto* dst = static_cast<ClumpInstance*>(clumpMapped_[frame_]);
        if(forest) {
            if(count) std::memcpy(dst,params.forest->transforms.data(),count*sizeof(std::array<float,4>));
        } else for (const auto& batch : *params.clumps) {
            if (batch.instances.empty()) continue;
            std::memcpy(dst, batch.instances.data(), batch.instances.size() * sizeof(ClumpInstance));
            dst += batch.instances.size();
        }
    }

    // Line vertices for this frame.
    uint32_t worldCount=uint32_t(worldLines.size()),hudCount=uint32_t(hudLines.size());
    auto& lineCapacity=lineCapacity_[frame_];
    if(worldCount+hudCount>lineCapacity) {
        // This frame's fence has signalled. Other frames retain their own mapped buffers.
        vkUnmapMemory(device_,lineMemory_[frame_]);
        vkDestroyBuffer(device_,lineBuffers_[frame_],nullptr);
        vkFreeMemory(device_,lineMemory_[frame_],nullptr);
        lineCapacity=std::max(size_t(worldCount+hudCount),lineCapacity*2);
        createBuffer(lineCapacity*sizeof(LineVertex),VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,lineBuffers_[frame_],lineMemory_[frame_]);
        check(vkMapMemory(device_,lineMemory_[frame_],0,VK_WHOLE_SIZE,0,&lineMapped_[frame_]),"map brush guides");
    }
    if (worldCount) std::memcpy(lineMapped_[frame_], worldLines.data(), worldCount * sizeof(LineVertex));
    if (hudCount)
        std::memcpy((char*)lineMapped_[frame_] + worldCount * sizeof(LineVertex), hudLines.data(), hudCount * sizeof(LineVertex));

    VkCommandBuffer cmd = commandBuffers_[frame_];
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    vkBeginCommandBuffer(cmd, &bi);

    for(const auto& s:pendingResident_) {
        VkBufferMemoryBarrier acquire{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        acquire.srcQueueFamilyIndex=VK_QUEUE_FAMILY_EXTERNAL;acquire.dstQueueFamilyIndex=queueFamily_;
        acquire.dstAccessMask=VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT|VK_ACCESS_INDEX_READ_BIT;
        acquire.buffer=s->buffer;acquire.offset=0;acquire.size=VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,0,0,nullptr,1,&acquire,0,nullptr);
    }

    timedFrame_[frame_] = params.timeFoliage && foliageQueries_;
    if (timedFrame_[frame_]) {
        vkCmdResetQueryPool(cmd, foliageQueries_, query, 3);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, foliageQueries_, query);
    }
    VkClearValue clears[2]{};
    clears[0].color = {{params.skyColor.x, params.skyColor.y, params.skyColor.z, 1.0f}};
    clears[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo rp{};
    rp.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rp.renderPass = renderPass_;
    rp.framebuffer = framebuffers_[imageIndex];
    rp.renderArea.extent = extent_;
    rp.clearValueCount = 2;
    rp.pClearValues = clears;
    vkCmdBeginRenderPass(cmd, &rp, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport viewport{0, 0, (float)extent_.width, (float)extent_.height, 0.0f, 1.0f};
    VkRect2D scissor{{0, 0}, extent_};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    // Terrain.
    bool wire = params.wireframe && wireframePipeline_ != VK_NULL_HANDLE;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, wire ? wireframePipeline_ : terrainPipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, terrainLayout_, 0, 1, &descriptorSet_, 0, nullptr);
    TerrainPush push{};
    std::memcpy(push.viewProj, params.viewProj.m, sizeof(push.viewProj));
    push.camPos[0] = params.camPos.x; push.camPos[1] = params.camPos.y; push.camPos[2] = params.camPos.z;
    push.camPos[3] = params.fogStart;
    push.sunDir[0] = params.sunDir.x; push.sunDir[1] = params.sunDir.y; push.sunDir[2] = params.sunDir.z;
    push.sunDir[3] = params.fogEnd;
    push.fogColor[0] = params.skyColor.x; push.fogColor[1] = params.skyColor.y; push.fogColor[2] = params.skyColor.z;
    push.fogColor[3] = float(params.materialMode);
    const VkShaderStageFlags stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    vkCmdPushConstants(cmd, terrainLayout_, stages, 0, sizeof(push), &push);
    for (const DrawItem& item : items) {
        float offset[4] = {item.offset.x, item.offset.y, item.offset.z, float(item.quarterTurns)};
        vkCmdPushConstants(cmd, terrainLayout_, stages, offsetof(TerrainPush, chunkOffset), sizeof(offset), offset);
        VkDeviceSize zero = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &item.mesh->buffer, &zero);
        vkCmdBindIndexBuffer(cmd, item.mesh->buffer, item.mesh->indexOffset, VK_INDEX_TYPE_UINT32);
        if (item.mesh->indexCount) vkCmdDrawIndexed(cmd, item.mesh->indexCount, 1, 0, 0, 0);
    }
    auto drawForest = [&](bool cards) {
        if (!forest || params.forest->draws.empty()) return;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          wire    ? forestWire_
                          : cards ? forestCards_
                                  : forestSolid_);
        for (const auto& batch : params.forest->draws) {
            const auto& mesh = *batch.mesh;
            uint32_t n = cards ? mesh.cutoutIndexCount : mesh.indexCount;
            if (!n) continue;
            VkBuffer buffers[] = {mesh.buffer, clumpBuffers_[frame_]};
            VkDeviceSize offsets[] = {0, 0};
            vkCmdBindVertexBuffers(cmd, 0, 2, buffers, offsets);
            vkCmdBindIndexBuffer(cmd, mesh.buffer, mesh.indexOffset, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, n, batch.count, cards ? mesh.indexCount : 0, 0, batch.first);
        }
    };
    drawForest(false);
    if (timedFrame_[frame_]) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, foliageQueries_, query + 1);
    // Leaf cards: same push constants, double-sided with alpha test. The
    // wireframe view keeps them in the wireframe pipeline.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, wire ? wireframePipeline_ : cutoutPipeline_);
    for (const DrawItem& item : items) {
        if (!params.drawLeafCards || !item.mesh->cutoutIndexCount) continue;
        float offset[4] = {item.offset.x, item.offset.y, item.offset.z, float(item.quarterTurns)};
        vkCmdPushConstants(cmd, terrainLayout_, stages, offsetof(TerrainPush, chunkOffset), sizeof(offset), offset);
        VkDeviceSize zero = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &item.mesh->buffer, &zero);
        vkCmdBindIndexBuffer(cmd, item.mesh->buffer, item.mesh->indexOffset, VK_INDEX_TYPE_UINT32);
        if (item.selectCards) {
            for (const CardRange& r : item.visibleCards)
                vkCmdDrawIndexed(cmd, r.count, 1, item.mesh->indexCount + r.first, 0, 0);
        } else {
            vkCmdDrawIndexed(cmd, item.mesh->cutoutIndexCount, 1, item.mesh->indexCount, 0, 0);
        }
    }

    if (params.clumps && params.drawLeafCards) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, clumpPipeline_);
        uint32_t firstInstance = 0;
        for (const auto& batch : *params.clumps) {
            if (batch.instances.empty()) continue;
            VkBuffer bindings[] = {batch.mesh->buffer, clumpBuffers_[frame_]};
            VkDeviceSize offsets[] = {0, 0};
            vkCmdBindVertexBuffers(cmd, 0, 2, bindings, offsets);
            vkCmdBindIndexBuffer(cmd, batch.mesh->buffer, batch.mesh->indexOffset, VK_INDEX_TYPE_UINT32);
            uint32_t count = (uint32_t)batch.instances.size();
            for (auto range : batch.visible)
                vkCmdDrawIndexed(cmd, batch.indexCount, range.count, batch.mesh->indexCount, 0, firstInstance + range.first);
            firstInstance += count;
        }
    }
    if(params.drawLeafCards) drawForest(true);
    if (timedFrame_[frame_]) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, foliageQueries_, query + 2);
    // Block outline (world space) and crosshair (screen space).
    if (worldCount + hudCount > 0) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, linePipeline_);
        VkDeviceSize zero = 0;
        vkCmdBindVertexBuffers(cmd, 0, 1, &lineBuffers_[frame_], &zero);
        if (worldCount) {
            vkCmdPushConstants(cmd, lineLayout_, VK_SHADER_STAGE_VERTEX_BIT, 0, 64, params.viewProj.m);
            vkCmdDraw(cmd, worldCount, 1, 0, 0);
        }
        if (hudCount) {
            Mat4 hud;
            hud.m[0] = 1.0f / aspect();
            vkCmdPushConstants(cmd, lineLayout_, VK_SHADER_STAGE_VERTEX_BIT, 0, 64, hud.m);
            vkCmdDraw(cmd, hudCount, 1, worldCount, 0);
        }
    }

    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(),cmd);
    vkCmdEndRenderPass(cmd);

    // Screenshot: copy the finished image out before it is presented.
    VkBuffer shotBuffer = VK_NULL_HANDLE;
    VkDeviceMemory shotMemory = VK_NULL_HANDLE;
    std::string shotPath;
    if (!screenshotPath_.empty() && swapchainReadable_) {
        shotPath.swap(screenshotPath_);
        createBuffer((VkDeviceSize)extent_.width * extent_.height * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, shotBuffer, shotMemory);
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = swapImages_[imageIndex];
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                             nullptr, 0, nullptr, 1, &b);
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {extent_.width, extent_.height, 1};
        vkCmdCopyImageToBuffer(cmd, swapImages_[imageIndex], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, shotBuffer, 1, &c);
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.dstAccessMask = 0;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &b);
    }
    check(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");

    std::vector<VkSemaphore> waits{imageAvailable_[frame_]};
    std::vector<VkPipelineStageFlags> waitStages{VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT};
    for(const auto& s:pendingResident_) {waits.push_back(s->ready);waitStages.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);}
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.waitSemaphoreCount = (uint32_t)waits.size();
    si.pWaitSemaphores = waits.data();
    si.pWaitDstStageMask = waitStages.data();
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &renderFinished_[imageIndex];
    double submitStart = profileTime();
    check(vkQueueSubmit(queue_, 1, &si, inFlight_[frame_]), "vkQueueSubmit");
    pendingResident_.clear();
    double submitted = profileTime();
    if (shotBuffer) {
        vkWaitForFences(device_, 1, &inFlight_[frame_], VK_TRUE, UINT64_MAX);
        void* mapped = nullptr;
        vkMapMemory(device_, shotMemory, 0, VK_WHOLE_SIZE, 0, &mapped);
        bool bgr = surfaceFormat_.format == VK_FORMAT_B8G8R8A8_SRGB || surfaceFormat_.format == VK_FORMAT_B8G8R8A8_UNORM;
        if (writePng(shotPath, (const uint8_t*)mapped, (int)extent_.width, (int)extent_.height, bgr))
            std::printf("Screenshot saved: %s\n", shotPath.c_str());
        else
            std::fprintf(stderr, "Screenshot failed: %s\n", shotPath.c_str());
        vkUnmapMemory(device_, shotMemory);
        vkDestroyBuffer(device_, shotBuffer, nullptr);
        vkFreeMemory(device_, shotMemory, nullptr);
    }

    VkPresentInfoKHR pi{};
    pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &renderFinished_[imageIndex];
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &imageIndex;
    double presentStart = profileTime();
    VkResult pres = vkQueuePresentKHR(queue_, &pi);
    if (params.timeFoliage)
        frameCpu = {(recordStart - waitStart) * 1000, (submitStart - recordStart) * 1000,
                    (submitted - submitStart) * 1000, (glfwGetTime() - presentStart) * 1000};
    if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR || resized_) recreateSwapchain();
    else if (pres != VK_SUCCESS) check(pres, "vkQueuePresentKHR");

    frame_ = (frame_ + 1) % FRAMES;
    ++frameCounter_;
}

void Renderer::shutdown() {
    if (!device_) return;
    vkDeviceWaitIdle(device_);
    if(ImGui::GetCurrentContext()){
        ImGui_ImplVulkan_Shutdown();ImGui_ImplGlfw_Shutdown();ImGui::DestroyContext();
    }
    vkDestroyQueryPool(device_, foliageQueries_, nullptr);
    collectRetired(true);
    pendingResident_.clear();
    for (int i = 0; i < FRAMES; ++i) {
        if (clumpMapped_[i]) vkUnmapMemory(device_, clumpMemory_[i]);
        vkDestroyBuffer(device_, clumpBuffers_[i], nullptr);
        vkFreeMemory(device_, clumpMemory_[i], nullptr);
        vkDestroySemaphore(device_, imageAvailable_[i], nullptr);
        vkDestroyFence(device_, inFlight_[i], nullptr);
        vkDestroyBuffer(device_, lineBuffers_[i], nullptr);
        vkFreeMemory(device_, lineMemory_[i], nullptr);
    }
    vkDestroyPipeline(device_, terrainPipeline_, nullptr);
    vkDestroyPipeline(device_, clumpPipeline_, nullptr);
    vkDestroyPipeline(device_,forestSolid_,nullptr);
    vkDestroyPipeline(device_,forestCards_,nullptr);
    vkDestroyPipeline(device_,forestWire_,nullptr);
    vkDestroyPipeline(device_, cutoutPipeline_, nullptr);
    if (wireframePipeline_) vkDestroyPipeline(device_, wireframePipeline_, nullptr);
    vkDestroyPipeline(device_, linePipeline_, nullptr);
    vkDestroyPipelineLayout(device_, terrainLayout_, nullptr);
    vkDestroyPipelineLayout(device_, lineLayout_, nullptr);
    vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
    vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
    vkDestroySampler(device_, sampler_, nullptr);
    vkDestroyImageView(device_, texView_, nullptr);
    vkDestroyImage(device_, texImage_, nullptr);
    vkFreeMemory(device_, texMemory_, nullptr);
    vkDestroySampler(device_, spriteSampler_, nullptr);
    vkDestroyImageView(device_, spriteView_, nullptr);
    vkDestroyImage(device_, spriteImage_, nullptr);
    vkFreeMemory(device_, spriteMemory_, nullptr);
    vkDestroySampler(device_, materialSampler_, nullptr);
    vkDestroyImageView(device_, materialView_, nullptr);
    vkDestroyImage(device_, materialImage_, nullptr);
    vkFreeMemory(device_, materialMemory_, nullptr);
    vkDestroyImageView(device_, treeView_, nullptr);
    vkDestroyImage(device_, treeImage_, nullptr);
    vkFreeMemory(device_, treeMemory_, nullptr);
    destroySwapchain();
    vkDestroyRenderPass(device_, renderPass_, nullptr);
    vkDestroyCommandPool(device_, commandPool_, nullptr);
    vkDestroyDevice(device_, nullptr);
    if (debugMessenger_) {
        auto destroy = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT");
        if (destroy) destroy(instance_, debugMessenger_, nullptr);
    }
    vkDestroySurfaceKHR(instance_, surface_, nullptr);
    vkDestroyInstance(instance_, nullptr);
    device_ = VK_NULL_HANDLE;
}
