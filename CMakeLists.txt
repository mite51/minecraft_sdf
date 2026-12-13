cmake_minimum_required(VERSION 3.20)
project(MineCraftSDF LANGUAGES C CXX CUDA)
include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---- Vulkan & CUDA Toolkits --------------------------------------------------
find_package(Vulkan REQUIRED)
find_package(CUDAToolkit REQUIRED)

find_program(GLSLC_EXECUTABLE NAMES glslc
    HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin" "${Vulkan_INCLUDE_DIR}/../Bin" "${Vulkan_INCLUDE_DIR}/../bin")
if(NOT GLSLC_EXECUTABLE)
    message(FATAL_ERROR "glslc not found. Install the Vulkan SDK and ensure VULKAN_SDK is set.")
endif()

# Bundled GLFW (offline build)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/glfw)

# ---- Shaders: GLSL -> SPIR-V embedded headers --------------------------------
set(SHADER_OUT_DIR "${CMAKE_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${SHADER_OUT_DIR}")
set(SHADER_OUTPUTS)
foreach(shader clump.vert terrain.vert terrain.frag line.vert line.frag)
    set(src "${CMAKE_SOURCE_DIR}/shaders/${shader}")
    set(out "${SHADER_OUT_DIR}/${shader}.inc")
    add_custom_command(
        OUTPUT "${out}"
        COMMAND "${GLSLC_EXECUTABLE}" -O -mfmt=num "${src}" -o "${out}"
        DEPENDS "${src}"
        COMMENT "Compiling shader ${shader}"
        VERBATIM)
    list(APPEND SHADER_OUTPUTS "${out}")
endforeach()
# Leaf cards: the terrain fragment shader with the alpha test compiled in.
set(cutout_out "${SHADER_OUT_DIR}/terrain_cutout.frag.inc")
add_custom_command(
    OUTPUT "${cutout_out}"
    COMMAND "${GLSLC_EXECUTABLE}" -O -mfmt=num -DCUTOUT "${CMAKE_SOURCE_DIR}/shaders/terrain.frag" -o "${cutout_out}"
    DEPENDS "${CMAKE_SOURCE_DIR}/shaders/terrain.frag"
    COMMENT "Compiling shader terrain.frag (CUTOUT)"
    VERBATIM)
list(APPEND SHADER_OUTPUTS "${cutout_out}")
set(forest_vert "${SHADER_OUT_DIR}/forest.vert.inc")
add_custom_command(OUTPUT "${forest_vert}"
    COMMAND "${GLSLC_EXECUTABLE}" -O -mfmt=num -DFOREST_INSTANCE "${CMAKE_SOURCE_DIR}/shaders/terrain.vert" -o "${forest_vert}"
    DEPENDS "${CMAKE_SOURCE_DIR}/shaders/terrain.vert" VERBATIM)
list(APPEND SHADER_OUTPUTS "${forest_vert}")
add_custom_target(shaders DEPENDS ${SHADER_OUTPUTS})

# ---- CUDA Adaptive SDF Engine Static Library ---------------------------------
add_library(sdf_engine STATIC
    src/mesh/ChunkSDFEngine.cpp
    src/mesh/CoarseDualMesh.cu
    src/mesh/AdaptiveRefine.cu
    src/mesh/FlexiPolish.cu
    src/mesh/VulkanExport.cu
)
target_include_directories(sdf_engine PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(sdf_engine PUBLIC CUDA::cudart)
set_target_properties(sdf_engine PROPERTIES
    CUDA_ARCHITECTURES "89"
    CUDA_SEPARABLE_COMPILATION OFF
)
if(MSVC)
    target_compile_options(sdf_engine PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/W3 /MP>
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --extended-lambda -lineinfo>
    )
    target_compile_definitions(sdf_engine PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
    target_compile_options(sdf_engine PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --extended-lambda -lineinfo>
    )
endif()

# ---- Dear ImGui Vulkan Static Library ----------------------------------------
set(IMGUI_DIR third_party/imgui)
add_library(sdf_ui STATIC
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_DIR}/backends/imgui_impl_vulkan.cpp
)
target_include_directories(sdf_ui PUBLIC ${IMGUI_DIR} ${IMGUI_DIR}/backends)
target_link_libraries(sdf_ui PUBLIC Vulkan::Vulkan glfw)

set(TREE_SOURCES
    src/trees/tree_species.cpp
    src/trees/tree_skeleton.cpp
    src/trees/tree_cache.cpp
    src/trees/tree_placement.cpp
    src/trees/tree_voxelize.cpp
    src/trees/tree_mesher.cpp
    src/trees/oak_wood.cpp
    src/trees/tree_canopy.cpp
)

# Local prefab bakes are generated beside the build, independently of world streaming.
add_library(tree_prefab STATIC src/trees/tree_prefab.cpp src/trees/tree_prefab_io.cpp src/world.cpp ${TREE_SOURCES})
target_include_directories(tree_prefab PUBLIC src)
target_compile_definitions(tree_prefab PRIVATE NOMINMAX)
add_executable(TreePrefabBake tools/tree_prefab_bake.cpp)
target_link_libraries(TreePrefabBake PRIVATE tree_prefab)
target_compile_definitions(TreePrefabBake PRIVATE NOMINMAX)
set(TREE_PREFAB_DIR "${CMAKE_CURRENT_BINARY_DIR}/tree-prefabs/$<CONFIG>")
add_custom_command(OUTPUT "${TREE_PREFAB_DIR}/library.stamp"
    COMMAND TreePrefabBake --library "${TREE_PREFAB_DIR}"
    COMMAND ${CMAKE_COMMAND} -E touch "${TREE_PREFAB_DIR}/library.stamp"
    DEPENDS TreePrefabBake VERBATIM)
add_custom_target(tree_prefab_library DEPENDS "${TREE_PREFAB_DIR}/library.stamp")
if(BUILD_TESTING)
    add_executable(TreePrefabGpuCheck tests/tree_prefab_gpu.cu)
    target_link_libraries(TreePrefabGpuCheck PRIVATE tree_prefab CUDA::cudart_static)
    target_compile_definitions(TreePrefabGpuCheck PRIVATE NOMINMAX)
    target_compile_options(TreePrefabGpuCheck PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --extended-lambda --fmad=false>)
    set_target_properties(TreePrefabGpuCheck PROPERTIES CUDA_ARCHITECTURES "89" CUDA_RUNTIME_LIBRARY Static)
    add_dependencies(TreePrefabGpuCheck tree_prefab_library)
    add_test(NAME TreePrefabCudaParity COMMAND TreePrefabGpuCheck "${TREE_PREFAB_DIR}")
    add_test(NAME TreePrefabLibrary COMMAND TreePrefabBake --verify "${TREE_PREFAB_DIR}")
    add_test(NAME TreePrefabRecipe COMMAND ${CMAKE_COMMAND}
        "-DTOOL=$<TARGET_FILE:TreePrefabBake>"
        "-DRECIPE=${CMAKE_SOURCE_DIR}/assets/prefabs/adult-oak.tree"
        "-DCATALOG=${TREE_PREFAB_DIR}"
        "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/recipe-test/$<CONFIG>"
        -P "${CMAKE_SOURCE_DIR}/tests/tree_prefab_recipe.cmake")
endif()

# ---- Main Executable ---------------------------------------------------------
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(BENCH_CORE "${CMAKE_BINARY_DIR}/generated/terrain_bench_core.inl")
add_custom_command(OUTPUT "${BENCH_CORE}"
    COMMAND Python3::Interpreter "${CMAKE_SOURCE_DIR}/tools/generate_terrain_core.py" "${BENCH_CORE}"
    DEPENDS tools/generate_terrain_core.py src/terrain_gpu_snapshot.inl src/terrain_mesh.cpp src/world.cpp src/world.h src/vecmath.h src/blocks.h
    VERBATIM)
add_custom_target(terrain_mesher_core DEPENDS "${BENCH_CORE}")
add_library(terrain_gpu STATIC src/terrain_gpu.cu src/source_jobs.cu)
add_dependencies(terrain_gpu terrain_mesher_core)
target_include_directories(terrain_gpu PRIVATE src "${CMAKE_BINARY_DIR}/generated")
target_link_libraries(terrain_gpu PUBLIC CUDA::cudart Vulkan::Vulkan)
target_compile_definitions(terrain_gpu PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
target_compile_options(terrain_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --extended-lambda --fmad=false>)
set_target_properties(terrain_gpu PROPERTIES CUDA_ARCHITECTURES "89" CUDA_RUNTIME_LIBRARY Shared)

add_executable(MineCraftSDF
    src/trees/forest_renderer.cpp
    src/trees/tree_prefab_preview.cpp
    src/main.cpp
    src/terrain_mesh.cpp
    src/sdf_world.cpp
    src/sdf_editor.cpp
    src/sdf_scenes.cpp
    src/renderer.cpp
    src/sprites.cpp
)
set_target_properties(MineCraftSDF PROPERTIES OUTPUT_NAME minecraft_sdf)
add_dependencies(MineCraftSDF shaders tree_prefab_library)
target_compile_definitions(MineCraftSDF PRIVATE TREE_PREFAB_DIR="${TREE_PREFAB_DIR}")
target_include_directories(MineCraftSDF PRIVATE "${SHADER_OUT_DIR}" third_party src)
target_compile_definitions(MineCraftSDF PRIVATE ASSET_DIR="${CMAKE_SOURCE_DIR}/assets" _CRT_SECURE_NO_WARNINGS NOMINMAX)
target_link_libraries(MineCraftSDF PRIVATE tree_prefab terrain_gpu sdf_engine sdf_ui Vulkan::Vulkan glfw)
if(WIN32)
    target_compile_definitions(MineCraftSDF PRIVATE VK_USE_PLATFORM_WIN32_KHR)
endif()

if(MSVC)
    target_compile_options(MineCraftSDF PRIVATE /W3 /MP)
    set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT MineCraftSDF)
endif()

# ---- Automated Unit & GPU Integration Tests ----------------------------------
option(BUILD_TERRAIN_BENCHMARKS "Build production-derived CPU/CUDA terrain benchmarks" OFF)
if(BUILD_TERRAIN_BENCHMARKS)
    add_executable(RuntimeTerrainBench benchmarks/runtime_terrain_bench.cpp src/terrain_mesh.cpp src/sdf_world.cpp src/sdf_scenes.cpp src/renderer.cpp src/sprites.cpp)
    add_dependencies(RuntimeTerrainBench shaders tree_prefab_library)
    target_include_directories(RuntimeTerrainBench PRIVATE "${SHADER_OUT_DIR}" third_party src)
    target_compile_definitions(RuntimeTerrainBench PRIVATE ASSET_DIR="${CMAKE_SOURCE_DIR}/assets" NOMINMAX _CRT_SECURE_NO_WARNINGS)
    if(WIN32)
        target_compile_definitions(RuntimeTerrainBench PRIVATE VK_USE_PLATFORM_WIN32_KHR)
    endif()
    target_link_libraries(RuntimeTerrainBench PRIVATE terrain_gpu tree_prefab sdf_engine sdf_ui Vulkan::Vulkan glfw)
    if(BUILD_TESTING)
        add_test(NAME SourceGenerationParity COMMAND RuntimeTerrainBench --check-source-jobs)
        add_test(NAME PrefabForestPlacementAndEdits COMMAND RuntimeTerrainBench --check-prefab-forest "${TREE_PREFAB_DIR}")
        set_tests_properties(PrefabForestPlacementAndEdits PROPERTIES PASS_REGULAR_EXPRESSION "PASS cross-chunk prefab mining")
        add_test(NAME ResidentTerrainParity COMMAND RuntimeTerrainBench gpu64 showcase 2 --validate)
        add_test(NAME ResidentTerrainNegativeCoordinates COMMAND RuntimeTerrainBench gpu64 mountain 2 --validate)
        add_test(NAME ResidentTerrainMountainMining COMMAND RuntimeTerrainBench gpu64 mining 2 --validate)
        add_test(NAME ResidentTerrainCacheGrowth COMMAND RuntimeTerrainBench gpu64 cache 2 --validate)
        add_test(NAME ResidentTerrainStreamingSmoke COMMAND MineCraftSDF --stream-smoke 36 --radius 5 --baseline)
    endif()
    foreach(size 16 32 64)
        add_executable(TerrainBench${size} benchmarks/terrain_bench.cu src/world.cpp src/terrain_mesh.cpp ${TREE_SOURCES})
        add_dependencies(TerrainBench${size} terrain_mesher_core)
        target_include_directories(TerrainBench${size} PRIVATE src "${CMAKE_BINARY_DIR}/generated")
        target_compile_definitions(TerrainBench${size} PRIVATE BENCH_CHUNK_SIZE=${size} NOMINMAX _CRT_SECURE_NO_WARNINGS)
        target_compile_options(TerrainBench${size} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr --extended-lambda --fmad=false>)
        target_link_libraries(TerrainBench${size} PRIVATE CUDA::cudart_static)
        set_target_properties(TerrainBench${size} PROPERTIES CUDA_ARCHITECTURES "89" CUDA_RUNTIME_LIBRARY Static)
    endforeach()
    if(BUILD_TESTING)
        add_test(NAME TerrainMesherProductionOracle COMMAND TerrainBench16 5)
    endif()
endif()

if(BUILD_TESTING)
    add_executable(SDFTests
        tests/sdf_tests.cpp
        src/world.cpp
        src/terrain_mesh.cpp
        src/sdf_world.cpp
        src/sdf_editor.cpp
        src/sdf_scenes.cpp
        ${TREE_SOURCES}
    )
    target_include_directories(SDFTests PRIVATE src ${Vulkan_INCLUDE_DIRS})
    target_compile_definitions(SDFTests PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
    target_link_libraries(SDFTests PRIVATE sdf_engine)
    if(MSVC)
        target_compile_options(SDFTests PRIVATE /W3 /MP)
    endif()
    add_test(NAME SDFWorldAndGPU COMMAND SDFTests)
endif()

# The executable's directory must contain the shared CUDA runtime even when
# launched from Explorer or a process whose DLL search path omits the toolkit.
if(WIN32)
    find_file(CUDA_RUNTIME_DLL NAMES "cudart64_${CUDAToolkit_VERSION_MAJOR}.dll"
        PATHS "${CUDAToolkit_BIN_DIR}" NO_DEFAULT_PATH REQUIRED)
    foreach(app_target MineCraftSDF SDFTests RuntimeTerrainBench)
        if(TARGET ${app_target})
            add_custom_command(TARGET ${app_target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${CUDA_RUNTIME_DLL}" "$<TARGET_FILE_DIR:${app_target}>"
                VERBATIM)
        endif()
    endforeach()
endif()
