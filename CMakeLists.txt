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
foreach(shader terrain.vert terrain.frag line.vert line.frag)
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

# ---- Main Executable ---------------------------------------------------------
add_executable(MineCraftSDF
    src/main.cpp
    src/world.cpp
    src/terrain_mesh.cpp
    src/sdf_world.cpp
    src/sdf_editor.cpp
    src/sdf_scenes.cpp
    src/renderer.cpp
    src/sprites.cpp
)
set_target_properties(MineCraftSDF PROPERTIES OUTPUT_NAME minecraft_sdf)
add_dependencies(MineCraftSDF shaders)
target_include_directories(MineCraftSDF PRIVATE "${SHADER_OUT_DIR}" third_party src)
target_compile_definitions(MineCraftSDF PRIVATE ASSET_DIR="${CMAKE_SOURCE_DIR}/assets" _CRT_SECURE_NO_WARNINGS NOMINMAX)
target_link_libraries(MineCraftSDF PRIVATE sdf_engine sdf_ui Vulkan::Vulkan glfw)

if(MSVC)
    target_compile_options(MineCraftSDF PRIVATE /W3 /MP)
    set_property(DIRECTORY PROPERTY VS_STARTUP_PROJECT MineCraftSDF)
endif()

# ---- Automated Unit & GPU Integration Tests ----------------------------------
if(BUILD_TESTING)
    add_executable(SDFTests
        tests/sdf_tests.cpp
        src/world.cpp
        src/terrain_mesh.cpp
        src/sdf_world.cpp
        src/sdf_editor.cpp
        src/sdf_scenes.cpp
    )
    target_include_directories(SDFTests PRIVATE src)
    target_compile_definitions(SDFTests PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
    target_link_libraries(SDFTests PRIVATE sdf_engine)
    if(MSVC)
        target_compile_options(SDFTests PRIVATE /W3 /MP)
    endif()
    add_test(NAME SDFWorldAndGPU COMMAND SDFTests)
endif()
