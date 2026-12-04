#version 450

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 chunkOffset; // xyz = world position of the chunk origin
    vec4 camPos;      // xyz = camera, w = fog start
    vec4 sunDir;      // xyz = direction to the sun, w = fog end
    vec4 fogColor;
} pc;

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec4 inNormal;
layout(location = 2) in vec2 inUV;
layout(location = 3) in uvec4 inLayers;

layout(location = 0) out vec3 vNormal;
layout(location = 1) out vec2 vUV;
layout(location = 2) out vec3 vWorld;
layout(location = 3) flat out uvec4 vLayers;

layout(location = 4) in vec4 inBlend;
layout(location = 4) out vec4 vBlend;
layout(location = 5) out float vFeature;

void main() {
    vBlend = inBlend;
    vec3 world = inPos + pc.chunkOffset.xyz;
    gl_Position = pc.viewProj * vec4(world, 1.0);
    vNormal = inNormal.xyz;
    vFeature = inNormal.w;
    vUV = inUV;
    vWorld = world;
    vLayers = inLayers;
}
