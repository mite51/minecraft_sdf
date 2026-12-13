#version 450

layout(push_constant) uniform Push {
    mat4 viewProj;
    vec4 chunkOffset; // xyz = origin, w = quarter turns about the root cell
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
#ifdef FOREST_INSTANCE
layout(location = 5) in vec4 placement;
#endif

void main() {
    vBlend = inBlend;
    vec3 pos = inPos;
    vec3 normal = inNormal.xyz;
#ifdef FOREST_INSTANCE
    vec4 transform = placement;
#else
    vec4 transform = pc.chunkOffset;
#endif
    if (transform.w != 0.0) {
        // Same handedness and block-centre pivot as the occupancy transform.
        vec2 p = pos.xz - vec2(0.5);
        if (transform.w == 1.0) {
            pos.xz = vec2(-p.y, p.x);
            normal.xz = vec2(-normal.z, normal.x);
        } else if (transform.w == 2.0) {
            pos.xz = -p;
            normal.xz = -normal.xz;
        } else {
            pos.xz = vec2(p.y, -p.x);
            normal.xz = vec2(normal.z, -normal.x);
        }
        pos.xz += vec2(0.5);
    }
    vec3 world = pos + transform.xyz;
    gl_Position = pc.viewProj * vec4(world, 1.0);
    vNormal = normal;
    vFeature = inNormal.w;
    vUV = inUV;
    vWorld = world;
    vLayers = inLayers;
}
