#version 450

layout(push_constant) uniform Push {
    mat4 mvp;
} pc;

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec4 inColor;
layout(location = 0) out vec4 vColor;

void main() {
    gl_Position = pc.mvp * vec4(inPos, 1.0);
    gl_Position.z=max(0.0,gl_Position.z-0.00001*gl_Position.w);
    vColor = inColor;
}
