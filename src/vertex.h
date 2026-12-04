#pragma once
#include <cstdint>

// Chunk-local geometry and physical coordinates for surface finishes.
struct Vertex {
    float pos[3];
    int8_t normal[4];
    float uv[2];       // distance below rim (-1 for cap), available exposed drop
    uint8_t blend[4];  // grass/snow proximity, grass/snow clearance at exposed rims
    uint8_t layers[4]; // base texture, finish ID, fringe depth, finish texture
};

struct LineVertex {
    float pos[3];
    float color[4];
};
