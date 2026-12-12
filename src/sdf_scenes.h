#pragma once

#include "sdf_world.h"

// Starter showcase scenes built with unified Terrain + SDF CSG:
//   1. Hillside Arched Stone Grotto & Workshop at (16, floorHeight, -300)
//   2. Round Watchtower & Smooth Stone Arch Bridge at the watchtower overlook toward the snow peaks
SDFState createShowcaseScene(float floorHeight);
CameraView watchtowerView();
