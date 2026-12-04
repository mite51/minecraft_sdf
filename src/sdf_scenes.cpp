#include "sdf_scenes.h"
#include <cmath>

namespace {

struct SceneBuilder {
    SDFState& state;
    int nextId = 1;

    SDFPrimitive& add(PrimitiveType type, Vec3 pos, uint8_t mat,
                      OperationType op = SDF_UNION, float blend = 0.0f,
                      Finish fin = Finish::Bare) {
        SDFPrimitive p = makeDefaultSDF(type, pos, mat, op, blend, fin);
        p.id = nextId++;
        state.primitives.push_back(p);
        return state.primitives.back();
    }

    SDFPrimitive& box(Vec3 center, Vec3 halfExt, uint8_t mat,
                      OperationType op = SDF_UNION, float blend = 0.0f,
                      float rounding = 0.0f, Finish fin = Finish::Bare) {
        auto& p = add(rounding > 0.0f ? SDF_ROUNDED_BOX : SDF_BOX, center, mat, op, blend, fin);
        if (rounding > 0.0f) {
            p.params[0] = std::max(0.05f, halfExt.x - rounding);
            p.params[1] = std::max(0.05f, halfExt.y - rounding);
            p.params[2] = std::max(0.05f, halfExt.z - rounding);
            p.params[3] = rounding;
        } else {
            p.params[0] = halfExt.x;
            p.params[1] = halfExt.y;
            p.params[2] = halfExt.z;
        }
        computePrimitiveAABB(p);
        return p;
    }

    SDFPrimitive& cyl(Vec3 center, float halfH, float radius, uint8_t mat,
                      OperationType op = SDF_UNION, float blend = 0.0f,
                      float4 rot = quatIdentity(), Finish fin = Finish::Bare) {
        auto& p = add(SDF_CYLINDER, center, mat, op, blend, fin);
        p.params[0] = halfH;
        p.params[1] = radius;
        p.rotation = rot;
        computePrimitiveAABB(p);
        return p;
    }

    SDFPrimitive& sphere(Vec3 center, float r, uint8_t mat,
                         OperationType op = SDF_UNION, float blend = 0.0f,
                         Finish fin = Finish::Bare) {
        auto& p = add(SDF_SPHERE, center, mat, op, blend, fin);
        p.params[0] = r;
        computePrimitiveAABB(p);
        return p;
    }

    SDFPrimitive& torus(Vec3 center, float majorR, float minorR, uint8_t mat,
                        OperationType op = SDF_UNION, float blend = 0.0f,
                        float4 rot = quatIdentity(), Finish fin = Finish::Bare) {
        auto& p = add(SDF_TORUS, center, mat, op, blend, fin);
        p.params[0] = majorR;
        p.params[1] = minorR;
        p.rotation = rot;
        computePrimitiveAABB(p);
        return p;
    }

    SDFPrimitive& cone(Vec3 center, float height, float angleDeg, uint8_t mat,
                       OperationType op = SDF_UNION, float blend = 0.0f,
                       Finish fin = Finish::Bare) {
        auto& p = add(SDF_CONE, center, mat, op, blend, fin);
        p.params[0] = height;
        p.params[1] = angleDeg;
        computePrimitiveAABB(p);
        return p;
    }

    SDFPrimitive& hex(Vec3 center, float radius, float halfH, uint8_t mat,
                      OperationType op = SDF_UNION, float blend = 0.0f,
                      Finish fin = Finish::Bare) {
        auto& p = add(SDF_HEX_PRISM, center, mat, op, blend, fin);
        p.params[0] = radius;
        p.params[1] = halfH;
        computePrimitiveAABB(p);
        return p;
    }

    SDFPrimitive& ellipsoid(Vec3 center, Vec3 r, uint8_t mat,
                            OperationType op = SDF_UNION, float blend = 0.0f,
                            Finish fin = Finish::Bare) {
        auto& p = add(SDF_ELLIPSOID, center, mat, op, blend, fin);
        p.params[0] = r.x; p.params[1] = r.y; p.params[2] = r.z;
        computePrimitiveAABB(p);
        return p;
    }
};

constexpr float kPi = 3.14159265f;

void buildHillsideWorkshop(SceneBuilder& sb, float floorY) {
    // Center at (16, floorY, -300) straddling chunk boundary x=16 to showcase seamless cross-chunk SDF!
    const float cx = 16.0f;
    const float cz = -300.0f;
    float4 rotZ = quatFromAxisAngle(1, 0, 0, kPi * 0.5f); // cylinder axis along Z

    // 1. Smoothly carve a courtyard & hillside dugout right into the natural terrain (Option B!)
    sb.box({cx, floorY + 2.4f, cz + 1.5f}, {4.6f, 2.5f, 4.4f}, STONE, SDF_SUBTRACT_BLEND, 0.75f);

    // 2. Curved barrel-vault timber roof (built BEFORE brick walls so trimming its lower half never cuts walls!)
    sb.cyl({cx, floorY + 3.55f, cz - 0.5f}, 3.20f, 3.55f, PLANKS, SDF_UNION, 0.0f, rotZ, Finish::Moss);
    // Trim lower half of roof cylinder cleanly at eave height -> pure upper half-cylinder barrel vault!
    sb.box({cx, floorY + 1.55f, cz - 0.5f}, {4.2f, 2.00f, 3.60f}, PLANKS, SDF_SUBTRACT);
    // Hollow underside of barrel vault into a clean arched timber ceiling
    sb.cyl({cx, floorY + 3.55f, cz - 0.5f}, 3.35f, 2.85f, PLANKS, SDF_SUBTRACT, 0.0f, rotZ);

    // 3. Smooth-blended stone terrace floor merging into the hillside (top flush at floorY + 0.25)
    sb.box({cx, floorY - 0.30f, cz + 0.8f}, {4.6f, 0.55f, 4.8f}, ASHLAR, SDF_UNION_BLEND, 0.35f, 0.12f);

    // 4. Cut-stone semicircular doorway arch molding + vertical jamb pillars (built & trimmed BEFORE brick walls
    //    so trimming the lower half of the torus never scratches the walls or terrace, and thick enough >= 0.48 blk
    //    to resolve cleanly at default 0.35 coarse voxel size!)
    sb.torus({cx - 1.1f, floorY + 2.15f, cz + 2.18f}, 0.90f, 0.26f, ASHLAR, SDF_UNION, 0.0f, rotZ);
    sb.box({cx - 1.1f, floorY + 1.25f, cz + 2.18f}, {1.35f, 0.90f, 0.45f}, ASHLAR, SDF_SUBTRACT);
    sb.box({cx - 2.00f, floorY + 1.20f, cz + 2.18f}, {0.24f, 0.95f, 0.26f}, ASHLAR, SDF_UNION, 0.0f, 0.04f);
    sb.box({cx - 0.20f, floorY + 1.20f, cz + 2.18f}, {0.24f, 0.95f, 0.26f}, ASHLAR, SDF_UNION, 0.0f, 0.04f);

    // 5. Main rounded-brick workshop walls tucking cleanly up to the barrel-vault eaves
    sb.box({cx, floorY + 1.95f, cz - 0.5f}, {3.15f, 1.80f, 2.60f}, BRICK, SDF_UNION, 0.0f, 0.12f);

    // 6. Hollow out the workshop interior (rectangular lower room + vaulted ceiling interior)
    sb.box({cx, floorY + 1.95f, cz - 0.5f}, {2.50f, 1.70f, 2.00f}, BRICK, SDF_SUBTRACT);
    sb.cyl({cx, floorY + 3.55f, cz - 0.5f}, 2.05f, 2.50f, BRICK, SDF_SUBTRACT, 0.0f, rotZ);

    // 7. Arched front doorway cut (bottom flush at floorY + 0.25 so no sub-voxel trench scratches the terrace!)
    sb.box({cx - 1.1f, floorY + 1.20f, cz + 2.1f}, {0.72f, 0.95f, 0.95f}, BRICK, SDF_SUBTRACT);
    sb.cyl({cx - 1.1f, floorY + 2.15f, cz + 2.1f}, 0.95f, 0.72f, BRICK, SDF_SUBTRACT, 0.0f, rotZ);

    // 8. Editable front arched window cutter (straddling x=16 — aim through it & Alt-drag!)
    sb.cyl({cx + 1.25f, floorY + 2.15f, cz + 2.1f}, 0.95f, 0.78f, BRICK, SDF_SUBTRACT, 0.0f, rotZ);
    sb.box({cx + 1.25f, floorY + 1.65f, cz + 2.1f}, {0.78f, 0.50f, 0.95f}, BRICK, SDF_SUBTRACT);

    // 9. Twisted ashlar column beside the porch (showcasing analytical SDF displacement!)
    auto& col = sb.hex({cx + 3.85f, floorY + 1.75f, cz + 2.4f}, 0.55f, 1.85f, ASHLAR, SDF_UNION);
    col.displacement = DISP_TWIST;
    col.dispParams[0] = 0.65f;
    computePrimitiveAABB(col);
    sb.sphere({cx + 3.85f, floorY + 3.80f, cz + 2.4f}, 0.44f, GILT, SDF_UNION_BLEND, 0.15f);

    // 10. Warm glowing amber lantern tucked beside the arched doorway (sized >= 0.36 blk so coarse grid resolves cleanly)
    sb.sphere({cx - 2.70f, floorY + 2.42f, cz + 2.38f}, 0.38f, AMBER_GLASS, SDF_UNION);
    sb.box({cx - 2.70f, floorY + 2.90f, cz + 2.38f}, {0.42f, 0.18f, 0.42f}, LOG, SDF_UNION, 0.0f, 0.04f);

    // 11. Organic smooth-blended mossy boulders melting into the grass hillside
    sb.ellipsoid({cx - 5.2f, floorY + 0.55f, cz + 3.4f}, {1.8f, 1.05f, 1.35f}, STONE, SDF_UNION_BLEND, 0.65f, Finish::Moss);
    sb.sphere({cx - 3.6f, floorY + 0.25f, cz + 4.3f}, 1.05f, STONE, SDF_UNION_BLEND, 0.55f, Finish::Grass);
    sb.ellipsoid({cx + 5.6f, floorY + 0.35f, cz + 1.2f}, {1.6f, 0.95f, 1.5f}, STONE, SDF_UNION_BLEND, 0.60f, Finish::Grass);

    // 12. Carved smooth cave tunnel heading into the hillside behind the workshop!
    sb.cyl({cx - 5.0f, floorY + 1.35f, cz - 2.2f}, 3.6f, 1.55f, STONE, SDF_SUBTRACT_BLEND, 0.55f, rotZ);
}

void buildWatchtowerAndBridge(SceneBuilder& sb) {
    // Perched northwest of the shed, overlooking the alpine mountain range
    const float tx = -12.0f;
    const float tz = -331.0f;
    const float baseY = std::floor(terrainHeight(tx, tz));

    // 1. Hexagonal stone plinth smoothly blended into the rocky hillside
    sb.hex({tx, baseY + 0.5f, tz}, 4.6f, 2.0f, ASHLAR, SDF_UNION_BLEND, 0.65f, Finish::Moss);

    // 2. Tall round cylindrical watchtower body + hollow interior
    sb.cyl({tx, baseY + 6.5f, tz}, 5.5f, 3.25f, ASHLAR, SDF_UNION_BLEND, 0.25f);
    sb.cyl({tx, baseY + 6.5f, tz}, 5.8f, 2.35f, ASHLAR, SDF_SUBTRACT);

    // 3. Projecting torus stone cornice ring near the top
    sb.torus({tx, baseY + 11.4f, tz}, 3.35f, 0.42f, ASHLAR, SDF_UNION_BLEND, 0.15f);

    // 4. Conical snowy spire roof + gilded finial
    sb.cone({tx, baseY + 14.3f, tz}, 5.2f, 36.0f, CRIMSON_CLOTH, SDF_UNION, 0.0f, Finish::Snow);
    sb.sphere({tx, baseY + 17.0f, tz}, 0.45f, GILT, SDF_UNION);

    // 5. Arched tower entrance & arrow slits (rotated cylinders)
    float4 rotZ = quatFromAxisAngle(1, 0, 0, kPi * 0.5f);
    float4 rotX = quatFromAxisAngle(0, 0, 1, kPi * 0.5f);
    sb.box({tx, baseY + 2.8f, tz + 3.0f}, {0.9f, 1.3f, 1.2f}, ASHLAR, SDF_SUBTRACT);
    sb.cyl({tx, baseY + 4.0f, tz + 3.0f}, 1.2f, 0.9f, ASHLAR, SDF_SUBTRACT, 0.0f, rotZ);
    // Upper lookout arches on all 4 cardinal sides
    sb.cyl({tx, baseY + 8.8f, tz}, 4.0f, 0.72f, ASHLAR, SDF_SUBTRACT, 0.0f, rotZ);
    sb.cyl({tx, baseY + 8.8f, tz}, 4.0f, 0.72f, ASHLAR, SDF_SUBTRACT, 0.0f, rotX);

    // 6. Glowing amber beacon lantern suspended in the lookout arch
    sb.sphere({tx, baseY + 9.2f, tz}, 0.55f, AMBER_GLASS, SDF_UNION);

    // 7. Curved Stone Arch Bridge leading southeast from the watchtower!
    const float bx = tx + 6.5f;
    const float bz = tz + 6.2f;
    const float groundUnderBridge = terrainHeight(bx, bz);
    const float bridgeY = std::max(baseY + 1.6f, groundUnderBridge + 2.35f);
    // Solid arch mass + deck smoothly blended into hillside abutments
    sb.box({bx, bridgeY - 0.65f, bz}, {5.4f, 2.25f, 1.75f}, ASHLAR, SDF_UNION_BLEND, 0.45f);
    // Carve graceful semicircular arch opening underneath (centered right at ground level, then restore cobbled floor so no crater!)
    sb.cyl({bx, groundUnderBridge + 0.05f, bz}, 2.4f, 2.25f, ASHLAR, SDF_SUBTRACT_BLEND, 0.16f, rotZ);
    // Smooth grassy/stone ground pass-through floor beneath the arch (prevents any circular crater below the arch!)
    sb.box({bx, groundUnderBridge - 1.25f, bz}, {3.2f, 1.30f, 2.6f}, DIRT, SDF_UNION_BLEND, 0.35f, 0.0f, Finish::Grass);
    // Sturdy, flush-edged stone parapets (>= 0.64 blk thick so coarse grid resolves cleanly with crisp flat walls)
    sb.box({bx, bridgeY + 1.95f, bz - 1.43f}, {5.4f, 0.52f, 0.32f}, ASHLAR, SDF_UNION, 0.0f, 0.04f);
    sb.box({bx, bridgeY + 1.95f, bz + 1.43f}, {5.4f, 0.52f, 0.32f}, ASHLAR, SDF_UNION, 0.0f, 0.04f);
    // Mossy stone deck walkway nestled cleanly between the parapets
    sb.box({bx, bridgeY + 1.45f, bz}, {5.35f, 0.22f, 1.12f}, ASHLAR, SDF_UNION, 0.0f, 0.0f, Finish::Moss);
}

} // namespace

SDFState createShowcaseScene(float floorHeight) {
    SDFState state;
    SceneBuilder sb{state};
    buildHillsideWorkshop(sb, floorHeight);
    buildWatchtowerAndBridge(sb);
    return state;
}

CameraView watchtowerView() {
    float baseY = std::floor(terrainHeight(-12.0f, -331.0f));
    return {{4.5f, baseY + 10.5f, -311.5f}, {-10.0f, baseY + 6.5f, -331.0f}};
}
