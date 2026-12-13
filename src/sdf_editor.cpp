#include "sdf_editor.h"

#include <algorithm>
#include <cmath>

namespace {

inline float snapVal(float v, float grid) {
    return (grid > 1e-4f) ? std::round(v / grid) * grid : v;
}

inline Vec3 toV3(float3 v) { return {v.x, v.y, v.z}; }
inline float3 toF3(Vec3 v) { return make_float3(v.x, v.y, v.z); }

inline void pushLine(std::vector<LineVertex>& out, Vec3 a, Vec3 b, float r, float g, float bl, float al = 1.0f) {
    out.push_back({{a.x, a.y, a.z}, {r, g, bl, al}});
    out.push_back({{b.x, b.y, b.z}, {r, g, bl, al}});
}

void drawOrientedBox(std::vector<LineVertex>& out, const SDFPrimitive& p,
                     float r, float g, float b, float inflate = 0.02f) {
    Vec3 he = primitiveHalfExtents(p);
    he.x += inflate; he.y += inflate; he.z += inflate;

    Vec3 corners[8];
    for (int i = 0; i < 8; ++i) {
        float3 local = make_float3((i & 1) ? he.x : -he.x,
                                   (i & 2) ? he.y : -he.y,
                                   (i & 4) ? he.z : -he.z);
        float3 w = rotateVector(local, p.rotation) + p.position;
        corners[i] = toV3(w);
    }
    static constexpr int edges[12][2] = {
        {0,1},{1,3},{3,2},{2,0},
        {4,5},{5,7},{7,6},{6,4},
        {0,4},{1,5},{2,6},{3,7}
    };
    for (auto& e : edges) {
        pushLine(out, corners[e[0]], corners[e[1]], r, g, b);
    }
}

void drawHandleMarker(std::vector<LineVertex>& out, Vec3 c, float s, float r, float g, float b) {
    pushLine(out, {c.x - s, c.y, c.z}, {c.x + s, c.y, c.z}, r, g, b);
    pushLine(out, {c.x, c.y - s, c.z}, {c.x, c.y + s, c.z}, r, g, b);
    pushLine(out, {c.x, c.y, c.z - s}, {c.x, c.y, c.z + s}, r, g, b);
    // Diamond outline
    pushLine(out, {c.x + s, c.y, c.z}, {c.x, c.y + s, c.z}, r, g, b);
    pushLine(out, {c.x, c.y + s, c.z}, {c.x - s, c.y, c.z}, r, g, b);
    pushLine(out, {c.x - s, c.y, c.z}, {c.x, c.y - s, c.z}, r, g, b);
    pushLine(out, {c.x, c.y - s, c.z}, {c.x + s, c.y, c.z}, r, g, b);
}

void drawVoxelBox(std::vector<LineVertex>& out, int bx, int by, int bz, float r, float g, float b) {
    float x0 = bx - 0.01f, y0 = by - 0.01f, z0 = bz - 0.01f;
    float x1 = bx + 1.01f, y1 = by + 1.01f, z1 = bz + 1.01f;
    Vec3 c[8] = {{x0,y0,z0},{x1,y0,z0},{x0,y1,z0},{x1,y1,z0},{x0,y0,z1},{x1,y0,z1},{x0,y1,z1},{x1,y1,z1}};
    static constexpr int edges[12][2] = {
        {0,1},{1,3},{3,2},{2,0},{4,5},{5,7},{7,6},{6,4},{0,4},{1,5},{2,6},{3,7}
    };
    for (auto& e : edges) pushLine(out, c[e[0]], c[e[1]], r, g, b);
}

} // namespace

const SDFPrimitive* SDFEditor::selectedPrim() const {
    return selected > 0 ? land.findPrimitive(selected) : nullptr;
}

SDFPrimitive* SDFEditor::selectedPrimMutable() {
    return selected > 0 ? land.findPrimitive(selected) : nullptr;
}

int SDFEditor::nextId() const {
    int hi = 0;
    for (const auto& p : land.state.primitives) hi = std::max(hi, p.id);
    return hi + 1;
}

void SDFEditor::pushUndoSnapshot() {
    m_past.push_back(land.state);
    if (m_past.size() > 64) m_past.erase(m_past.begin());
    m_future.clear();
}

SDFPrimitive SDFEditor::previewPlacement(const SDFPick& hit) const {
    SDFPrimitive p = makeDefaultSDF(shape, hit.position, material, op, blendFactor, Finish::Bare);
    p.rounding = rounding;
    float4 qy = quatFromAxisAngle(0, 1, 0, yawQuarter * 1.5707963f);
    float4 qp = quatFromAxisAngle(1, 0, 0, pitchQuarter * 1.5707963f);
    p.rotation = quatNormalize(quatMul(qy, qp));

    Vec3 he = primitiveHalfExtents(p);
    // Offset slightly along hit normal (outward for union, slightly inward for cutter!)
    float push = (op == SDF_SUBTRACT || op == SDF_SUBTRACT_BLEND) ? -0.35f : 0.75f;
    Vec3 offset = {hit.normal.x * he.x * push, hit.normal.y * he.y * push, hit.normal.z * he.z * push};
    Vec3 pos = hit.position + offset;
    pos.x = snapVal(pos.x, grid);
    pos.y = snapVal(pos.y, grid);
    pos.z = snapVal(pos.z, grid);
    p.position = toF3(pos);
    computePrimitiveAABB(p);
    return p;
}

std::vector<SDFHandle> SDFEditor::handlesFor(const SDFPrimitive& p) const {
    Vec3 he = primitiveHalfExtents(p);
    std::vector<SDFHandle> hs;
    hs.reserve(6);
    const float3 localAxes[3] = {
        make_float3(1, 0, 0),
        make_float3(0, 1, 0),
        make_float3(0, 0, 1)
    };
    const float extArr[3] = {he.x, he.y, he.z};
    for (int a = 0; a < 3; ++a) {
        float3 worldAxis = rotateVector(localAxes[a], p.rotation);
        for (int s : {-1, 1}) {
            float3 hPos = p.position + worldAxis * ((float)s * extArr[a]);
            hs.push_back({toV3(hPos), toV3(worldAxis * (float)s), a, s, 0});
        }
    }
    return hs;
}

int SDFEditor::hoverHandle(Vec3 eye, Vec3 dir) const {
    if (mode != Build) return -1;
    const SDFPrimitive* p = selectedPrim();
    if (!p) return -1;
    dir = normalize(dir);
    auto hs = handlesFor(*p);
    int best = -1;
    float bestDist = 1e9f;
    for (int i = 0; i < (int)hs.size(); ++i) {
        Vec3 v = hs[i].pos - eye;
        float t = dot(v, dir);
        if (t <= 0.1f) continue;
        Vec3 closest = eye + dir * t;
        float d = length(closest - hs[i].pos);
        float thresh = std::max(0.18f, t * 0.032f);
        if (d < thresh && t < bestDist) {
            bestDist = t;
            best = i;
        }
    }
    return best;
}

void SDFEditor::place(const SDFPick& hit) {
    if (!hit.hit) return;
    if (mode == Paint) {
        paint(hit, Finish::Bare);
        return;
    }
    if (mode == Mine) {
        pushUndoSnapshot();
        Vec3 outPt = hit.position + hit.normal * 0.1f;
        int bx = floorToInt(outPt.x), by = floorToInt(outPt.y), bz = floorToInt(outPt.z);
        land.setVoxelEdit(bx, by, bz, material);
        notice = "Placed block";
        return;
    }
    // Build mode: place new SDF primitive
    pushUndoSnapshot();
    SDFPrimitive p = previewPlacement(hit);
    p.id = nextId();
    land.updatePrimitive(p);
    selected = p.id;
    notice = std::string("Placed ") + kOperationNames[p.operation] + " " + kPrimitiveNames[p.type];
}

void SDFEditor::left(const SDFPick& hit, int hoverIdx, bool altVertical, bool translate, double mx, double my) {
    if (mode == Paint) {
        if (hit.hit) paint(hit, finish);
        return;
    }
    if (mode == Mine) {
        if (!hit.hit) return;
        pushUndoSnapshot();
        land.mineBlock(hit);
        notice = "Mined block";
        return;
    }
    // Build mode
    if (const SDFPrimitive* sel = selectedPrim()) {
        if (translate) {
            m_beforeDrag = land.state;
            m_original = *sel;
            m_startX = mx; m_startY = my;
            float3 axis = altVertical ? make_float3(0, 1, 0) : rotateVector(make_float3(1, 0, 0), sel->rotation);
            m_active = {toV3(sel->position), toV3(axis), altVertical ? 1 : 0, 1, 1};
            dragging = true;
            displacement = 0.0f;
            return;
        }
        if (hoverIdx >= 0) {
            auto hs = handlesFor(*sel);
            if (hoverIdx < (int)hs.size()) {
                m_beforeDrag = land.state;
                m_original = *sel;
                m_startX = mx; m_startY = my;
                m_active = hs[hoverIdx];
                dragging = true;
                displacement = 0.0f;
                return;
            }
        }
    }

    // Select SDF primitive (prefer cutter when aiming through an opening!)
    if (hit.hit && (hit.cutterId > 0 || hit.primId > 0)) {
        selected = hit.cutterId > 0 ? hit.cutterId : hit.primId;
        if (const SDFPrimitive* p = selectedPrim()) {
            notice = std::string("Selected #") + std::to_string(p->id) + " " +
                     kOperationNames[p->operation] + " " + kPrimitiveNames[p->type];
        }
    } else {
        selected = 0;
    }
}

void SDFEditor::depthDrag() {
    if (dragging && m_active.kind == 1) {
        float3 zAxis = rotateVector(make_float3(0, 0, 1), m_original.rotation);
        m_active.axis = toV3(zAxis);
        m_active.localAxis = 2;
    }
}

void SDFEditor::drag(double mx, double my, Vec3 right, Vec3 up, float scale) {
    if (!dragging) return;
    Vec3 screenDelta = right * float(mx - m_startX) * scale - up * float(my - m_startY) * scale;
    float delta = snapVal(dot(screenDelta, m_active.axis), grid);
    if (std::fabs(delta - displacement) < 1e-5f) return;
    displacement = delta;

    SDFPrimitive edited = m_original;
    if (m_active.kind == 1) {
        // Translate along axis
        edited.position = m_original.position + toF3(m_active.axis * delta);
        computePrimitiveAABB(edited);
    } else {
        // Resize half-extent along localAxis and shift center by half the delta so opposite face stays anchored!
        Vec3 oldHe = primitiveHalfExtents(m_original);
        float oldArr[3] = {oldHe.x, oldHe.y, oldHe.z};
        float newHe = std::max(0.125f, oldArr[m_active.localAxis] + delta * 0.5f);
        float actualDelta = (newHe - oldArr[m_active.localAxis]) * 2.0f;
        setPrimitiveHalfExtent(edited, m_active.localAxis, newHe);
        edited.position = m_original.position + toF3(m_active.axis * (actualDelta * 0.5f));
        computePrimitiveAABB(edited);
    }
    land.updatePrimitive(edited);
}

void SDFEditor::endDrag(bool cancel) {
    if (!dragging) return;
    dragging = false;
    if (cancel) {
        land.setState(m_beforeDrag);
        notice = "Cancelled";
    } else if (std::fabs(displacement) > 1e-5f) {
        m_past.push_back(std::move(m_beforeDrag));
        if (m_past.size() > 64) m_past.erase(m_past.begin());
        m_future.clear();
    }
    displacement = 0.0f;
}

void SDFEditor::paint(const SDFPick& hit, Finish f) {
    if (!hit.hit) return;
    pushUndoSnapshot();
    if (hit.primId > 0) {
        if (SDFPrimitive* p = land.findPrimitive(hit.primId)) {
            SDFPrimitive copy = *p;
            copy.finish = (int)f;
            land.updatePrimitive(copy);
            notice = (f == Finish::Bare) ? "Cleared SDF finish" : "Painted SDF finish";
            return;
        }
    }
    land.setTerrainPaint(hit.cellX, hit.cellZ, f);
    notice = (f == Finish::Bare) ? "Cleared terrain finish" : "Painted terrain finish";
}

void SDFEditor::erase() {
    if (selected <= 0) return;
    pushUndoSnapshot();
    land.removePrimitive(selected);
    selected = 0;
    notice = "Removed SDF primitive";
}

void SDFEditor::duplicateSelected() {
    const SDFPrimitive* p = selectedPrim();
    if (!p) return;
    pushUndoSnapshot();
    SDFPrimitive copy = *p;
    copy.id = nextId();
    Vec3 he = primitiveHalfExtents(*p);
    float3 step = rotateVector(make_float3(he.x * 2.0f, 0, 0), p->rotation);
    copy.position = copy.position + step;
    computePrimitiveAABB(copy);
    land.updatePrimitive(copy);
    selected = copy.id;
    notice = "Duplicated SDF";
}

void SDFEditor::rotateSelected(bool tiltX) {
    if (SDFPrimitive* p = selectedPrimMutable()) {
        pushUndoSnapshot();
        SDFPrimitive copy = *p;
        float4 dq = tiltX ? quatFromAxisAngle(1, 0, 0, 1.5707963f)
                          : quatFromAxisAngle(0, 1, 0, 1.5707963f);
        copy.rotation = quatNormalize(quatMul(dq, copy.rotation));
        computePrimitiveAABB(copy);
        land.updatePrimitive(copy);
        notice = tiltX ? "Tilted 90 deg" : "Rotated 90 deg";
    } else {
        if (tiltX) pitchQuarter = (pitchQuarter + 1) & 3;
        else       yawQuarter   = (yawQuarter + 1) & 3;
    }
}

void SDFEditor::cycleOperation() {
    // Cycle the 4 most useful building ops quickly: Union -> Subtract -> Smooth Union -> Smooth Subtract
    switch (op) {
        case SDF_UNION:          op = SDF_SUBTRACT; break;
        case SDF_SUBTRACT:       op = SDF_UNION_BLEND; break;
        case SDF_UNION_BLEND:    op = SDF_SUBTRACT_BLEND; break;
        default:                 op = SDF_UNION; break;
    }
    if (SDFPrimitive* p = selectedPrimMutable()) {
        pushUndoSnapshot();
        SDFPrimitive copy = *p;
        copy.operation = (int)op;
        if ((op == SDF_UNION_BLEND || op == SDF_SUBTRACT_BLEND) && copy.blendFactor < 0.05f) {
            copy.blendFactor = std::max(0.35f, blendFactor);
        }
        computePrimitiveAABB(copy);
        land.updatePrimitive(copy);
        notice = std::string("Op -> ") + kOperationNames[copy.operation];
    }
}

void SDFEditor::undo(bool redo) {
    auto& src = redo ? m_future : m_past;
    auto& dst = redo ? m_past : m_future;
    if (src.empty()) {
        notice = redo ? "Nothing to redo" : "Nothing to undo";
        return;
    }
    dst.push_back(land.state);
    SDFState target = std::move(src.back());
    src.pop_back();
    land.setState(std::move(target));
    if (selected > 0 && !land.findPrimitive(selected)) selected = 0;
    notice = redo ? "Redone" : "Undone";
}

bool SDFEditor::restore() {
    SDFState loaded;
    if (!loadSDFState(loaded, file)) return false;
    if (requestedTreeLayout != TreeLayout::Unspecified) loaded.treeLayout = requestedTreeLayout;
    if(loaded.treeLayout==TreeLayout::Unspecified) {
        if(land.terrain.trees.prefabs && land.legacyEditsTouchTrees(loaded)) return false;
        loaded.treeLayout=land.state.treeLayout;
    }
    if(loaded.treeLayout!=land.state.treeLayout) return false;
    pushUndoSnapshot();
    land.setState(std::move(loaded));
    selected = 0;
    return true;
}

void SDFEditor::buildOverlayLines(const SDFPick& hit, Vec3 /*eye*/, Vec3 /*dir*/, int hoverIdx,
                                  std::vector<LineVertex>& out) const {
    if (mode == Mine && hit.hit) {
        drawVoxelBox(out, hit.cellX, hit.cellY, hit.cellZ, 1.0f, 0.95f, 0.65f);
        return;
    }
    if (mode == Paint && hit.hit) {
        if (hit.primId > 0) {
            if (const SDFPrimitive* p = land.findPrimitive(hit.primId)) {
                drawOrientedBox(out, *p, 0.45f, 0.95f, 0.55f, 0.04f);
            }
        } else {
            drawVoxelBox(out, hit.cellX, hit.cellY, hit.cellZ, 0.45f, 0.95f, 0.55f);
        }
        return;
    }

    // Build mode overlays
    if (const SDFPrimitive* sel = selectedPrim()) {
        bool isCut = (sel->operation == SDF_SUBTRACT || sel->operation == SDF_SUBTRACT_BLEND);
        drawOrientedBox(out, *sel, isCut ? 1.0f : 0.35f, isCut ? 0.52f : 0.92f, isCut ? 0.12f : 0.95f, 0.03f);
        auto hs = handlesFor(*sel);
        for (int i = 0; i < (int)hs.size(); ++i) {
            bool active = (i == hoverIdx);
            float sz = active ? 0.18f : 0.12f;
            if (active) drawHandleMarker(out, hs[i].pos, sz, 1.0f, 1.0f, 0.25f);
            else        drawHandleMarker(out, hs[i].pos, sz, 1.0f, 0.55f, 0.15f);
        }
    } else if (hit.hit) {
        // Highlight hovered cutter opening or solid primitive
        if (hit.cutterId > 0) {
            if (const SDFPrimitive* c = land.findPrimitive(hit.cutterId)) {
                drawOrientedBox(out, *c, 1.0f, 0.50f, 0.12f, 0.025f);
            }
        } else if (hit.primId > 0) {
            if (const SDFPrimitive* s = land.findPrimitive(hit.primId)) {
                drawOrientedBox(out, *s, 0.60f, 0.90f, 1.0f, 0.02f);
            }
        }
        // Subtle placement ghost preview
        SDFPrimitive ghost = previewPlacement(hit);
        bool isCut = (op == SDF_SUBTRACT || op == SDF_SUBTRACT_BLEND);
        drawOrientedBox(out, ghost, isCut ? 0.95f : 0.45f, isCut ? 0.35f : 0.85f, isCut ? 0.20f : 0.55f, 0.0f);
    }
}
