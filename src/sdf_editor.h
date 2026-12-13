#pragma once

#include "sdf_world.h"
#include <string>
#include <vector>

struct SDFHandle {
    Vec3 pos;
    Vec3 axis; // world-space axis direction
    int  localAxis = 0; // 0=X, 1=Y, 2=Z
    int  sign = 1;      // +1 or -1
    int  kind = 0;      // 0 = resize face handle, 1 = translate
};

class SDFEditor {
public:
    SDFLandscape land;
    TreeLayout requestedTreeLayout = TreeLayout::Unspecified;

    enum Mode { Mine = 0, Build = 1, Paint = 2 } mode = Build;
    PrimitiveType shape = SDF_ROUNDED_BOX;
    OperationType op = SDF_UNION;
    Finish finish = Finish::Grass;
    uint8_t material = ASHLAR;
    float blendFactor = 0.40f;
    float rounding = 0.0f;

    int selected = 0;        // authored SDFPrimitive::id (0 = none)
    int yawQuarter = 0;      // 0..3 quarter turns for next placement
    int pitchQuarter = 0;    // 0..3 quarter pitch turns for next placement
    float grid = 0.25f;      // snap grid (1.0, 0.25, 0.125, 0.05)

    bool dragging = false;
    float displacement = 0.0f;

    std::filesystem::path file = "world.sdf";
    std::string notice;

    const SDFPrimitive* selectedPrim() const;
    SDFPrimitive* selectedPrimMutable();

    SDFPrimitive previewPlacement(const SDFPick& hit) const;
    void place(const SDFPick& hit);
    void left(const SDFPick& hit, int hoverHandle, bool altVertical, bool translate, double mx, double my);
    void drag(double mx, double my, Vec3 right, Vec3 up, float scale);
    void depthDrag();
    float dragScale(Vec3 eye) const { return std::max(1.0f, length(m_active.pos - eye)) * 1.4004f; }
    void endDrag(bool cancel);

    void paint(const SDFPick& hit, Finish f);
    void erase();
    void duplicateSelected();
    void rotateSelected(bool tiltX);
    void cycleOperation();
    void undo(bool redo);
    void pushUndoSnapshot();
    bool restore();

    int hoverHandle(Vec3 eye, Vec3 dir) const;
    void buildOverlayLines(const SDFPick& hit, Vec3 eye, Vec3 dir, int hoverIdx,
                           std::vector<LineVertex>& out) const;

private:
    int nextId() const;
    std::vector<SDFHandle> handlesFor(const SDFPrimitive& p) const;

    std::vector<SDFState> m_past, m_future;
    SDFState m_beforeDrag;
    SDFPrimitive m_original{};
    SDFHandle m_active{};
    double m_startX = 0.0, m_startY = 0.0;
};
