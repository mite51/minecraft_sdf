#include "tree_skeleton.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr float kPi = 3.14159265358979f;
constexpr float kTwoPi = 6.28318530718f;
constexpr float kGoldenAngle = 2.39996323f;

// SplitMix32-style stream: cheap, stateless per step, never sticks at zero.
struct TreeRng {
    uint32_t s;
    explicit TreeRng(uint32_t seed) : s(seed * 0x9E3779B9u ^ 0x7F4A7C15u) {}
    uint32_t next() {
        uint32_t z = (s += 0x9E3779B9u);
        z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
        z = (z ^ (z >> 13)) * 0xC2B2AE35u;
        return z ^ (z >> 16);
    }
    float f() { return (float)(next() >> 8) * (1.0f / 16777216.0f); } // [0,1)
    float sym() { return f() * 2.0f - 1.0f; }                          // [-1,1)
    float range(float lo, float hi) { return lo + (hi - lo) * f(); }
    float range(const TreeRange& r) { return range(r.lo, r.hi); }
    int irange(int lo, int hi) { return hi <= lo ? lo : lo + (int)(next() % (uint32_t)(hi - lo + 1)); }
};

Vec3 dirFrom(float azimuth, float pitch) {
    float c = std::cos(pitch);
    return {std::cos(azimuth) * c, std::sin(pitch), std::sin(azimuth) * c};
}

// Any unit vector perpendicular to d.
Vec3 perpendicular(const Vec3& d) {
    Vec3 a = std::fabs(d.y) < 0.9f ? Vec3(0, 1, 0) : Vec3(1, 0, 0);
    return normalize(cross(d, a));
}

// Rotate v around unit axis k by angle a (Rodrigues).
Vec3 rotateAround(const Vec3& v, const Vec3& k, float a) {
    float c = std::cos(a), s = std::sin(a);
    return v * c + cross(k, v) * s + k * (dot(k, v) * (1.0f - c));
}

// Square (2x2) trunks keep at least this radius, so all four block columns
// around the corner axis (centres 0.707 away) stay wood.
constexpr float kSquareRadius = 0.76f;

struct Builder {
    const TreeSpecies& sp;
    TreeSkeleton& t;
    TreeRng rng;
    float crown = 1.0f; // crown scale for the tree's age
    // Trunk pieces in height order (a square lower trunk may carry a 1x1 leader).
    std::vector<int> trunkSegs;

    Builder(const TreeSpecies& s, TreeSkeleton& tree, uint32_t seed) : sp(s), t(tree), rng(seed) {}

    int addSegment(const std::vector<TreeNode>& pts, int parent, uint8_t level, TreeSegmentKind kind) {
        TreeSegment seg;
        seg.firstNode = (uint32_t)t.nodes.size();
        seg.nodeCount = (uint32_t)pts.size();
        seg.parent = parent;
        seg.level = level;
        seg.kind = (kind == SEG_LIMB && pts.front().r < sp.twigCutoff) ? SEG_TWIG : kind;
        t.nodes.insert(t.nodes.end(), pts.begin(), pts.end());
        t.segments.push_back(seg);
        return (int)t.segments.size() - 1;
    }

    // Point and radius at arc-length fraction u (0..1) along a segment.
    TreeNode pointOn(int segIdx, float u) const {
        const TreeSegment& s = t.segments[segIdx];
        float total = 0;
        for (uint32_t i = 1; i < s.nodeCount; ++i) total += length(t.node(s, i).p - t.node(s, i - 1).p);
        float want = clampf(u, 0.0f, 1.0f) * total;
        for (uint32_t i = 1; i < s.nodeCount; ++i) {
            const TreeNode& a = t.node(s, i - 1);
            const TreeNode& b = t.node(s, i);
            float l = length(b.p - a.p);
            if (want <= l || i + 1 == s.nodeCount) {
                float k = l > 1e-6f ? clampf(want / l, 0.0f, 1.0f) : 0.0f;
                return {a.p + (b.p - a.p) * k, lerpf(a.r, b.r, k)};
            }
            want -= l;
        }
        return t.node(s, 0);
    }

    Vec3 segmentDir(int segIdx, uint32_t i) const {
        const TreeSegment& s = t.segments[segIdx];
        uint32_t a = std::min(i, s.nodeCount - 2);
        return normalize(t.node(s, a + 1).p - t.node(s, a).p);
    }

    void addClump(const Vec3& c, float rXZ, float rY, int seg) {
        t.clumps.push_back({c, Vec3(rXZ, rY, rXZ), rng.next(), seg});
    }

    // Clumps never get thinner than the leaf voxels can hold as a surface.
    float clumpRadius(float scale = 1.0f) { return std::max(0.8f, rng.range(sp.clumpRadius) * scale * crown); }

    // Trunk leader from the root, leaning and gently S-curved. A large tree's
    // trunk is straight up its block corner instead (square), and when
    // `squareTop` < leaderLen it hands over to a 1x1 leader from there.
    int buildTrunk(float leaderLen, float topRadius, float squareTop = -1.0f) {
        float leanAz = rng.f() * kTwoPi;
        float leanAmt = std::sin(rng.f() * sp.lean);
        Vec3 leanDir(std::cos(leanAz), 0, std::sin(leanAz));
        Vec3 curveDir(-leanDir.z, 0, leanDir.x);
        float curveAmt = sp.curve * t.height * rng.sym();

        if (t.giant) {
            float top = squareTop > 0.0f ? std::min(squareTop, leaderLen) : leaderLen;
            std::vector<TreeNode> pts;
            const int n = 4;
            float rTop = std::max(kSquareRadius, lerpf(t.baseRadius, topRadius, top / leaderLen));
            for (int i = 0; i < n; ++i) {
                float u = (float)i / (float)(n - 1);
                float r = std::max(kSquareRadius, lerpf(t.baseRadius, rTop, u));
                pts.push_back({t.root + Vec3(0, u * top, 0), i == 0 ? r * 1.06f : r});
            }
            int sq = addSegment(pts, -1, 0, SEG_TRUNK);
            t.segments[sq].square = true;
            trunkSegs.push_back(sq);
            if (top < leaderLen - 0.5f) {
                // 1x1 leader from the centre of one of the four columns.
                Vec3 start = t.root + Vec3(-0.5f, top - 0.5f, -0.5f);
                std::vector<TreeNode> lead;
                int m = 4;
                for (int i = 0; i < m; ++i) {
                    float u = (float)i / (float)(m - 1);
                    lead.push_back({start + Vec3(0, u * (leaderLen - top + 0.5f), 0), lerpf(0.45f, topRadius, u)});
                }
                trunkSegs.push_back(addSegment(lead, sq, 0, SEG_TRUNK));
            }
            return sq;
        }

        int n = leaderLen > 9.0f ? 6 : (leaderLen > 3.0f ? 5 : 3);
        std::vector<TreeNode> pts;
        for (int i = 0; i < n; ++i) {
            float u = (float)i / (float)(n - 1);
            float y = u * leaderLen;
            Vec3 off = leanDir * (leanAmt * y) + curveDir * (curveAmt * std::sin(kPi * u));
            if (i > 0) off += Vec3(rng.sym(), 0, rng.sym()) * 0.04f;
            float r = lerpf(t.baseRadius, topRadius, u);
            if (i == 0) r *= 1.08f;
            pts.push_back({t.root + Vec3(off.x, y, off.z), r});
        }
        int seg = addSegment(pts, -1, 0, SEG_TRUNK);
        trunkSegs.push_back(seg);
        return seg;
    }

    // Point on the trunk at height y above the root (across all trunk pieces).
    TreeNode trunkAt(float y, int* segOut = nullptr) const {
        for (size_t i = 0; i < trunkSegs.size(); ++i) {
            const TreeSegment& s = t.segments[trunkSegs[i]];
            float y0 = t.node(s, 0).p.y - t.root.y, y1 = t.node(s, s.nodeCount - 1).p.y - t.root.y;
            if (y <= y1 || i + 1 == trunkSegs.size()) {
                if (segOut) *segOut = trunkSegs[i];
                return pointOn(trunkSegs[i], (y - y0) / std::max(1e-3f, y1 - y0));
            }
        }
        return t.node(t.segments[0], 0);
    }

    void buildRoots(int trunk) {
        if (t.age == AGE_SAPLING) return;
        int n = sp.rootFlares + (t.giant ? 2 : 0) - (t.age == AGE_YOUNG ? 1 : 0);
        if (n <= 0) return;
        float az0 = rng.f() * kTwoPi;
        for (int k = 0; k < n; ++k) {
            float az = az0 + (float)k * kTwoPi / (float)n + rng.sym() * 0.35f;
            TreeNode start = pointOn(trunk, 0.03f);
            start.p.y = t.root.y + t.baseRadius * rng.range(0.4f, 0.8f);
            Vec3 d = dirFrom(az, -rng.range(0.45f, 0.75f));
            float len = t.baseRadius * rng.range(1.6f, 2.4f) + 0.3f;
            std::vector<TreeNode> pts = {
                {start.p, t.baseRadius * 0.55f},
                {start.p + d * (len * 0.5f), t.baseRadius * 0.35f},
                {start.p + d * len - Vec3(0, 0.25f, 0), t.baseRadius * 0.16f},
            };
            addSegment(pts, trunk, 0, SEG_ROOT);
        }
    }

    // Length multiplier for a limb at relative height `rel` inside the crown.
    float envelope(float rel) const {
        switch (sp.canopy) {
        // Crowns taper toward the top.
        case CanopyShape::Dome: return 1.0f - 0.65f * std::pow(rel, 1.3f);
        case CanopyShape::Oval:
            return (0.60f + 0.45f * std::sin(kPi * clampf(rel * 0.85f + 0.1f, 0.0f, 1.0f))) * (1.0f - 0.35f * rel);
        case CanopyShape::FlatTop: return 1.0f - 0.30f * rel;
        default: return 1.0f;
        }
    }

    // Recursive limb with gravity droop; every tip carries clumps.
    void growBranch(const Vec3& start, Vec3 dir, float len, float r0, int parent, uint8_t level, int depthLeft) {
        int n = len > 4.0f ? 4 : 3;
        float step = len / (float)(n - 1);
        std::vector<TreeNode> pts;
        Vec3 p = start, d = normalize(dir);
        for (int j = 0; j < n; ++j) {
            float u = (float)j / (float)(n - 1);
            pts.push_back({p, lerpf(r0, r0 * 0.35f, u)});
            d.y -= sp.droop * step * 0.5f;
            d += Vec3(rng.sym(), rng.sym() * 0.5f, rng.sym()) * 0.12f;
            d = normalize(d);
            p += d * step;
        }
        int seg = addSegment(pts, parent, level, SEG_LIMB);

        if (depthLeft > 0) {
            int kids = rng.irange(1, level == 1 ? 3 : 2);
            for (int c = 0; c < kids; ++c) {
                TreeNode at = pointOn(seg, rng.range(0.45f, 0.9f));
                Vec3 pd = segmentDir(seg, (uint32_t)(n / 2));
                Vec3 axis = rotateAround(perpendicular(pd), pd, rng.f() * kTwoPi);
                Vec3 cd = rotateAround(pd, axis, rng.range(0.4f, 0.8f));
                cd.y += 0.25f;
                growBranch(at.p, cd, len * sp.childLength * rng.range(0.8f, 1.15f), at.r * 0.8f, seg,
                           (uint8_t)(level + 1), depthLeft - 1);
            }
        }

        // Clumps at the tip, strung along the final direction (and a little sideways).
        const TreeNode& tip = pts.back();
        Vec3 tipDir = normalize(pts.back().p - pts[pts.size() - 2].p);
        Vec3 side = perpendicular(tipDir);
        for (int k = 0; k < sp.clumpsPerTip; ++k) {
            float rad = clumpRadius(level >= 2 ? 0.85f : 1.0f);
            Vec3 c = tip.p + tipDir * (rad * 0.6f * (float)k) + side * (rng.sym() * rad * 0.4f * (float)k) +
                     Vec3(0, rad * sp.clumpSquash * 0.25f, 0) + Vec3(rng.sym(), rng.sym(), rng.sym()) * (0.15f * rad);
            addClump(c, rad, rad * sp.clumpSquash, seg);
        }
    }

    void buildBranching() {
        float fork = rng.range(sp.forkHeight) * t.height;
        bool split = sp.leaderTop <= sp.forkHeight.hi + 1e-3f; // trunk ends at the fork
        float leaderLen = split ? fork : sp.leaderTop * t.height;
        int trunk = buildTrunk(leaderLen, t.baseRadius * sp.taper);
        buildRoots(trunk);

        int count = rng.irange(sp.branchMin, sp.branchMax) + (t.giant ? 1 : 0);
        if (t.age == AGE_SAPLING) count = std::max(2, count / 2);
        int depth = std::max(0, sp.depth - (t.age == AGE_SAPLING ? 2 : (t.age == AGE_YOUNG ? 1 : 0)));
        float az0 = rng.f() * kTwoPi;
        for (int i = 0; i < count; ++i) {
            float h, az;
            if (split) {
                h = leaderLen;
                az = az0 + (float)i * kTwoPi / (float)count + rng.sym() * 0.35f;
            } else {
                float u = ((float)i + 0.5f + rng.sym() * 0.35f) / (float)count;
                h = lerpf(fork, leaderLen * 0.95f, clampf(u, 0.0f, 1.0f));
                az = az0 + (float)i * kGoldenAngle + rng.sym() * 0.4f;
            }
            float rel = clampf((h - fork) / std::max(0.5f, t.height - fork), 0.0f, 1.0f);
            // Giants are taller, but their crowns shouldn't scale fully with height.
            float len = rng.range(sp.branchLength) * t.height * envelope(rel) * (t.giant ? 0.75f : 1.0f);
            TreeNode at = pointOn(trunk, h / leaderLen);
            float r0 = split ? at.r * 0.75f : std::min(at.r * 0.7f, t.baseRadius * 0.6f);
            growBranch(at.p, dirFrom(az, rng.range(sp.branchPitch)), len, r0, trunk, 1, depth);
        }

        // The leader itself ends in foliage unless the trunk split into limbs.
        if (!split) {
            const TreeSegment& lead = t.segments[trunkSegs.back()];
            TreeNode top = t.node(lead, lead.nodeCount - 1);
            float rad = clumpRadius(1.1f);
            addClump(top.p + Vec3(0, rad * sp.clumpSquash * 0.45f, 0), rad, rad * sp.clumpSquash, trunk);
        }

        // Filler clumps between existing ones, pulled toward the trunk, so domes read solid.
        if (sp.fillCanopy && t.clumps.size() >= 2) {
            size_t tips = t.clumps.size();
            int fills = 2 + (int)tips / 3 + (t.giant ? 3 : 0);
            Vec3 axis = t.root;
            for (int k = 0; k < fills; ++k) {
                const TreeClump& a = t.clumps[rng.next() % tips];
                const TreeClump& b = t.clumps[rng.next() % tips];
                Vec3 mid = (a.center + b.center) * 0.5f;
                Vec3 inward(axis.x - mid.x, 0, axis.z - mid.z);
                mid += inward * 0.3f;
                float rad = (a.radii.x + b.radii.x) * 0.5f * rng.range(0.95f, 1.15f);
                addClump(mid, rad, rad * sp.clumpSquash, trunk);
            }
        }
    }

    // Conifers: a straight leader with distinct tiers of drooping branches,
    // each tier a ring of flat sprays, shrinking toward the top. Older trees
    // carry their crown higher, over a bare lower trunk with a few dead stubs.
    void buildWhorled() {
        float baseFrac = rng.range(sp.forkHeight);
        switch (t.age) {
        case AGE_SAPLING: baseFrac *= 0.4f; break;
        case AGE_YOUNG: baseFrac *= 0.7f; break;
        case AGE_ADULT: baseFrac += 0.14f; break;
        default: baseFrac += 0.32f; break;
        }
        float crownBase = std::max(0.4f, baseFrac * t.height);
        int trunk = buildTrunk(t.height, t.baseRadius * sp.taper, crownBase + 1.5f);
        buildRoots(trunk);

        float maxLen = rng.range(sp.branchLength) * t.height * (t.giant ? 0.85f : 1.0f);
        float spacing = clampf(2.9f * crown, 1.6f, 3.3f) * rng.range(0.92f, 1.08f);
        int tier = 0;
        for (float y = crownBase; y < t.height - 1.2f * crown; ++tier) {
            float rel = (y - crownBase) / std::max(0.5f, t.height - crownBase);
            float len = maxLen * std::pow(1.0f - rel, 0.85f) + 0.35f;
            int n = rng.irange(sp.branchMin, sp.branchMax) - (t.age == AGE_SAPLING ? 2 : 0);
            float az0 = rng.f() * kTwoPi;
            int atSeg = 0;
            TreeNode at = trunkAt(y, &atSeg);
            for (int k = 0; k < n; ++k) {
                float az = az0 + (float)k * kTwoPi / (float)n + rng.sym() * 0.3f;
                Vec3 d = dirFrom(az, rng.range(sp.branchPitch));
                float r0 = std::min(at.r * 0.45f, 0.18f);
                std::vector<TreeNode> pts;
                Vec3 p = at.p;
                for (int j = 0; j < 3; ++j) {
                    pts.push_back({p, lerpf(r0, r0 * 0.35f, (float)j * 0.5f)});
                    d.y -= sp.droop * len * 0.25f;
                    d = normalize(d);
                    p += d * (len * 0.5f);
                }
                int seg = addSegment(pts, atSeg, 1, SEG_LIMB);
                // Flat sprays along the branch: wide, thin (but at least
                // ~1.5 voxels so the tier keeps a surface), bigger low down.
                float base = lerpf(sp.clumpRadius.hi, sp.clumpRadius.lo, rel) * crown * (t.giant ? 1.15f : 1.0f);
                for (int c = 0; c < sp.clumpsPerTip; ++c) {
                    float u = sp.clumpsPerTip == 1 ? 1.0f : lerpf(0.45f, 1.0f, (float)c / (float)(sp.clumpsPerTip - 1));
                    float rad = std::max(0.8f, base * rng.range(0.9f, 1.1f) * (0.75f + 0.25f * u));
                    addClump(pointOn(seg, u).p, rad, std::max(0.78f, rad * sp.clumpSquash), seg);
                }
            }
            y += spacing * (1.0f - 0.25f * rel);
        }

        // Dead stubs on the bare lower trunk of older trees (visual twigs).
        if (t.age >= AGE_ADULT && crownBase > 3.0f) {
            int stubs = rng.irange(2, t.giant ? 6 : 4);
            for (int k = 0; k < stubs; ++k) {
                float y = rng.range(crownBase * 0.35f, crownBase - 0.5f);
                int atSeg = 0;
                TreeNode at = trunkAt(y, &atSeg);
                Vec3 d = dirFrom(rng.f() * kTwoPi, -rng.range(0.1f, 0.5f));
                float off = t.giant ? 0.0f : at.r * 0.5f;
                Vec3 p0 = at.p + Vec3(d.x, 0, d.z) * off;
                std::vector<TreeNode> pts = {{p0, 0.07f}, {p0 + d * rng.range(0.6f, 1.4f) * crown + d * at.r, 0.03f}};
                addSegment(pts, atSeg, 1, SEG_LIMB); // thinner than twigCutoff: visual only
            }
        }

        // Pointed top: a small tall clump on the leader tip.
        const TreeSegment& lead = t.segments[trunkSegs.back()];
        TreeNode top = t.node(lead, lead.nodeCount - 1);
        float rad = std::max(0.8f, sp.clumpRadius.lo * 0.75f * crown);
        addClump(top.p - Vec3(0, 0.3f, 0), rad, rad * 1.6f, trunkSegs.back());
    }

    void buildBush() {
        // A short visual-only stem; the bush is almost entirely clumps.
        float stemTop = t.height * sp.leaderTop;
        std::vector<TreeNode> stem = {{t.root, t.baseRadius}, {t.root + Vec3(0, stemTop, 0), t.baseRadius * sp.taper}};
        int trunk = addSegment(stem, -1, 0, SEG_TRUNK);
        t.segments[trunk].kind = SEG_TWIG;

        float main = clampf(t.height * 0.5f, sp.clumpRadius.lo, sp.clumpRadius.hi);
        Vec3 c0 = t.root + Vec3(rng.sym() * 0.15f, t.height - main * sp.clumpSquash, rng.sym() * 0.15f);
        addClump(c0, main, main * sp.clumpSquash, trunk);

        int extra = rng.irange(sp.branchMin, sp.branchMax) - 1;
        float az0 = rng.f() * kTwoPi;
        for (int k = 0; k < extra; ++k) {
            float az = az0 + (float)k * kTwoPi / (float)std::max(1, extra) + rng.sym() * 0.5f;
            float rad = main * rng.range(0.6f, 0.85f);
            Vec3 c = t.root + Vec3(std::cos(az) * main * 0.75f, rad * sp.clumpSquash * rng.range(0.8f, 1.1f),
                                   std::sin(az) * main * 0.75f);
            std::vector<TreeNode> twig = {{stem[1].p, t.baseRadius * 0.8f}, {c, t.baseRadius * 0.4f}};
            int seg = addSegment(twig, trunk, 1, SEG_LIMB);
            addClump(c, rad, rad * sp.clumpSquash, seg);
        }
    }

    void pickTints() {
        float total = 0;
        for (const TreeTint& tt : sp.leafTints) total += tt.weight;
        float pick = rng.f() * total;
        const TreeTint* chosen = &sp.leafTints[0];
        for (const TreeTint& tt : sp.leafTints) {
            if (tt.weight <= 0) continue;
            chosen = &tt;
            if (pick < tt.weight) break;
            pick -= tt.weight;
        }
        float v = 1.0f + rng.sym() * 0.06f; // small per-tree brightness jitter
        t.leafTint[0] = chosen->r * v;
        t.leafTint[1] = chosen->g * v;
        t.leafTint[2] = chosen->b * v;
        float b = 1.0f + rng.sym() * sp.barkTintVariation;
        for (int i = 0; i < 3; ++i) t.barkTint[i] = sp.barkTint[i] * b;
    }

    void computeBounds() {
        Vec3 mn = t.root, mx = t.root;
        auto grow = [&](const Vec3& c, const Vec3& r) {
            mn = Vec3(std::min(mn.x, c.x - r.x), std::min(mn.y, c.y - r.y), std::min(mn.z, c.z - r.z));
            mx = Vec3(std::max(mx.x, c.x + r.x), std::max(mx.y, c.y + r.y), std::max(mx.z, c.z + r.z));
        };
        for (const TreeNode& n : t.nodes) grow(n.p, Vec3(n.r, n.r, n.r));
        for (const TreeClump& c : t.clumps) grow(c.center, c.radii);
        t.boundsMin = mn;
        t.boundsMax = mx;
    }
};

} // namespace

bool treeCanBeLarge(int species) { return treeSpecies(species).largeChance > 0.0f; }

TreeSkeleton buildTreeSkeleton(int species, uint32_t seed, const Vec3& root, int age) {
    const TreeSpecies& sp = treeSpecies(species);
    TreeSkeleton t;
    t.species = (uint8_t)((species >= 0 && species < TREE_SPECIES_COUNT) ? species : 0);
    t.seed = seed;
    age = std::clamp(age, 0, AGE_COUNT - 1);
    if (sp.form == TreeForm::Bush || (age == AGE_LARGE && !treeCanBeLarge(t.species))) age = AGE_ADULT;
    t.age = (uint8_t)age;
    t.giant = age == AGE_LARGE;
    // A 2x2 trunk stands on the corner shared by the root block's four columns.
    t.root = t.giant ? root + Vec3(0.5f, 0.0f, 0.5f) : root;

    Builder b(sp, t, seed);
    float h = t.giant ? b.rng.range(sp.largeHeight) : b.rng.range(sp.height);
    float r = t.giant ? b.rng.range(sp.largeTrunkRadius) : b.rng.range(sp.trunkRadius);
    float stage = b.rng.f(); // where in its age band this tree sits
    switch (age) {
    case AGE_SAPLING:
        h = std::max(2.5f, h * lerpf(0.20f, 0.30f, stage));
        r *= 0.30f;
        b.crown = 0.55f;
        break;
    case AGE_YOUNG:
        h *= lerpf(0.48f, 0.66f, stage);
        r *= 0.60f;
        b.crown = 0.75f;
        break;
    case AGE_LARGE: b.crown = 1.15f; break;
    default: break;
    }
    t.height = h;
    t.baseRadius = r;

    switch (sp.form) {
    case TreeForm::Branching: b.buildBranching(); break;
    case TreeForm::Whorled: b.buildWhorled(); break;
    case TreeForm::Bush: b.buildBush(); break;
    }
    b.pickTints();
    b.computeBounds();
    return t;
}
