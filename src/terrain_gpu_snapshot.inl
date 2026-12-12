constexpr int CHUNK_SIZE = BENCH_CHUNK_SIZE;
constexpr int SHIFT = CHUNK_SIZE == 16 ? 4 : CHUNK_SIZE == 32 ? 5 : 6;
constexpr int CORNERS = CHUNK_SIZE + 1;
constexpr int CHUNK_HEIGHT = 128;
template<class T> HD inline T bmin(T a, T b) { return a < b ? a : b; }
template<class T> HD inline T bmax(T a, T b) { return a > b ? a : b; }
HD inline float min4(float a, float b, float c, float d) { return bmin(bmin(a,b),bmin(c,d)); }
struct ColumnShape { int shapedY = -1; float h[4] = {1,1,1,1}; bool clamped[4] = {}; };
HD inline void computeShape(const float target[4], const float H[4], int sy, float limit, ColumnShape& s) {
    s.shapedY = sy;
    for (int i=0;i<4;++i) { s.h[i]=clampf(target[i]-sy,0.f,limit); s.clamped[i]=fabsf(s.h[i]-(H[i]-sy))>1e-4f; }
}
struct Chunk {
    int cx, cz;
    uint16_t enabledMask = 0xffff;
    uint8_t blocks[CHUNK_SIZE*CHUNK_SIZE*128];
    float cornerH[CORNERS*CORNERS];
    int16_t shapedY[CHUNK_SIZE*CHUNK_SIZE];
    uint8_t finish[CHUNK_SIZE*CHUNK_SIZE];
    bool mountain[CHUNK_SIZE*CHUNK_SIZE];
    HD uint8_t get(int x,int y,int z) const { return blocks[(y*CHUNK_SIZE+z)*CHUNK_SIZE+x]; }
};
struct World {
    const Chunk* chunks;
    int minX, minZ, width;
    struct Settings { bool smoothing=true, allowRaise=true; HD float maxTop() const {return allowRaise ? 2.f : 1.f;} } settings;
    HD const Chunk* find(int x,int z) const {
#ifdef TERRAIN_RESIDENT_RUNTIME
        int sx=((x%width)+width)%width, sz=((z%width)+width)%width;
        const Chunk* c=chunks+sz*width+sx;
        return c->cx==x && c->cz==z ? c : nullptr;
#else
        x-=minX; z-=minZ;
        return x>=0 && z>=0 && x<width && z<width ? chunks+z*width+x : nullptr;
#endif
    }
    HD bool enabled(int x,int z) const {
#ifdef TERRAIN_RESIDENT_RUNTIME
        const Chunk* c=find(x>>SHIFT,z>>SHIFT);
        return c && (c->enabledMask & (1u << (((z & 63)>>4)*4+((x & 63)>>4))));
#else
        return true;
#endif
    }
    HD bool sdfNeighbor(int x,int z,int dx,int dz) const {
#ifdef TERRAIN_RESIDENT_RUNTIME
        return !enabled(x+dx,z+dz);
#else
        return false;
#endif
    }
    HD uint8_t getBlock(int x,int y,int z) const {
        const Chunk* c=find(x>>SHIFT,z>>SHIFT);
        return c && y>=0 && y<128 ? c->get(x&(CHUNK_SIZE-1),y,z&(CHUNK_SIZE-1)) : 0;
    }
    HD ColumnShape columnShape(int x,int z) const;
    HD void blockTopHeights(int x,int y,int z,float out[4]) const;
};
// The benchmark always supplies a complete neighbor halo; this fallback is an
// error sentinel, never a substitute terrain generator.
HD inline float terrainHeight(float,float) { return -1000000.f; }
