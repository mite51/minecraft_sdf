#pragma once
#include "world.h"
#include <utility>

// One bounded batch covers a terrain tile and its halo. Polling never waits
// for CUDA. Results are editable CPU chunks after the async copy finishes.
class SourceJobs {
public:
    using Coord = std::pair<int,int>;
    static constexpr int capacity = 36;
    SourceJobs();
    ~SourceJobs();
    bool busy() const;
    void submit(World& world, const std::vector<Coord>& missing);
    bool poll(std::vector<std::unique_ptr<Chunk>>& completed);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
