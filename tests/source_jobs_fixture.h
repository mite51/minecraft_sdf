#pragma once
#include "source_jobs.h"
#include "trees/forest_library.h"
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>

inline void checkSourceJobs(const TreePrefabs::Library* library=nullptr) {
    SourceJobs queue;
    int checked = 0;
    for (int mode = library ? 4 : 0; mode < (library ? 5 : 4); ++mode) {
        World reference, input;
        input.settings.legacyTrees = mode == 1;
        input.settings.allowRaise = mode != 2;
        input.trees.useCanopyPrototypes = mode == 3;
        reference.settings = input.settings;
        reference.trees.useCanopyPrototypes = input.trees.useCanopyPrototypes;
        input.trees.prefabs=reference.trees.prefabs=library;
        for (auto origin : {SourceJobs::Coord{-5,-26}, SourceJobs::Coord{-5,-12}, SourceJobs::Coord{0,0}}) {
            std::vector<SourceJobs::Coord> coords;
            for (int z = 0; z < 6; ++z)
                for (int x = 0; x < 6; ++x) coords.emplace_back(origin.first+x, origin.second+z);
            queue.submit(input, coords);
            std::vector<std::unique_ptr<Chunk>> results;
            auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
            while (!queue.poll(results)) {
                if (std::chrono::steady_clock::now() > deadline) throw std::runtime_error("Source jobs timed out");
                std::this_thread::yield();
            }
            if (results.size() != coords.size()) throw std::runtime_error("Missing source chunks");
            for (size_t i = 0; i < coords.size(); ++i) {
                const auto& c = *results[i];
                const auto* cpu = reference.generate(coords[i].first, coords[i].second);
                if (c.cx != cpu->cx || c.cz != cpu->cz || c.treeKeys != cpu->treeKeys || c.prefabTrees!=cpu->prefabTrees || c.blocks != cpu->blocks ||
                    std::memcmp(c.cornerH, cpu->cornerH, sizeof(c.cornerH)) ||
                    std::memcmp(c.shapedY, cpu->shapedY, sizeof(c.shapedY)) ||
                    std::memcmp(c.finish, cpu->finish, sizeof(c.finish)) ||
                    std::memcmp(c.mountain, cpu->mountain, sizeof(c.mountain)))
                    throw std::runtime_error("CUDA source mismatch at " + std::to_string(c.cx) + "," +
                        std::to_string(c.cz) + " in mode " + std::to_string(mode));
                ++checked;
            }
            if(library && (input.trees.builds() || reference.trees.builds()))
                throw std::runtime_error("Intact prefab placement constructed per-tree skeletons");
        }
    }
    std::printf("Compared %d CPU and CUDA source chunks including trees and corner heights.\n", checked);
}
