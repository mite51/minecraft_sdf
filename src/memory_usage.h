#pragma once

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

struct MemoryUsage {
    bool available = false;
    double residentMiB = 0;
    double privateMiB = 0;
};

inline MemoryUsage processMemoryUsage() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(),
                               reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters))) {
        constexpr double mib = 1024.0 * 1024.0;
        return {true, counters.WorkingSetSize / mib, counters.PrivateUsage / mib};
    }
#endif
    return {};
}
