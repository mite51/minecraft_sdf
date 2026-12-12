#pragma once
#ifdef __CUDACC__
#define SOURCE_HD __host__ __device__
#else
#define SOURCE_HD
#endif
