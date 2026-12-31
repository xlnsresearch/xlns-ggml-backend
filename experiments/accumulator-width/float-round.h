#pragma once

#include <cstdint>
#include <cstring>

#ifndef __CUDACC__
#define __host__
#define __device__
#endif

__host__ __device__ inline uint32_t float_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

__host__ __device__ inline float bits_float(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

template <int F>
__host__ __device__ inline float round_fraction(float x) {
    constexpr int s = 23 - F;
    if (s == 0) {
        return x;
    }
    const uint32_t u = float_bits(x);
    const uint32_t half = (1u << (s > 0 ? s - 1 : 0)) - 1u;
    return bits_float((u + half + ((u >> s) & 1u)) & ~((1u << s) - 1u));
}
