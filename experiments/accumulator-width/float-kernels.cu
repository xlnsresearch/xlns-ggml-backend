#include <math.h>
#include <stdint.h>

#include "lns-cuda-kernels.h"
#include "float-round.h"

namespace {

#if VALUE_BITS == 32
using stored = uint32_t;
#else
using stored = uint16_t;
#endif

struct product {
    float v;
    __device__ operator stored() const;
};

struct float_arith {
    using value = stored;
    static constexpr int shift = 32 - VALUE_BITS;
    static constexpr const char * name = "xlns16";
    static constexpr const char * sum_mode = "base";
    static constexpr const char * monte_impl = nullptr;
    static constexpr value zero = 0;
    static constexpr value neg_inf = (value) (0xFF800000u >> shift);

    struct reduction {
        using acc = float;
        struct state {};
        static constexpr bool stochastic = false;
        __device__ static state start(unsigned, uint64_t, uint64_t) { return {}; }
        __device__ static acc from(product p) { return round_fraction<ACC_F>(p.v); }
        __device__ static acc from(value v) { return to_f32(v); }
        __device__ static acc add(acc a, product p, state &) { return round_fraction<ACC_F>(__fadd_rn(a, p.v)); }
        __device__ static acc add(acc a, value v, state &) { return round_fraction<ACC_F>(__fadd_rn(a, to_f32(v))); }
        __device__ static value finish(acc a) { return from_f32(a); }
    };

    static cudaError_t upload_tables() { return cudaSuccess; }

    __device__ static value from_f32(float x) { return (value) (float_bits(round_fraction<23 - shift>(x)) >> shift); }
    __device__ static float to_f32(value v) { return bits_float((uint32_t) v << shift); }
    __device__ static value add(value a, value b) { return from_f32(__fadd_rn(to_f32(a), to_f32(b))); }
    __device__ static value sub(value a, value b) { return from_f32(__fadd_rn(to_f32(a), -to_f32(b))); }
    __device__ static product mul(value a, value b) { return {__fmul_rn(to_f32(a), to_f32(b))}; }
    __device__ static value div(value a, value b) { return from_f32(to_f32(a) / to_f32(b)); }
    __device__ static bool gt(value a, value b) { return to_f32(a) > to_f32(b); }
    __device__ static bool is_zero(value v) { return to_f32(v) == 0.0f; }
    __device__ static value exp(value v) { return from_f32(::expf(to_f32(v))); }
    __device__ static value sqrt(value v) { return from_f32(::sqrtf(to_f32(v))); }
    __device__ static value recip(value v) { return from_f32(1.0f / to_f32(v)); }
    __device__ static value silu(value v) { const float x = to_f32(v); return from_f32(x / (1.0f + ::expf(-x))); }
    __device__ static value gelu(value v) { const float x = to_f32(v); return from_f32(0.5f * x * (1.0f + ::erff(x * 0.70710678f))); }
    __device__ static value relu(value v) { return to_f32(v) > 0.0f ? v : zero; }
    __device__ static value tanh(value v) { return from_f32(::tanhf(to_f32(v))); }
    __device__ static value mask_from_f32(float m) { return m <= -3.0e38f ? neg_inf : from_f32(m); }
};

__device__ product::operator stored() const { return float_arith::from_f32(v); }

}

#include "lns-cuda-kernels.cuh"

const lns_cuda::kernel_set & lns_cuda::xlns16_kernels() {
    static const detail::kernel_set_impl<float_arith> kernels{};
    return kernels;
}
