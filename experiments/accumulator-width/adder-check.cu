#include <iostream>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <random>
#include <vector>

#define xlns32_alt
#include ACC_HDR
#include "xlns32.cpp"
#include "xlns32d.cu"

__global__ void add_kernel(const xlns32 * a, const xlns32 * b, xlns32 * c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = xlns32d_add(a[i], b[i]);
}

static double value(xlns32 x) {
    const double r = pow(2.0, (double) (int) ((x & xlns32_logmask) - xlns32_logsignmask) / xlns32_scale);
    return (x & xlns32_signmask) ? -r : r;
}

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "cuda: %s\n", cudaGetErrorString(e));
        exit(2);
    }
}

int main() {
    const int n = 1 << 22;
    std::mt19937 g(1);
    std::vector<xlns32> a(n), b(n), c(n);
    for (int i = 0; i < n; i++) {
        const int d = (int) (g() % (40u * xlns32_scale)) - (int) (20u * xlns32_scale);
        a[i] = (xlns32_logsignmask + (g() % (8u * xlns32_scale))) | ((g() & 1) ? xlns32_signmask : 0);
        b[i] = ((a[i] & xlns32_logmask) + d) | ((g() & 1) ? xlns32_signmask : 0);
    }
    xlns32 *da, *db, *dc;
    const size_t bytes = n * sizeof(xlns32);
    check(xlns32d_table_init());
    check(cudaMalloc(&da, bytes));
    check(cudaMalloc(&db, bytes));
    check(cudaMalloc(&dc, bytes));
    check(cudaMemcpy(da, a.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(db, b.data(), bytes, cudaMemcpyHostToDevice));
    add_kernel<<<(n + 255) / 256, 256>>>(da, db, dc, n);
    check(cudaMemcpy(c.data(), dc, bytes, cudaMemcpyDeviceToHost));

    int mismatches = 0, same = 0, opposite = 0;
    double same_sq = 0, same_sum = 0, opposite_sq = 0;
    for (int i = 0; i < n; i++) {
        const xlns32 h = xlns32_add(a[i], b[i]);
        mismatches += h != c[i];
        const double exact = value(a[i]) + value(b[i]);
        if (exact == 0 || h == 0) continue;
        const double ulp = (log2(fabs(value(h))) - log2(fabs(exact))) * xlns32_scale;
        if ((a[i] ^ b[i]) & xlns32_signmask) {
            opposite_sq += ulp * ulp;
            opposite++;
        } else {
            same_sq += ulp * ulp;
            same_sum += ulp;
            same++;
        }
    }
    printf("{\"F\":%d,\"additions\":%d,\"mismatches\":%d,\"same_rms_ulp\":%.4f,\"same_bias_ulp\":%.4f,\"opposite_rms_ulp\":%.4f}\n",
           ACC_F, n, mismatches, sqrt(same_sq / same), same_sum / same, sqrt(opposite_sq / opposite));
    return mismatches != 0;
}
