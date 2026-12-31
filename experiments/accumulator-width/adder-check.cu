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
#ifdef ACC_NEAREST
#include "nearest-add.h"
#define ACC_ADD nearest_add
#else
#define ACC_ADD xlns32d_add
#endif

__global__ void add_kernel(const xlns32 * a, const xlns32 * b, xlns32 * c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = ACC_ADD(a[i], b[i]);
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
    const xlns32 one = xlns32_logsignmask, neg = xlns32_signmask, top = xlns32_logmask;
    const xlns32 special[][3] = {{0, 0, 0}, {0, one, one}, {one, 0, one}, {0, one | neg, one | neg}, {one | neg, 0, one | neg}, {one, one | neg, 0},
                                 {0, neg, 0}, {xlns32_scale, (xlns32_scale - 1) | neg, 0}, {xlns32_scale | neg, xlns32_scale - 1, 0},
                                 {top, top, top}, {top - 1, top - 1, top}, {top | neg, top | neg, top | neg}, {top, one, top}};
    const int specials = sizeof(special) / sizeof(special[0]);
    for (int i = 0; i < specials; i++) {
        a[i] = special[i][0];
        b[i] = special[i][1];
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
    double same_sq = 0, same_sum = 0, opposite_sq = 0, opposite_sum = 0, far_sum[2] = {0, 0};
    int far_count[2] = {0, 0};
    for (int i = 0; i < specials; i++) {
        mismatches += special[i][2] == 0 ? fabs(value(c[i])) > 1e-36 : c[i] != special[i][2];
    }
    for (int i = specials; i < n; i++) {
#ifdef ACC_NEAREST
        const xlns32 h = c[i];
#else
        const xlns32 h = xlns32_add(a[i], b[i]);
        mismatches += h != c[i];
#endif
        const double exact = value(a[i]) + value(b[i]);
        if (exact == 0 || h == 0) continue;
        const double ulp = (log2(fabs(value(h))) - log2(fabs(exact))) * xlns32_scale;
        const double gap = fabs((double) (int) ((a[i] & xlns32_logmask) - (b[i] & xlns32_logmask))) / xlns32_scale;
        if (gap >= 5 && gap < 10) {
            const int k = ((a[i] ^ b[i]) & xlns32_signmask) != 0;
            far_sum[k] += ulp;
            far_count[k]++;
        }
        if ((a[i] ^ b[i]) & xlns32_signmask) {
            opposite_sq += ulp * ulp;
            opposite_sum += ulp;
#ifdef ACC_NEAREST
            mismatches += fabs(ulp) > 0.51;
#endif
            opposite++;
        } else {
            same_sq += ulp * ulp;
            same_sum += ulp;
#ifdef ACC_NEAREST
            mismatches += fabs(ulp) > 0.51;
#endif
            same++;
        }
    }
    printf("{\"adder\":\"%s\",\"F\":%d,\"additions\":%d,\"mismatches\":%d,\"same_rms_ulp\":%.4f,\"same_bias_ulp\":%.4f,\"opposite_rms_ulp\":%.4f,\"opposite_bias_ulp\":%.4f,\"drift_ulp\":%.4f}\n",
#ifdef ACC_NEAREST
           "nearest",
#else
           "xlnscpp",
#endif
           ACC_F, n, mismatches, sqrt(same_sq / same), same_sum / same, sqrt(opposite_sq / opposite), opposite_sum / opposite,
           (far_sum[0] / far_count[0] + far_sum[1] / far_count[1]) / 2);
    return mismatches != 0;
}
