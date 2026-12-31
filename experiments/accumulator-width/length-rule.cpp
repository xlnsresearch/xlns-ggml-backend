#include "float-round.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>

static const int LNS_F[] = {7, 9, 11, 13, 15};
static const int FLOAT_F[] = {7, 13};
static const int TERMS = 65536, TRIALS = 480, THREADS = 8;
static const int ROWS = 7;

using table = std::vector<std::array<double, ROWS>>;

static double to_grid(double v, int f) {
    return std::floor(std::ldexp(v, f) + 0.5) / std::ldexp(1.0, f);
}

static float narrow(float x, int f) {
    return f == 7 ? round_fraction<7>(x) : round_fraction<13>(x);
}

static bool rounding_ok() {
    std::mt19937 g(7);
    std::uniform_real_distribution<float> u(-1000.0f, 1000.0f);
    for (int i = 0; i < 2000000; i++) {
        const float x = u(g);
        for (int f : FLOAT_F) {
            int e;
            const double m = std::frexp((double) x, &e);
            if ((double) narrow(x, f) != std::ldexp(std::nearbyint(std::ldexp(m, f + 1)), e - f - 1)) return false;
        }
    }
    return true;
}

static void trial(bool squares, std::mt19937_64 & g, table & bias) {
    std::normal_distribution<double> n(0, 1);
    std::array<double, 5> lns{};
    std::array<float, 2> flt{};
    double exact = 0;
    size_t row = 0;
    for (int k = 1; k <= TERMS; k++) {
        const double x = std::fabs(n(g)), y = squares ? x : std::fabs(n(g));
        const double term = to_grid(std::log2(x + 1e-300), 7) + to_grid(std::log2(y + 1e-300), 7);
        const double v = std::exp2(term);
        const float p = round_fraction<7>((float) x) * round_fraction<7>((float) y);
        exact += v;
        for (int i = 0; i < 5; i++) {
            if (k == 1) { lns[i] = term; continue; }
            const double hi = std::max(lns[i], term), z = std::min(lns[i], term) - hi;
            lns[i] = hi + to_grid(std::log2(1 + std::exp2(z)), LNS_F[i]);
        }
        for (int i = 0; i < 2; i++) flt[i] = narrow(flt[i] + p, FLOAT_F[i]);
        if (k >= 16 && (k & (k - 1)) == 0) {
            for (int i = 0; i < 5; i++) bias[row][i] += (std::exp2(lns[i]) / exact - 1) / TRIALS;
            for (int i = 0; i < 2; i++) bias[row][5 + i] += (flt[i] / exact - 1) / TRIALS;
            row++;
        }
    }
}

int main() {
    if (!rounding_ok()) {
        std::fprintf(stderr, "round_fraction does not round to nearest even\n");
        return 1;
    }
    for (int squares = 0; squares < 2; squares++) {
        std::vector<table> part(THREADS, table(13));
        std::vector<std::thread> pool;
        for (int t = 0; t < THREADS; t++) {
            pool.emplace_back([&, t] {
                std::mt19937_64 g(1000 * squares + t);
                for (int i = 0; i < TRIALS / THREADS; i++) trial(squares, g, part[t]);
            });
        }
        for (auto & t : pool) t.join();
        for (int r = 0; r < 13; r++) {
            for (int i = 0; i < ROWS; i++) {
                double b = 0;
                for (const table & p : part) b += p[r][i];
                std::printf("{\"dist\":\"%s\",\"format\":\"%s\",\"F\":%d,\"K\":%d,\"bias\":%.6g}\n", squares ? "squares" : "positive",
                            i < 5 ? "lns" : "float", i < 5 ? LNS_F[i] : FLOAT_F[i - 5], 16 << r, b);
            }
        }
    }
    return 0;
}
