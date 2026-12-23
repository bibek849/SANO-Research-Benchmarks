#pragma once
#include "draws.hpp"
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>
#include <numeric>
#include "blind.hpp"
using namespace std;
constexpr int origin[] = {-512, -256, -128, 0, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
constexpr int H = 100;
struct Stream {
    int d, change, T;
    vector<double> x, y;
    double r0 = 0, r1 = 0, g0 = 0, g1 = 0;
    Stream(int env, int seed) : d(64) {
        mt19937_64 t(235123ULL * seed + 31 * env + 179);
        UniformDraw u;
        NormalDraw n;
        change = 5000 + int(u(t) * 1001);
        T = change + 4096 + H;
        x.resize(T * d);
        y.resize(T + 1);
        if (env == 3) {
            blind::generate(seed, d, T, change, x.data(), y.data());
            return;
        }
        if (env != 0)
            throw logic_error("bad environment");
        // Gaussian projection vectors sampled independently and normalized.
        // Keep all ten draws to preserve the original random stream.
        vector<vector<double>> A(10, vector<double>(d));
        for (auto &v : A) {
            double s = 0;
            for (auto &e : v) {
                e = n(t);
                s += e * e;
            }
            for (auto &e : v)
                e /= sqrt(s);
        }
        double corr = .18 + .49 * u(t), mix = .15 + .52 * u(t);
        r0 = .44 + .49 * u(t);
        r1 = .44 + .49 * u(t);
        g0 = .14 + .37 * u(t);
        g1 = .14 + .37 * u(t);
        double amp = .55 + .5 * u(t), beta = .45 + .42 * u(t), a = .52 + .65 * u(t),
               b = .35 + .4 * u(t);
        vector<double> z(d);
        for (int k = 0; k < T; k++) {
            bool after = k >= change;
            for (auto &v : z)
                v = corr * v + sqrt(1. - corr * corr) * n(t);
            for (int i = 0; i < d; i++)
                x[k * d + i] = (z[i] + mix * z[(i + d - 1) % d]) / sqrt(1. + mix * mix);
            auto p = [&](int i) {
                return inner_product(A[i].begin(), A[i].end(), z.begin(), 0.);
            };
            constexpr int j = 0;
            double f;
            if (!after) {
                f = tanh(amp * p(0) + beta * p(1) * p(2) + .5 * sin(a * p(3)) + .27 * p(4));
            } else {
                constexpr int newdir = 5;
                f = tanh(-b * p(j) + a * tanh(p(j + 1)) * p(j + 2) + .42 * sin(p(j + 3)) +
                         .45 * p(newdir));
            }
            y[k + 1] = (after ? r1 : r0) * y[k] + (after ? g1 : g0) * f + .016 * n(t);
        }
    }
    const double *row(int i) const { return x.data() + d * i; }
};
