#pragma once
#include "draws.hpp"
#include <cstdint>
#include <array>
#include <algorithm>
#include <random>
#include <cmath>
#include <stdexcept>
#include <string>
#include <numeric>
using namespace std;
template <int D> using V = array<double, D>;
template <size_t D> inline double ip(const array<double, D> &a, const array<double, D> &b) {
    double v = 0;
#ifdef __clang__
#pragma clang loop vectorize(enable)
#endif
    for (size_t i = 0; i < D; i++)
        v += a[i] * b[i];
    return v;
}
struct Job {
    string name;
    int k = 0, wh = 0;
    double eta = 0, beta = 0, p = 0, det = 0;
};
// Temporally local calibration, no access to regime, simulator gains or future controls.
template <int D> struct InputFilter {
    bool on;
    double c[4]{};
    int age = 0;
    double scale = 1, ss = 1;
    InputFilter(bool enabled) : on(enabled) {}
    V<D> apply(const double *x) const {
        V<D> a;
        if (on) {
            for (int i = 0; i < 4; i++)
                a[i] = scale * (x[i] + c[0] * x[(i + D - 1) % D] + c[1] * x[(i + D - 2) % D] +
                                c[2] * x[(i + D - 3) % D] + c[3] * x[(i + D - 4) % D]);
            for (int i = 4; i < D; i++)
                a[i] = scale * (x[i] + c[0] * x[i - 1] + c[1] * x[i - 2] + c[2] * x[i - 3] +
                                c[3] * x[i - 4]);
        } else
            copy_n(x, D, a.data());
        return a;
    }
    void observe(const double *x, const V<D> &q) {
        if (!on || age >= 1500)
            return;
        double rate = .12 / ((1. + age * .008) * D * scale);
        for (int k = 1; k <= 4; k++) {
            double g = 0;
            for (int j = k; j < D; j++)
                g += q[j] * x[j - k];
            for (int j = 0; j < k; j++)
                g += q[j] * x[j - k + D];
            c[k - 1] = clamp(c[k - 1] - rate * g, -1., 1.);
        }
        ss += .015 * (ip(q, q) / (D * scale * scale) - ss);
        scale = 1. / sqrt(.01 + ss);
        age++;
    }
};
struct Alarm {
    double fast = .1, slow = .1;
    int age = 0, events = 0;
    bool fire(double err, double h) {
        double e = err * err;
        fast += .12 * (e - fast);
        slow += .004 * (e - slow);
        if (++age > 180 && h > 0 && fast > h * slow + .0001) {
            age = 0;
            slow = fast;
            events++;
            return true;
        }
        return false;
    }
};
inline double cliprho(double x) { return clamp(x, -.995, .995); }
