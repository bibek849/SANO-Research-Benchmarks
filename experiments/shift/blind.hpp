#pragma once

// Independent Study 04 challenge. Only X and Y are observations. Hidden
// geometry and coefficients are sampled afresh per seed. X has no switch cue.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace blind {
namespace detail {
struct Random {
    std::mt19937_64 gen;
    explicit Random(std::uint64_t seed) : gen(seed) {}
    double unit() { return static_cast<double>(gen() >> 11) * 0x1p-53; }
    double between(double l, double h) { return l + (h - l) * unit(); }
    // Normalise independent Box-Muller draws to make isotropic innovations.
    void gaussian(double *x, int d) {
        for (int i = 0; i < d; i += 2) {
            const double r = std::sqrt(-2.0 * std::log(1.0 - unit()));
            const double a = 6.2831853071795864769 * unit();
            x[i] = r * std::cos(a);
            if (i + 1 < d)
                x[i + 1] = r * std::sin(a);
        }
    }
};
inline double inner(const double *a, const double *b, int d) {
    double v = 0;
    for (int j = 0; j < d; ++j)
        v += a[j] * b[j];
    return v;
}
inline void normalize(double *x, int d, double norm) {
    double s = inner(x, x, d);
    if (!(s > 1e-24))
        throw std::runtime_error("degenerate random draw");
    double g = norm / std::sqrt(s);
    for (int j = 0; j < d; ++j)
        x[j] *= g;
}
struct Law {
    double rho, gain, feedback, threshold;
    explicit Law(Random &r)
        : rho(r.between(.67, .90)), gain(r.between(.18, .43)), feedback(r.between(.12, .32)),
          threshold(r.between(.10, .45)) {}
};
} // namespace detail

// Call with X allocated for T*D doubles, Y for T+1. Transition shift
// is the first transition under the new law. D=64 for the blind comparison.
inline void generate(int seed, int D, int T, int shift, double *X, double *Y) {
    if (!X || !Y || D < 4 || T < 1 || shift < 0 || shift > T)
        throw std::invalid_argument("bad blind episode arguments");
    using namespace detail;
    const auto stream_seed = static_cast<std::uint64_t>(static_cast<std::uint32_t>(seed));
    Random law(0x8de7262432b80711ULL ^ stream_seed),
        inputs(0x16530b75a23f403aULL ^ stream_seed),
        noise(0xc6a8542e4aa9669bULL ^ stream_seed);
    std::array<std::vector<double>, 4> frame;
    for (int i = 0; i < 4; ++i) {
        auto &v = frame[i];
        v.resize(D);
        law.gaussian(v.data(), D);
        for (int it = 0; it < 2; ++it)
            for (int j = 0; j < i; ++j) {
                const double p = inner(v.data(), frame[j].data(), D);
                for (int k = 0; k < D; ++k)
                    v[k] -= p * frame[j][k];
            }
        normalize(v.data(), D, 1.0);
    }
    const Law pre(law), post(law);
    const double alpha = law.between(.32, .56);
    const double inc = std::sqrt((1 - alpha * alpha) * D);
    const double angle = law.between(1.18, 1.96);
    const double old = std::cos(angle), fresh = std::sin(angle);
    const double gate = law.between(.45, .72) * (law.unit() < .5 ? -1. : 1.);
    const double amplitude = law.between(.49, .76);
    std::vector<double> x(D, 0.), v(D);
    Y[0] = 0.;
    for (int t = -64; t < T; ++t) {
        inputs.gaussian(v.data(), D);
        normalize(v.data(), D, inc);
        for (int k = 0; k < D; ++k)
            x[k] = alpha * x[k] + v[k];
        if (t < 0)
            continue;
        std::copy(x.begin(), x.end(), X + static_cast<std::size_t>(t) * D);
        const bool changed = t >= shift;
        const Law &p = changed ? post : pre;
        auto read = [&](int i) { return inner(x.data(), frame[i].data(), D); };
        const double a = read(0), c = read(2);
        const double b = changed ? old * read(1) + fresh * read(3) : read(1);
        const double dead = std::copysign(std::max(0., std::abs(a) - p.threshold), a);
        const double primary = std::tanh(1.25 * dead);
        const double secondary = amplitude * std::tanh(1.15 * b);
        const double valve = gate * std::tanh(.95 * c);
        // The valve moves from the primary branch to the secondary branch.
        const double u = primary + secondary + valve * (changed ? secondary : primary);
        Y[t + 1] = p.rho * Y[t] + p.gain * std::tanh(u - p.feedback * std::tanh(Y[t])) +
                   noise.between(-.022, .022);
    }
}
} // namespace blind
