#pragma once
#include "shared.hpp"
// Fixed-size, fused prediction/update, no repeated detector forward pass.
// Learn both recurrent decay and outer scale with Adam or faster Adam globals.
template <int D, int K> struct Adam {
    static constexpr int P = (2 * K + 1) * D + 2 * K + 3;
    using W = array<double, P>;
    W w{}, m{}, v{};
    Job hp;
    InputFilter<D> filter;
    Alarm alarm;
    double b1t = 1, b2t = 1;
    int cool = 0;
    Adam(Job j, uint64_t seed) : hp(j), filter(j.wh) {
        cool = int(hp.p / 10);
        hp.p -= 10. * cool;
        mt19937_64 r(seed);
        NormalDraw n;
        for (int i = D; i < (2 * K + 1) * D; i++)
            w[i] = .45 * n(r) / sqrt(D);
        w[P - 1] = .5;
    }
    double rho() const { return w[P - 2]; }
    double gain() const { return w[P - 1]; }
    template <bool grad> double forward(double y, const V<D> &x, W *g = nullptr) const {
        constexpr int o = (1 + 2 * K) * D;
        double z = w[o];
#ifdef __clang__
#pragma clang loop vectorize(enable)
#endif
        for (int i = 0; i < D; i++)
            z += w[i] * x[i];
        double da[K], db[K];
        for (int k = 0; k < K; k++) {
            int s = D * (1 + 2 * k);
            double a = w[o + 1 + 2 * k], b = w[o + 2 + 2 * k];
#ifdef __clang__
#pragma clang loop vectorize(enable)
#endif
            for (int i = 0; i < D; i++) {
                a += w[s + i] * x[i];
                b += w[s + D + i] * x[i];
            }
            double l = 1. / (1. + exp(-a)), h = l * a;
            z += h * b;
            if constexpr (grad) {
                da[k] = b * (l + h * (1 - l));
                db[k] = h;
            }
        }
        double f = tanh(z);
        if constexpr (grad) {
            double u = gain() * (1 - f * f);
            for (int i = 0; i < D; i++) {
                (*g)[i] = u * x[i];
            }
            (*g)[o] = u;
            for (int k = 0; k < K; k++) {
                int s = D * (1 + 2 * k);
                double a = da[k] * u, b = db[k] * u;
                for (int i = 0; i < D; i++) {
                    (*g)[s + i] = a * x[i];
                    (*g)[s + D + i] = b * x[i];
                }
                (*g)[o + 1 + 2 * k] = a;
                (*g)[o + 2 + 2 * k] = b;
            }
            (*g)[P - 2] = y;
            (*g)[P - 1] = f;
        }
        return rho() * y + gain() * f;
    }
    double predict(double y, const double *x) const {
        return forward<false>(y, filter.apply(x));
    }
    void train(double y, const double *raw, double next) {
        auto x = filter.apply(raw);
        filter.observe(raw, x);
        W g;
        double e = next - forward<true>(y, x, &g);
        if (alarm.fire(e, hp.det)) {
            // Partial reset retains learned basis and halves the linear skip.
            m.fill(0.);
            v.fill(0.);
            b1t = b2t = 1;
            for (int i = 0; i < D; i++)
                w[i] *= .5;
            e = next - forward<true>(y, x, &g);
        }
        double b1 = hp.beta, b2 = .985;
        b1t *= b1;
        b2t *= b2;
        double rate = hp.eta / (1 - b1t), fix = 1. / (1 - b2t);
        if (cool > 0 && alarm.age > 420)
            rate *= cool == 1 ? .52 : .25;
        e = clamp(e, -3., 3.);
        auto up = [&](int i, double lr) {
            double a = e * g[i];
            m[i] = b1 * m[i] + (1 - b1) * a;
            v[i] = b2 * v[i] + (1 - b2) * a * a;
            w[i] = clamp(w[i] + lr * m[i] / (sqrt(fix * v[i]) + 1.e-8), -6., 6.);
        };
        for (int i = 0; i < P - 2; i++)
            up(i, rate);
        up(P - 2, rate * hp.p);
        up(P - 1, rate * hp.p);
        w[P - 2] = cliprho(w[P - 2]);
        w[P - 1] = clamp(w[P - 1], .01, 3.);
    }
};
