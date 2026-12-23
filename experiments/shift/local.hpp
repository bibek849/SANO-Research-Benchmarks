#pragma once
#include "shared.hpp"
// Branches see a saturating projection multiplied by a second projection.
// Model, calibration and drift statistics are carried across regime changes.
template <int D, int K> struct Cell {
    Job hp;
    InputFilter<D> filter;
    Alarm alarm;
    V<D> w{}, a[K]{}, b[K]{};
    double offset[K]{}, gain0 = .5, decay = 0, bias = 0, y2 = .1;
    bool one, linear, scalelock, nooffset;
    int cool = 0;
    bool rational = false;
    Cell(Job j, uint64_t seed)
        : hp(j), filter(j.wh), one(j.name == "shallow"), linear(j.name == "linear"),
          scalelock(j.name == "locked"), nooffset(j.name == "no_bias") {
        cool = int(j.eta / 10.);
        hp.eta -= 10. * cool;
        rational = j.p < 0;
        hp.p = abs(j.p);
        mt19937_64 r(seed);
        NormalDraw n;
        for (int k = 0; k < K; k++)
            for (int i = 0; i < D; i++) {
                a[k][i] = .34 * n(r) / sqrt(D);
                b[k][i] = .34 * n(r) / sqrt(D);
            }
    }
    double rho() const { return decay; }
    double gain() const { return gain0; }
    // Fast bounded dendritic response. Derivative = (1+t^2)^(-3/2).
    template <bool learn> double pass(const V<D> &x, double y, double z = 0) {
        double q = ip(w, x) + bias;
        double da[K], db[K], jac = hp.beta;
        if (!linear)
            for (int k = 0; k < K; k++) {
                double u = ip(a[k], x), v = ip(b[k], x) + offset[k];
                double s = one ? 1. : 1. / sqrt(1. + hp.p * u * u);
                double h = u * s;
                q += h * v;
                if constexpr (learn) {
                    da[k] = v * s * s * s;
                    db[k] = h;
                    jac += da[k] * da[k] + h * h;
                }
            }
        double t = clamp(q, -3., 3.);
        double f = rational ? t * (27. + t * t) / (27. + 9. * t * t) : tanh(q),
               pred = decay * y + gain0 * f;
        if constexpr (learn) {
            double e = clamp(z - pred, -4., 4.);
            bool shift = alarm.fire(e, hp.det);
            y2 += .025 * (y * y - y2);
            double eta = hp.eta;
            if (shift) {
                for (auto &v : w)
                    v *= .4;
                bias *= .4;
                // Recompute the score against the partially restored state once.
                return recalibrate(x, y, z);
            }
            if (alarm.age < 240)
                eta = min(1.05, 1.32 * eta);
            if (cool > 0 && alarm.age > 420)
                eta *= cool == 1 ? .52 : .25;
            calibrate(x, y, e, f, eta, jac, da, db);
        }
        return pred;
    }
    double recalibrate(const V<D> &x, double y, double z) {
        auto old = hp.det;
        hp.det = 0;
        double pred = pass<true>(x, y, z);
        hp.det = old;
        return pred;
    }
    void calibrate(const V<D> &x, double y, double e, double f, double eta, double jac,
                   const double *da, const double *db) {
        double err = clamp(e / gain0, -2., 2.);
        double step = eta * err / (1.5 + ip(x, x) * jac);
        double ls = step * hp.beta;
        for (int i = 0; i < D; i++)
            w[i] += ls * x[i];
        if (!nooffset)
            bias += ls;
        if (!linear)
            for (int k = 0; k < K; k++) {
                double l = step * da[k], r = step * db[k];
                for (int i = 0; i < D; i++) {
                    a[k][i] += l * x[i];
                    b[k][i] += r * x[i];
                }
                if (!nooffset)
                    offset[k] += r;
            }
        // Scalar gains have their own normalized steps. Clamp the recurrent coefficient.
        double rate = alarm.age < 240 ? .045 : .012;
        decay = cliprho(decay + rate * e * y / (.001 + y2 + .25 * y * y));
        if (!scalelock)
            gain0 = clamp(gain0 + rate * e * f, .03, 3.);
    }
    double predict(double y, const double *raw) { return pass<false>(filter.apply(raw), y); }
    void train(double y, const double *raw, double z) {
        auto x = filter.apply(raw);
        filter.observe(raw, x);
        pass<true>(x, y, z);
    }
};
