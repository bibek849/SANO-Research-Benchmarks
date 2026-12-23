// Study 07. Causal five-second prediction with one inverse shared across 16 sensors.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace std;

constexpr int n = 16, d = 48, delay = 5, history = 12, start = 4200, drop = 600;
using Reading = array<float, n>;
using Features = array<float, d>;
using Stream = vector<Reading>;
static_assert(sizeof(Reading) == 64 && numeric_limits<float>::is_iec559);
float bounded(float v) { return clamp(v, -12.f, 12.f); }

struct Ridge {
    float inv_gram[d][d]{}, weights[d][n]{};
    Features pending[delay]{};
    Reading past[history]{}, scale{}, inv{};
    int t = start;

    explicit Ridge(const Stream& data) {
        for (int i = 0; i < d; ++i) inv_gram[i][i] = 1.f;
        for (int j = 0; j < n; ++j) {
            double energy = 0;
            for (int s = drop + 1; s < start; ++s) {
                double delta = double(data.at(s)[j]) - data[s - 1][j];
                energy += delta * delta;
            }
            scale[j] = float(max(1.e-5, sqrt(energy / (start - drop - 1))));
            inv[j] = 1.f / scale[j];
        }
        for (int s = start - history; s < start; ++s) past[s % history] = data[s];
    }

    void features(const Reading& y, Features& x) const {
        const auto& y1 = past[(t - 1) % history];
        const auto& y2 = past[(t - 2) % history];
        const auto& y5 = past[(t - 5) % history];
        const auto& y11 = past[(t - 11) % history];
        for (int i = 0; i < n; ++i) {
            x[i] = bounded((y[i] - y1[i]) * inv[i]);
            x[n + i] = bounded((y1[i] - y2[i]) * inv[i]);
        }
        // Each sensor type has two neighboring replicas on each side.
        for (int g = 0; g < 4; ++g) {
            float v2 = 0, v5 = 0, fast = 0, lag = 0;
            for (int offset : {0, 1, 8, 9}) {
                int i = 2 * g + offset;
                v2 += bounded((y2[i] - y5[i]) * inv[i] * (1.f / 3));
                v5 += bounded((y5[i] - y11[i]) * inv[i] * (1.f / 6));
                fast += x[i];
                lag += x[n + i];
            }
            x[32 + g] = .25f * v2;
            x[36 + g] = .25f * v5;
            x[40 + g] = .25f * abs(fast);
            x[44 + g] = .25f * (abs(fast) - abs(lag));
        }
    }

    Reading estimate(const Features& x) const {
        Reading pred{};
        for (int i = 0; i < d; ++i)
            for (int j = 0; j < n; ++j) pred[j] += x[i] * weights[i][j];
        return pred;
    }

    void learn(const Features& x, const Reading& y) {
        Features u{};
        for (int i = 0; i < d; ++i)
            for (int k = 0; k < d; ++k) u[k] += inv_gram[i][k] * x[i];
        float denom = 1.f;
        for (int i = 0; i < d; ++i) denom += x[i] * u[i];
        if (!isfinite(denom) || denom <= .5f) throw runtime_error("unstable covariance");
        const auto& prev = past[(t - delay) % history];
        auto err = estimate(x);
        for (int j = 0; j < n; ++j)
            err[j] = bounded((y[j] - prev[j]) * inv[j] / delay) - err[j];
        float r = 1.f / denom;
        for (int i = 0; i < d; ++i) {
            float gain = u[i] * r;
            for (int j = 0; j < n; ++j) weights[i][j] += gain * err[j];
            for (int k = 0; k < d; ++k) inv_gram[i][k] -= (u[i] * u[k]) * r;
        }
    }

    Reading step(const Reading& y) {
        Features& x = pending[t % delay];
        if (t >= start + delay) learn(x, y);  // Only this old origin has just matured.
        features(y, x);
        auto p = estimate(x);
        for (int j = 0; j < n; ++j) p[j] = y[j] + delay * scale[j] * bounded(p[j]);
        past[t % history] = y;
        ++t;
        return p;
    }
};

// Check the recursive solution against the accumulated ridge normal equations.
// A changed suffix and a truncated stream must produce identical prefix predictions.
double check(const Stream& data) {
    constexpr int cut = start + 1117;
    Stream prefix(data.begin(), data.begin() + cut), changed = data;
    for (int i = 0; i < int(data.size()); ++i)
        if (i < drop || i >= cut) changed[i].fill(-12345.f);
    Ridge a(data), b(changed), c(prefix);
    double gram[d][d]{}, rhs[d][n]{};
    for (int i = 0; i < d; ++i) gram[i][i] = 1;
    for (int t = start; t < cut; ++t) {
        if (t >= start + delay) {
            const auto& x = a.pending[t % delay];
            for (int i = 0; i < d; ++i) {
                for (int k = 0; k < d; ++k) gram[i][k] += double(x[i]) * x[k];
                for (int j = 0; j < n; ++j)
                    rhs[i][j] += double(x[i]) * bounded(
                        (data[t][j] - data[t - delay][j]) * a.inv[j] / delay);
            }
        }
        auto p = a.step(data[t]);
        if (p != b.step(changed[t]) || p != c.step(prefix[t]))
            throw runtime_error("prefix changed");
        if (t < start + delay && p != data[t]) throw runtime_error("premature update");
    }
    double ss = 0, ref = 0;
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < n; ++j) {
            double r = -rhs[i][j];
            ref += rhs[i][j] * rhs[i][j];
            for (int k = 0; k < d; ++k) r += gram[i][k] * a.weights[k][j];
            ss += r * r;
        }
    if (!(ss < 1.e-6 * ref)) throw runtime_error("normal equations disagreement");
    return sqrt(ss / ref);
}

int main() try {
    uint16_t one = 1;
    if (*reinterpret_cast<unsigned char*>(&one) != 1) throw runtime_error("requires little endian");
    Stream data;
    Reading y;
    while (cin.read(reinterpret_cast<char*>(y.data()), sizeof(y))) {
        for (float v : y) if (!isfinite(v)) throw runtime_error("nonfinite reading");
        data.push_back(y);
    }
    if (!cin.eof() || cin.gcount() || data.size() < 6100) throw runtime_error("invalid input");
    double residual = check(data);
    Ridge model(data);
    double se[n]{}, base[n]{};
    const int first = int(data.size()) * 7 / 10;
    for (int t = start; t < int(data.size()) - delay; ++t) {
        auto p = model.step(data[t]);
        if (t < first) continue;
        for (int j = 0; j < n; ++j) {
            const double target = data[t + delay][j];
            const double err = target - p[j], delta = target - data[t][j];
            se[j] += err * err;
            base[j] += delta * delta;
        }
    }
    cout << setprecision(12) << residual;
    for (int j = 0; j < n; ++j) {
        if (!(base[j] > 0) || !isfinite(se[j])) throw runtime_error("invalid score");
        cout << ' ' << sqrt(se[j] / base[j]);
    }
    cout << '\n';
} catch (const exception& e) {
    cerr << e.what() << '\n';
    return 1;
}
