// Locked Study 04 forecasts. No tuning or time measurements.
#include "adam.hpp"
#include "local.hpp"
#include "stream.hpp"

#include <iomanip>
#include <iostream>

struct Error {
    double squared = 0.0;
    double energy = 0.0;
    double normalized() const {
        if (!isfinite(squared) || !isfinite(energy) || energy <= 0.0)
            throw runtime_error("invalid rollout");
        return sqrt(squared / energy);
    }
};

// Start each rollout at the measured state. Only the prescribed controls
// and predicted state are fed back during the following 100 steps.
template <class Model> Error rollout(const Stream &stream, Model &model, int start) {
    double predicted = stream.y[start];
    Error score;
    for (int i = start; i < start + H; ++i) {
        predicted = model.predict(predicted, stream.row(i));
        const double actual = stream.y[i + 1];
        const double residual = predicted - actual;
        score.squared += residual * residual;
        score.energy += actual * actual;
    }
    return score;
}

template <class Model>
void assess(const Stream &stream, int seed, const char *arm, const Job &job) {
    Model model(job, 5636883ULL * seed + 213);
    Error early;
    cout << arm << ',' << seed << ',' << job.name;
    int t = 0;
    for (const int offset : origin) {
        const int start = stream.change + offset;
        while (t < start) {
            model.train(stream.y[t], stream.row(t), stream.y[t + 1]);
            ++t;
        }
        if (offset >= 16 && offset <= 512) {
            const Error score = rollout(stream, model, t);
            early.squared += score.squared;
            early.energy += score.energy;
        } else if (offset == 2048 || offset == 4096) {
            if (offset == 2048)
                cout << ',' << early.normalized();
            cout << ',' << rollout(stream, model, t).normalized();
        }
    }
    cout << '\n';
}

int main() {
    // Frozen configuration selected on separate development streams.
    const Job cell{"cell", 1, 1, 0.55, 1, -0.4, 4};
    const Job conditioned{"conditioned", 1, 1, 0.0025, 0, 26, 4};
    const Job raw{"adam", 2, 0, 0.0035, 0, 26, 4};
    cout << setprecision(17) << "system,seed,model,early,at2048,at4096\n";
    for (int env : {0, 3}) {
        const char *arm = env == 0 ? "structured" : "valve";
        for (int seed = 9200; seed <= 9327; ++seed) {
            const Stream stream(env, seed);
            assess<Cell<64, 1>>(stream, seed, arm, cell);
            assess<Adam<64, 1>>(stream, seed, arm, conditioned);
            assess<Adam<64, 2>>(stream, seed, arm, raw);
        }
    }
}
