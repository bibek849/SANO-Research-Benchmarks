#pragma once
#include <cmath>
#include <random>

// Specify the transformation as well as the engine. A library may return
// the second coordinate first, changing every downstream training example.
struct UniformDraw {
    double operator()(std::mt19937_64& engine) const {
        return static_cast<double>(engine()) * 0x1p-64;
    }
};

struct NormalDraw {
    bool cached = false;
    double spare = 0;
    double operator()(std::mt19937_64& engine) {
        if (cached) {
            cached = false;
            return spare;
        }
        UniformDraw unit;
        double x, y, r2;
        do {
            x = 2 * unit(engine) - 1;
            y = 2 * unit(engine) - 1;
            r2 = x * x + y * y;
        } while (r2 == 0 || r2 > 1);
        const double scale = std::sqrt(-2 * std::log(r2) / r2);
        spare = y * scale;
        cached = true;
        return x * scale;
    }
};
