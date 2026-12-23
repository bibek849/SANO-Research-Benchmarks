# Study 04 • A structured shift and a transfer failure

A predictor can recover quickly when some input directions survive a change. Does the same update work when an interaction moves between two branches of a nonlinear system? This replay includes both outcomes from the 64-channel experiments.

## Run offline

From the repository root, use Python 3.10+ and a C++17 compiler (Apple Clang, Clang or GCC). Python uses only its standard library. The compiler builds in a temporary directory. No files need to be downloaded.

```sh
python3 experiments/shift/run.py
python3 experiments/shift/run.py --strict --output new-episodes.csv
python3 experiments/shift/run.py --reference-only
```

The first command generates new streams, trains three models on each and compares all scores to [the archived reference](reference.csv). The second repeats the simulation, saves the fresh per-episode scores to a new file and returns a failing exit status on any absolute difference above `1e-10`. The third only summarizes the supplied CSV. Set `CXX` to a compiler executable if `c++` is unavailable.

The reference comes from an arm64 Mac with Apple Clang 21 and libc++. The [draw routines](draws.hpp) specify the conversion from the standard 64-bit Mersenne Twister to uniform and paired Gaussian draws. This preserves the order used in the original build across library implementations. Floating-point contraction, vectorization and math libraries can still change the learning trajectory. The default comparison prints any mismatch and both sets of means, leaving the exit status for execution and data validity errors. Use `--strict` for automated numerical checks on a matching toolchain. A mismatch warrants investigation, even if the rankings agree.

## What to check

In the CSV, `cell` is the local cell, `conditioned` is conditioned SwiGLU, and `adam` is raw SwiGLU. Each table entry is a mean of 128 episode scores. Lower is better. The last two columns count observations since the hidden switch.

| System | Model | Early | 2,048 | 4,096 |
| --- | --- | ---: | ---: | ---: |
| Structured | Local cell | 0.930537 | 0.263462 | 0.243878 |
| Structured | Conditioned SwiGLU | 1.007807 | 0.313165 | 0.290909 |
| Structured | Raw SwiGLU | 1.013978 | 0.394150 | 0.327483 |
| Valve | Local cell | 0.649246 | 0.304635 | 0.275333 |
| Valve | Conditioned SwiGLU | 0.642009 | 0.274471 | 0.242309 |
| Valve | Raw SwiGLU | 0.661537 | 0.280495 | 0.255431 |

At 2,048 observations the cell reduced mean error **15.87%** relative to the conditioned baseline on the structured shift, winning 100 of 128 episodes. On the valve challenge it **increased error 10.99%** and won only 24. Gains use `100 × (1 − mean(cell) / mean(conditioned))` on unrounded scores. The original valve test used settings chosen before inspection of that system. This reproduction uses the disclosed generator and the original seeds.

## Protocol

1. [Generate 64 controls](stream.hpp) and a scalar state. The structured system keeps four of five latent directions. The [valve system](blind.hpp) changes which branch an interaction modulates. The switch occurs after 5,000 to 6,000 observed transitions. Only the evaluator sees the switch time.
2. Within each system, use each seed from 9200 through 9327 once. The models share each stream. Each initializes from `5636883 × seed + 213`. The [driver](replay.cpp) embeds the frozen settings originally selected on development seeds 8000 through 8007.
3. Fit the [local cell](local.hpp) and the [two SwiGLU baselines](adam.hpp) sequentially. The cell and the one-branch conditioned baseline share a [spatial filter](shared.hpp) estimated over the first 1,500 controls. The raw baseline has two branches and no filter. Both baselines use Adam. The cell rescales each update using input energy and the sensitivity of the interaction. Each model sees only the current measured state, control and then the next measured state.
4. At each forecast origin, start from the current state and make 100 predictions with weights held fixed, using prescribed future controls and feeding the predicted state back. Resume training on observations. Early scores pool the six origins at 16, 32, 64, 128, 256 and 512 observations after the change. The two later origins each have one rollout.
5. For each episode and window, compute `sqrt(sum((forecast − observation)²) / sum(observation²))` across the included leads. Average the resulting scores across episodes, giving each episode equal weight.

The reference CSV contains only system name, seed, model and the three error columns from the original accuracy records. The simulator never reads that file. The replay omits timing, hyperparameter searches, diagnostic model variants, other environments and the separate delay study. These synthetic systems supply known future controls. They provide no evidence of financial forecasting performance.
