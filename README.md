# SANO Research Benchmarks

**When does a streaming forecaster benefit from changing its prediction?** Across twelve studies, the answer depended on what had changed, how soon feedback arrived and which simpler model served as the comparison.

[Read the five-page research summary](docs/SANO-Research-Summary.pdf) · [Run the experiments](#run-the-experiments) · [Inspect the evidence](#evidence-by-study)

On a traffic network with 8,600 stations, the gated implementation made a full forecast in **0.2903 ms** at the median, versus **4.1844 ms** for matched PatchTST. Yet the online correction increased error by **0.228%** over the frozen predictor. Those findings point to different engineering decisions. Keep the efficient history calculation and reconsider when to apply feedback.

The package covers controlled simulations, physical sensors, traffic and three time-series datasets. The proposal for a simulated financial data marketplace appears on page 5 of the summary. **No study here tests trading performance or handles money.**

## Run the experiments

### 1. Check the recorded results offline

Use Python 3.10 or later from the repository root. No package installation, API credentials, network or GPU access is required.

```sh
python3 verify.py
```

This checks [22 evidence files](SHA256SUMS), reconstructs selected scores and rankings, and compares streaming filters with a direct calculation. The last lines identify which model replays ran. A successful check means the reproduced numbers agree with the records. Several original experiments **failed their research criteria**.

### 2. Run the models

With a C++17 compiler available as `c++`, run

```sh
python3 verify.py --replay --bootstrap
```

This adds the [Study 04 simulations](experiments/shift/README.md), a [Study 07 synthetic sensor check](experiments/sensors/README.md) and paired resampling for two controlled comparisons. The C++ programs build in temporary directories. The strict replay checks 2,304 episode scores at an absolute tolerance of 1e-10. Development checks used Apple Clang 21 on arm64 macOS. Other toolchains may differ. If that happens, use `python3 experiments/shift/run.py` to see the new and archived scores side by side.

### 3. Reproduce the physical sensor result

Obtain the original [UCI 322 ZIP](https://doi.org/10.24432/C5WP4C) and keep it outside this directory. Supply the actual path to the ZIP. The reader checks the archive digest, reconstructs the one-second bins and compares all 32 channel scores to the evidence.

```sh
python3 experiments/sensors/run.py --zip "/path/to/gas+sensor+array+under+dynamic+gas+mixtures.zip"
```

Expect **0.348050282** mean relative root mean squared error (RMSE) over two recordings, versus 1.0 for repeating the current reading. The model learns only when earlier labels mature. This command reruns ridge regression and persistence. The neural comparisons use archived measurements.

For one combined verification, add `--uci-zip PATH` to the command in step 2. Set `CXX` to a compiler executable if needed. Run the [test suite](tests/test_verification.py) with `python3 -B -m unittest discover -s tests -v`.

## Evidence by study

| Studies | Question and finding | What runs here |
|---|---|---|
| [01–03 · Input structure](docs/controlled.md) | A two-product learner cut error by 16.19% on nonlinear physics. Dense interactions defeated an earlier version. | Study 01 is descriptive. Check a bound in 02 and recompute paired results in 03. |
| [04 · A hidden change](experiments/shift/README.md) | Error fell 15.87% against conditioned SwiGLU on one system and rose 10.99% on a valve system. | Generate both systems and fit three models on 128 matched seeds each. |
| [05–06 · Recovery and delays](docs/controlled.md) | A revised learning rate halved late error against its predecessor. Adam still won. | Recompute paired effects, delay discovery and recorded timing comparisons. |
| [07–09 · Sensor transfer](docs/sensors.md) | Ridge beat the GRU on 31 of 32 original comparisons. The GRU won 140 of 140 on ten further days of a second device. | Rerun the original ridge model with UCI 322. Recalculate both rankings from recorded errors. |
| [10 · An accuracy limit](docs/sensors.md) | A compact model cleared its cost limits but missed both sensor accuracy targets. | Reconstruct selection, error and cost checks. |
| [10–11 · Network forecasts](docs/traffic.md) | The fastest timed implementation lost to its own frozen forecast on accuracy. | Audit station errors, individual calls and memory. Test temporal filters on generated data. |
| [12 · Historical retrieval](docs/history.md) | Cross-channel agreement helped on electricity but raised weather error. | Check 48 final fits, compare against 181 earlier designs and rebuild paired intervals. The final fifth remains untested. |

## How to read the results

**Replays** produce new predictions with fixed settings. They do not repeat broad searches for model settings. **Evidence checks** compute results from the included measurements. They cannot establish original collection conditions, reproduce hardware performance on a different computer or validate every raw prediction. **Reported findings** give context when the corresponding code or inputs are outside this package.

The [verification guide](docs/verification.md) describes the scope of each command, numerical tolerances and provenance. The source studies used different tasks and denominators. A smaller score in one study says nothing about relative skill on another.
