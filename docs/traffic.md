# Studies 10 and 11 · What made the traffic forecast faster?

One network call produced 25,800 predictions. The gated multiscale implementation took **0.2903 ms** at the median versus **4.1844 ms** for matched PatchTST. Yet the same forecaster with its online correction disabled made smaller errors. That observation changes what we would carry into a new domain.

## Three different checks

Run these commands from the repository root with Python 3.10 or later. They work offline with the standard library.

```sh
python3 experiments/traffic/run.py
python3 experiments/traffic/memory.py
```

- [Recompute accuracy and decisions](../experiments/traffic/run.py) from absolute error sums and valid counts by station, horizon and seed. The same script checks the earlier Study 10 comparisons using horizon means.
- [Recompute median latency](../evidence/traffic/) from the individual call durations. The output shows original and revised memory layouts separately.
- [Test the filter recurrence](../experiments/traffic/memory.py) on a generated signal against a direct window calculation. This independent CPU implementation checks the feature calculation. It has no fitted decoder.

These checks do not refit the networks, validate original predictions against raw labels, or time a new GPU. The reported training and timing comparisons apply to the implementations and hardware used in the studies.

## The common forecasting problem

We used [LargeST](https://github.com/liuxu77/LargeST) traffic flow for 8,600 California stations. Each origin predicts flow 15, 30 and 60 minutes ahead. Training ended in September 2019. October and November determined the learning rates. December supplied a reference period. January through June 2020 supplied the comparison period. Study 11 reused this period after Study 10. Its results describe engineering performance on a known workload.

A five-minute reading is usable if it is finite and positive. A zero can represent genuine low traffic, so this convention affects interpretation. Missing inputs use the latest valid past reading or zero if none exists. Missing targets do not enter the score. Omitting the last 12 origins keeps the 60-minute labels in bounds. That leaves 52,404 forecast origins, 8,549 stations with valid targets and 1,326,744,085 valid values per seed across all horizons.

## Study 10 · A repair solved a numerical problem

The compact PatchTST model had the lowest validation error among the neural references. Each training run used 1,024 optimizer steps. Adding a delayed correction to PatchTST **increased** January-June mean absolute error (MAE) by 5.46%. The direct float32 recursive least-squares (RLS) readout failed in training when its inverse covariance lost positive definiteness. It has no primary score.

A separate diagnostic stored a square-root factor instead. That version finished, but the other results were already known when we chose the repair. [The four horizon summaries](../evidence/traffic/study10.csv) let readers reconstruct the comparison. The table rounds only after averaging the three horizon MAEs.

| Forecast | 15 min | 30 min | 60 min | Mean | Diagnostic median ms |
|---|---:|---:|---:|---:|---:|
| Compact PatchTST | 16.640 | 18.509 | 21.811 | 18.987 | 4.4575 |
| PatchTST with correction | 17.056 | 19.383 | 23.629 | 20.023 | — |
| Square-root RLS | 17.034 | 20.042 | 25.674 | 20.917 | 1.5434 |
| Same RLS, frozen | 18.962 | 22.815 | 29.848 | 23.875 | 1.0679 |

Online RLS improved on its frozen control while still trailing PatchTST by 10.17%. The 2.89× latency ratio uses a fresh timing of the first PatchTST seed in the diagnostic session. PatchTST scores average the three original seeds. Study 11 changed the inputs and fit budget, so a direct comparison across the two studies would mix effects.

## Study 11 · Isolate the correction

The candidate keeps two windows, the latest 120 five-minute readings and 168 completed two-hour averages. Fixed decaying and oscillating filters turn them into 26 coordinates. A shared decoder takes those coordinates, the 12 most recent observations and two clock features. The gated output adds a bounded station-level correction learned from matured 15-minute errors. It applies the full correction at 15 minutes, half at 30 and none at 60. The frozen output uses the same fitted decoder with that correction disabled.

For a mode with multiplier `a`, scale `b` and window length `L`, the streaming rule is

```text
z[t] = a * z[t-1] + b * x[t] - b * a^L * x[t-L]
```

The last term removes the expired contribution. The [filter test](../experiments/traffic/memory.py) compares the recurrence to direct weighted sums over a daily cycle, a step and a pulse. It checks both banks immediately before, at and after each two-hour boundary. The 2,040 checks over 8,160 ticks use double precision with an absolute tolerance of 1e-11. The original model used float32.

**Matched comparison.** The two references see the same multiscale history and phase. All use one epoch of 40,124,578 group windows, 313,474 updates and three seeds (111101, 111102, 111103). The selected learning rates were 0.003 for the candidate and matched PatchTST, and 0.001 for matched DLinear. Fit time averages the three selected runs and excludes compilation and rate search. These are separate forecasts per seed, with no ensembling.

| Implementation | MAE | Median call (ms) | Mean fit (s) | Persistent bytes |
|---|---:|---:|---:|---:|
| Frozen multiscale | **16.7173** | Untimed | Shared | Unmeasured |
| Gated multiscale | 16.7554 | **0.2903** | 151.03 | 17,310,720 |
| Matched PatchTST | 16.9093 | 4.1844 | 796.35 | 10,146,816 |
| Matched DLinear | 18.8967 | 0.8777 | **108.61** | **10,128,896** |

**Latency.** The gated implementation used fused CUDA operations and the two references used JAX on one NVIDIA Tesla T4. Each timed call includes input and mask transfer, state updates, the forecast, output transfer and synchronization. Each seed contributes the first seven days of each month, 12,096 calls. Pool all 36,288 calls per implementation before taking the median. Dividing 4.184419 by 0.2902925 gives **14.41×**. The different implementations, kernel fusion and hardware all affect this comparison.

**Accuracy.** For each seed and horizon, divide each station’s summed absolute error by its valid count. Drop stations with zero valid targets. Average station MAEs equally, then average the three horizons and three seeds equally. Pooling all errors before dividing would overweight stations with more readings. The gated model lowered mean error 0.91% versus matched PatchTST but won on just 4,261 of 8,549 eligible stations. Its correction raised MAE 0.228% versus the frozen version and helped only 964 stations. At 60 minutes the two branches agree by construction.

### The original decision

| Predetermined check | Observation | Decision |
|---|---|---|
| Gated MAE at most 18.600 | 16.7554 | Pass |
| Median call at most 1 ms | 0.2903 ms | Pass |
| Fit time at most 1.5 times matched PatchTST | 0.190 times | Pass |
| State at most 12,000,000 bytes | 17,310,720 bytes | Fail |
| Correction lowers overall MAE | Error rose 0.228% | Fail |
| Correction improves March, April and the combined period | Error rose in all three | Fail |
| Regression at most 0.2% in January, February and the combined period | All three exceeded the limit | Fail |

The study also measured isolated peak allocations. The extracts focus on the binding limits above. The original joint claim failed. The allocator had rounded a large buffer up to 16 MiB. A separate serving replay split it into two allocations. Live device bytes plus host staging and the cursor allowance fell to 11,700,736 and median time was 0.313382 ms. The original audit found identical forecast digests for the three seeds. The package can check the revised times and sizes, but cannot independently recheck that identity without the forecast streams. The replay did not resolve the adaptation failure.

## Inspect the evidence

| File in [evidence/traffic](../evidence/traffic/) | Unit of observation |
|---|---|
| `absolute_errors.csv.gz` | 25,800 station-horizon rows with valid counts and 12 absolute error totals. The columns name the model and seed. Each total sums the recorded daily errors over January-June. Station indices have no location mapping here. |
| `calls.csv.gz` | 36,288 aligned seed-origin pairs, with full-call durations in integer nanoseconds for each of the three deployments and the separate replay. |
| [deployment.csv](../evidence/traffic/deployment.csv) | One row per deployment and seed. Sum device, host and cursor bytes, then take the maximum across seeds. The replay reuses existing fits. |
| [periods.csv](../evidence/traffic/periods.csv) | Per-seed scores for six predefined periods. Combined periods use pooled station totals within each period. |
| [study10.csv](../evidence/traffic/study10.csv) | Earlier per-horizon scores and the separate diagnostic timings. |

To inspect headers and one row without decompressing the files to disk, run

```sh
python3 -c 'import gzip; f = gzip.open("evidence/traffic/calls.csv.gz", "rt"); print(next(f), next(f))'
```

The station totals preserve the overall point estimates. Daily variation, original target values and model weights cannot be recovered from these totals. The reported block intervals in the short research summary require daily records beyond this extract.
