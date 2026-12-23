# Five seconds ahead on two sensor arrays

**Studies 07 to 10.** A compact linear forecaster beat a recurrent network on 31 of 32 comparisons on the first instrument. On the second, the network won all 140 comparisons across ten further days. The question then became whether a single fast model could work on both instruments.

## Audit the result

From the repository root, use Python 3.10 or later with its standard library.

```sh
python3 experiments/sensor_audit/run.py
```

The [audit](../experiments/sensor_audit/run.py) rebuilds the score tables, paired win counts, choice of model, timing summaries and final decision from [aggregated measurements](../evidence/sensors/). A successful check reports that Study 10 **missed** both accuracy targets. The [Study 07 replay](../experiments/sensors/README.md) provides a separate way to generate ridge forecasts. The audit itself runs offline, without fitting models or timing this computer.

## What counts as one prediction?

Each second, predict the mean sensor reading five one-second bins ahead. The targets are instrument readings. Gas concentrations and control schedules never enter the forecasts.

| Benchmark | Recordings | Scored channels | Forecast origins | Scalar forecasts per method |
| --- | --- | ---: | ---: | ---: |
| [UCI 322, Fonollosa](https://archive.ics.uci.edu/dataset/322/gas+sensor+array+under+dynamic+gas+mixtures) | CO and methane mixtures | 16 | 25,154 | 402,464 |
| [UCI 487, Burgués and Marco](https://archive.ics.uci.edu/dataset/487/gas+sensor+array+temperature+modulation) | Initial days 1 and 13 | 14 | 54,536 | 763,504 |
| UCI 487 | Confirmation days 2 and 4 through 12 | 14 | 272,680 | 3,817,520 |

UCI 487 uses a temperature-modulated instrument. Humidity and temperature fill its two additional input positions. The study excluded day 3 before forecasting because the clock jumped backward. It filled three missing seconds on day 10 using the preceding observation. Each recording starts from scratch. Transferring a method here means reusing its algorithm and settings with fresh state.

For a recording of length `N`, calibrate on zero-based bins 600 through 4,199. At time `t`, update with the observation that resolves the prediction issued at `t - 5`, then forecast `t + 5`. Let `F = floor(0.7 N)`. Validation uses origins from `floor(N / 2)` through `F - 6`. The last validation label therefore arrives before the first test forecast. Score origins `F` through `N - 6` inclusive. A streaming model may keep updating from matured labels.

**Scoring.** Persistence predicts the latest observed reading. For each sensor within each recording, divide the model's root mean squared error (RMSE) by persistence RMSE. With equal observation counts the ratio is `sqrt(model SSE / persistence SSE)`, where SSE is the sum of squared errors. Average ratios across sensors, then give recordings equal weight. Lower is better and persistence scores 1. Pooling raw errors first would give more influence to high-amplitude sensors.

## Study 07 · What made the original predictor efficient?

Shared recursive ridge regression used two recent changes per channel and 16 summary features. Its 16 prediction heads shared a single 48-by-48 inverse matrix. The comparison included a 20-unit gated recurrent unit (GRU) and a 64-state learner with two ways of tracking gradient scale.

| Method | Score | Wall µs per tick | Persistent bytes |
| --- | ---: | ---: | ---: |
| Shared ridge | 0.3481 | 0.421 | 14,148 |
| Tuned GRU | 0.4197 | 8.391 | 56,696 |
| Separately tuned Adam | 0.4294 | 7.514 | 48,896 |
| One moment per projection row | 0.4273 | 3.348 | 32,768 |
| Matched Adam | 0.4262 | 7.526 | 48,896 |

Ridge cut the mean score by **17.08%** versus the GRU and **18.95%** versus tuned Adam. Against each it won 31 of 32 sensor-recording comparisons. It used 94.98% less wall time than the GRU. The Study 07 timing statistic is the median across 11 full-stream passes on one CPU thread, including causal updates.

Sharing scale estimates across a projection row cut wall time by 55.52% relative to matched Adam with a 0.27% score penalty. The row variant missed the prespecified accuracy improvement against the tuned baselines. Its main evidence is for a cheaper update on this task.

## Studies 08 and 09 · Which choice survives a new instrument?

Study 08 took the original algorithms to a second apparatus. It also compared a blend of ridge, recent slopes and persistence with a cheaper policy that freezes ridge and falls back to persistence on channels where validation favors it. Study 09 repeated the first comparison and scored ten further days.

| Evaluation group | Ridge | Blend | Frozen with fallback | GRU |
| --- | ---: | ---: | ---: | ---: |
| Original two recordings | 0.3481 | **0.3299** | 0.3357 | 0.4197 |
| Second array, initial two days | 0.5260 | 0.5196 | 0.5328 | **0.2069** |
| Second array, ten further days | 0.5166 | 0.5103 | 0.5271 | **0.2237** |

The simple decision was to compare the blend and GRU **once per recording** using validation data. The choice agreed with the better of these two on every scored suffix. On the ten further days the GRU beat ordinary ridge for all 14 sensors each day. These 140 comparisons share days, an instrument and a fixed GRU initialization. They cannot establish a universal ranking or 140 independent replications.

## Study 10 · A fast model missed the stopping rule

One model combined 16 changing trend estimates, eight pairs of rotating features and a 64-feature recursive least-squares readout. Eight validation settings used CO, methane and days 1 and 13. For each setting, divide each instrument's mean validation score by its target, then minimize the larger ratio. Break ties by the sum and then by parameter order. Setting 2 won with minimum trend rate 0.04, rotation decay 0.99 and readout retention 0.9999. The scored suffixes had already been examined in Study 09.

| Measure | UCI 322 | UCI 487, ten days |
| --- | ---: | ---: |
| Selected SANO | 0.334929 | 0.225602 |
| Required maximum | 0.325000 | 0.220000 |
| Matched GRU | 0.419728 | 0.223672 |
| Constant trend rate | 0.328559 | 0.182389 |
| Remove rotations | 0.339030 | 0.435724 |
| Freeze the readout | 0.341744 | 0.255678 |
| Wall µs per tick, SANO / GRU | 0.773 / 8.424 | 0.773 / 8.381 |
| SANO share of GRU thread CPU time | 9.18% | 9.23% |

SANO used 22,484 bytes of persistent state against a 25,000-byte limit. It cleared the 2.5 µs wall limit and used under one-third of GRU wall and thread CPU time on each instrument. These are averages of per-recording medians over eleven shuffled passes after warm-up on one Apple M1 Pro thread. They exclude calibration, prefix fitting, scoring and I/O. They do not guarantee a per-tick deadline.

**Decision.** Neither mean met its target. The predeclared closure rule also required an unrounded score below the GRU on UCI 487 at the specified time ratios. SANO won 71 of 140 individual comparisons there but had a 0.001930 higher mean. The gas benchmark closed. The constant-rate control suggested that changing the trend rate hurt on this instrument. Its role was diagnostic and it still missed the UCI 322 limit.

## Evidence scope

Each CSV contains selected numerical columns from an individual study. No raw sensor traces or model weights are required for these checks.

| File in [evidence/sensors](../evidence/sensors/) | Contribution |
| --- | --- |
| `s07_rmse.csv`, `s07_cost.csv` | Full-suffix per-channel RMSEs and measured per-method costs. The original shared predictor label is normalized to `ridge`. |
| `s09_sse.csv`, `s09_validation.csv` | Full-suffix sums of squared errors and the two selection scores per recording. The 60 overlapping sensor-recording rows agree exactly with Study 08 for the five included SSE columns. |
| `s10_validation.csv` | Eight settings and the four recording scores used for selection. |
| `s10_sse.csv`, `s10_timing.csv` | Errors by sensor and 264 post-warm-up passes across 12 recordings and two timed methods. Times are nanoseconds per tick. |

The audit checks row identities, denominators, scores and decisions. These summaries cannot independently establish data ingestion, the original training process, block-bootstrap intervals or hardware speed elsewhere. The results describe physical sensors only.
