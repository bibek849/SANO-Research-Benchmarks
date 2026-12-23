# Study 12 • When does history justify its cost?

**A small gain on electricity came with a larger loss on weather.** The final candidate asked other sensors to help decide which past days to use for a forecast. On electricity, this lowered validation error by 0.208% against the previous leader. On weather, error rose 1.532%. Fitting exceeded the planning limit on all three datasets. The study stopped without selecting a design for final testing.

## Recheck the comparison

From the repository root, run the following command with Python 3.10 or later. It needs only the standard library and runs offline.

```sh
python3 experiments/history/run.py
```

The [audit](../experiments/history/run.py) rebuilds the final parameter choices, rankings, paired intervals and control decisions from numerical records. A successful check confirms the reported negative result. It does not retrain models, remeasure GPU time, access source observations or verify predictions against withheld labels.

| Evidence | Contents | What to check |
|---|---|---|
| [Prior scores](../evidence/history/prior.csv) | 181 earlier designs, each with one selected validation score per dataset | Find the minimum in each column. The prefix identifies the design grid in chronological order. |
| [Final fits](../evidence/history/fits.csv) | Eight designs × two penalties × three datasets, each with a recorded fit time and mean absolute error | Compare each of the 48 scores with the score obtained from weekly sums. |
| [Weekly sums](../evidence/history/weeks.csv) | 64 consecutive validation blocks across the three datasets | Divide the sum of absolute errors by the sum of valid target counts, including the short last week. |

Each error column in the weekly file sums standardized absolute deviations over forecast times, channels and four horizons. The suffixes `low` and `high` denote penalties of 0.0001 and 0.003. The file also includes the two earlier trajectory controls at both penalties and the selected prior winner for each dataset. These aggregates come from the recorded per-origin, per-horizon loss sums and valid counts. They contain no measurements, fitted coefficients or holdout scores.

## What was measured

The study screened 189 designs over 24 grids. A separate timing repeat added no new designs. Early comparisons tested damped seasonal modes against moving averages and recent readings. On ETTm1, the first memory design scored 0.280144 versus 0.279801 for box averages with the same decoder. Later grids tested simultaneous inputs from other channels, periodic coefficients and retrieving similar historical trajectories. The final grid isolated how other channels affect retrieval.

| Dataset | Channels | Sampling interval | Forecast origins | Valid targets | Weekly blocks |
|---|---:|---:|---:|---:|---:|
| ETTm1 | 7 | 15 min | 13,841 | 387,548 | 21 |
| Weather | 21 | 10 min | 10,398 | 873,368 | 11 |
| Electricity | 321 | 60 min | 5,238 | 6,725,592 | 32 |

The original runs used the ETTm1, weather and electricity files from the [time-series benchmark collection](https://www.kaggle.com/datasets/giochelavaipiatti/time-series-forecasts-popular-benchmark-datasets). They fit on the earliest 60% of each time grid, validated on the next 20% and left the final 20% sealed. The release includes only validation aggregates. The historical split and preprocessing are documented here so readers can interpret the scores.

1. Estimate each channel’s mean and scale from observed training values. Carry the last observed input forward at missing ticks. Exclude absent targets from the score. Weather required removal of one duplicate and restoration of nine missing ticks.
2. Predict one step, six hours, twelve hours and a day ahead. With day length D in samples and N total grid rows, validation origins run from floor(0.6N) − 1 through floor(0.8N) − D − 1, inclusive, using zero-based indices.
3. For each dataset and design, select the penalty with lower pooled mean absolute error (MAE), breaking ties toward the smaller penalty. Give each valid target the same weight. Averages of weekly MAEs would overweight the short final week.

## The final experiment

A quiet meter may match many past days equally well. Other meters may distinguish a holiday from a normal workday. The **pooled** design let other channels vote on which historical lags to use. It read only the target channel’s continuation at each chosen lag.

For every eligible lag, the distance combined half the absolute change in the latest reading, the absolute change in the trailing three-hour mean and half the absolute change in the trailing daily mean. Each change compares the current window to the lagged window. The channel score was −2 log(0.10 + distance). The model averaged that score with the across-channel mean score, then applied softmax separately over available daily and weekly lags. The same weights served all four horizons.

The earlier local retrieval control, `g18_normalized`, used only the target channel to score lags. The earlier `g18_no_paths` control removed trajectory retrieval while retaining seasonal state and simultaneous inputs. Two further controls tested whether the timing of the consensus mattered. `rotate` assigned the consensus to the next eligible lag and `equal` weighted all eligible lags equally.

Five further variants used a shared vote alone (`shared`), pooled only the daily or weekly group (`daily`, `weekly`), excluded the receiving channel from the vote (`leave`), or replaced simultaneous peer inputs with the receiver’s own inputs while keeping the pooled vote (`self`).

## Recorded results and decision

Negative changes favor pooled. Each change is 100 × (pooled MAE / previous best MAE − 1). The intervals refer to that percentage change.

| Dataset | Prior winner | Prior MAE | Pooled MAE | Change and paired 95% interval | Fit time / limit (ms) |
|---|---|---:|---:|---:|---:|
| ETTm1 | g17_self | 0.2721794 | 0.2722229 | +0.016% [−0.391%, +0.451%] | 114.80 / 32.353 |
| Weather | g13_directed | 0.2946501 | 0.2991636 | +1.532% [+0.512%, +2.791%] | 228.48 / 52.411 |
| Electricity | g18_normalized | 0.1729727 | 0.1726132 | −0.208% [−0.354%, −0.081%] | 1,829.56 / 485.730 |

The audit resamples seven-day blocks with replacement using 5,000 shared draws per comparison. Each draw uses the same block indices for both models, including any partial final block. Repeated blocks retain their original target counts. Those counts cancel in the ratio of the two resampled scores. The portable generator starts from the recorded NumPy PCG64 initialization for seed 121012. The interval uses the 2.5th and 97.5th percentiles with linear interpolation. Repeated selection on this validation window makes the intervals descriptive.

- **Mechanism.** The point change and upper endpoint both had to be negative against each of four controls, both with independently selected penalties and with the pooled penalty. Electricity passed four of four. ETTm1 passed three, missing the local retrieval control. Weather passed none.
- **Ranking.** One design had to match or beat the best prior and strongest other design in point MAE on every dataset, with at most +0.5% at the upper endpoint. Different variants led the final grid on ETTm1 (`self`), weather (`daily`) and electricity (`leave`). On electricity the gap between `leave` and pooled was less than 0.0000002 MAE. This tiny difference matters for the strict rule and provides little practical separation.
- **Cost.** Fit times were single synchronized measurements on an NVIDIA T4. The intended full test required 3× faster fitting and 10× faster inference at comparable accuracy, predictable long-history costs and a capability under a meaningful resource limit. This grid did not establish any inference speedup. It missed all three preliminary fitting limits.

The remaining question is whether cross-channel agreement helps predictably on fresh datasets after accounting for the added cost. The score on electricity alone cannot settle it.
