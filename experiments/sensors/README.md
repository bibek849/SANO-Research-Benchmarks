# Study 07 · Predicting a sensor array five seconds ahead

Can a small, continuously updated linear model outperform repeating each current
reading? This experiment rebuilds the shared recursive ridge challenger and tests
each of 16 channels on two gas mixtures. It forecasts **sensor readings**.
Gas concentrations and change annotations never enter the model.

## Run locally

Use Python 3.10+ and a C++17 compiler on a little-endian macOS or Linux machine.
Set `CXX` to a compiler executable if `c++` is unavailable. Run these commands
from the repository root. The script compiles into a temporary directory, never
starts a network connection and leaves the inputs untouched.

```sh
python3 experiments/sensors/run.py
```

The default check generates 6,200 samples using a triangular signal with
integer noise seeded at 71007. It checks bin averaging, the five-step delay,
prefix invariance and agreement with the ridge normal equations. Expect a
relative RMSE of about **0.70853** on 1,855 synthetic origins. This tests the
implementation. It provides no evidence about physical sensors.

For the measured result, obtain Jordi Fonollosa's 2015
[Gas sensor array under dynamic gas mixtures, UCI 322](https://doi.org/10.24432/C5WP4C).
Keep the original ZIP outside the repository. Pass its location in place of
the example path below.

```sh
python3 experiments/sensors/run.py --zip "/path/to/gas+sensor+array+under+dynamic+gas+mixtures.zip"
```

The script verifies the original ZIP digest before opening either member.
Its SHA-256 is `8b6323b801363e11343ba1a5a7718e76666b715e753b3a40dbdfd1838d953fe7`.
The parser streams 8,386,765 rows. If the archive changes, check the dataset
version before drawing conclusions. With previously prepared inputs, use
`--bins /path/to/directory` instead. Both routes require the exact byte counts
and SHA-256 digests in [run.py](run.py) for the one-second arrays.

## Expected test results

| Recording | Complete seconds | First scored origin | Scored origins | Mean relative RMSE |
| --- | ---: | ---: | ---: | ---: |
| CO | 42,087 | 29,460 | 12,622 | 0.366610181 |
| Methane | 41,790 | 29,253 | 12,532 | 0.329490383 |
| Both | 83,877 | | 25,154 | **0.348050282** |

Lower scores are better. The persistence baseline scores 1. Ridge improves
31 of the 32 channel-recording pairs. Methane channel 1, counting from zero,
scores about 1.4182. The script checks the exact set of exceptions and allows
0.0001 absolute error for each channel ratio and each recording mean across
compilers. It checks all 32 ratios against the [archived RMSEs](../../evidence/sensors/s07_rmse.csv) and exits unsuccessfully on disagreement.

## How to audit the calculation

1. **Preprocessing.** Average each channel within integer timestamp bins in
   observation order using double precision. Omit the final partial second.
   Store each second as 16 little-endian float32 readings. The files are
   `CO.bin` from `ethylene_CO.txt` and `CH4.bin` from `ethylene_methane.txt`.
2. **Calibration.** Discard the first 600 seconds. Use bins 600 through 4,199
   to fix each channel's scale at the RMS of its one-second changes, floored
   at 0.00001. Start from fresh state for each recording.
3. **Features.** Keep two recent one-second changes per sensor. For each of
   four sensor families, pool two longer slopes and two measures of recent
   movement. The result is a 48-element vector. [ridge.cpp](ridge.cpp)
   gives the channel grouping and exact clipping order.
4. **Delayed fitting.** At time `t`, update the shared inverse Gram matrix and
   the 16 sets of weights using the queued features from `t - 5` and the
   newly observed five-second change. The inverse starts at identity and
   weights start at zero. Forecast from the current features after the update.
   The first five estimates repeat the current reading. The model clips
   normalized slopes and changes at ±12. Test errors remain unclipped.
5. **Scoring.** Continue learning on the scored suffix. For a recording of
   length `N`, score origins from `floor(0.7 N)` through `N - 6` inclusive.
   Divide each channel's RMSE by its persistence RMSE, then average the 32
   ratios equally. This gives each sensor equal weight regardless of scale.

The prefix check compares the first 1,117 forecasts with a truncated run and
with a run where both discarded and future values change. At the end of that
prefix, the relative residual of the independently accumulated normal equations
must be below 0.001. These are implementation checks. The two recordings
contain serial dependence and do not establish transfer to a different device.
The GRU comparisons and CPU timing measurements in the findings require
separate baselines and an independent timing protocol.
