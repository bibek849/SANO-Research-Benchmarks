# Verification guide

The fastest check is `python3 verify.py`. Each command below also runs on its own from the repository root. The audits require only Python 3.10+ and the standard library. The two compiled programs require a C++17 compiler. The sensor reader expects a little-endian host with IEEE 754 float32. All programs work offline once the optional third-party archive is available.

## Expected outcomes

| Command | Evidence or computation | Success condition |
|---|---|---|
| `python3 experiments/controlled/run.py --bootstrap` | Six extracts with 672 paired episode rows | Reconstruct the stated means, timings and counts. Optional intervals use a separate resampling stream. |
| `python3 experiments/shift/run.py --strict` | Fresh simulations, independent of the reference CSV | Compare the six model-system combinations at three scoring windows for 128 seeds. Maximum absolute error at most 1e-10. |
| `python3 experiments/sensors/run.py` | Generated 16-channel fixture | Reproduce 0.70853 within 0.0001, check prefix invariance and verify the normal equations. |
| `python3 experiments/sensors/run.py --zip PATH` | Public UCI 322 archive supplied by the reader | Validate both prepared streams, the two recording means, all channel ratios within 0.0001 and the single exception to improvement over persistence. |
| `python3 experiments/sensor_audit/run.py` | Channel errors, validation and timing records | Recover the ranking reversal and the failed Study 10 accuracy thresholds. |
| `python3 experiments/traffic/memory.py` | Generated signal, double precision | Recurrence agrees with a separate direct calculation within 1e-11 across both clocks. |
| `python3 experiments/traffic/run.py` | Recorded absolute error totals, timing samples and resource counts | Verify equal-weight MAE to four decimals and pooled median times. Recover the failed joint decision. |
| `python3 experiments/history/run.py` | Validation aggregates and fit records | Rebuild 48 final scores within 1e-12, paired percentage intervals to three decimals and the four control decisions per dataset. |

A nonzero exit from the combined runner means at least one requested check failed. It stops at the first error. Use the individual commands to isolate the issue. The standalone shift command without `--strict` displays numerical discrepancies without making them fatal. Use strict mode for comparisons to the original build.

## Where the measurements came from

The records are selected extracts from the SANO research studies of December 2026. Data reduction differs by task.

- [Controlled systems](controlled.md) preserve matched identities by episode seed. [Study 04](../experiments/shift/README.md) includes the locked simulator settings, learner source, and only the reference scores needed for the two selected systems.
- [Physical sensors](sensors.md) preserve channel and recording identities. Study 07 compares 16 channel ratios per instrument recording, with a different scale for each channel. Later studies retain validation summaries alongside suffix errors. See the [preprocessing and scoring contract](../experiments/sensors/README.md).
- [Traffic](traffic.md) retains all 8,600 anonymous station positions. Each horizon has its own count. The sums span January through June 2020. Traces preserve nanoseconds for each timed origin. The follow-up allocation replay has a separate column.
- [Retrieval](history.md) pools per-origin losses into validation weeks. The short final blocks retain their own target counts. The audit never needs the reserved final 20% of any time series.

The data tables contain derived numerical measurements, no underlying third-party observations. Source datasets and authors are linked from the relevant guides. The archive digest in the sensor reader identifies the exact input revision. The other audits operate directly on extracts, without acquiring the original datasets.

## What the checksums establish

[SHA256SUMS](../SHA256SUMS) covers all evidence tables and the Study 04 reference. The combined runner checks both file contents and evidence coverage. Gzip files contain ordinary CSV text. Text files use LF line endings. On macOS an independent file check is `shasum -a 256 -c SHA256SUMS`.

A match shows that the extracts agree with the recorded digests. The files and digests travel together, so this alone provides no independent evidence of who collected the measurements, when choices were made or whether a model generalizes. The source studies include repeated use of known datasets. The two model replays are checks of implementation consistency.

## Interpreting a disagreement

1. Check the first failing file, dataset digest, compiler and platform. Keep the existing evidence unchanged.
2. Save fresh Study 04 results to a new file using `--output` as shown in the [replay guide](../experiments/shift/README.md). Compare matching system, seed, model and window before comparing averages.
3. For sensors, distinguish a missing second or changed archive from a change in per-channel forecast error. The loader rejects malformed or differently binned inputs.
4. For traffic, verify that each station has equal weight and that medians use all calls. For historical retrieval, divide sums by total counts before forming the paired comparison.

The separate [tests](../tests/test_verification.py) exercise failure cases in memory or temporary directories. Run them with `python3 -B -m unittest discover -s tests -v`.
