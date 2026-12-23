"""Recompute the sensor comparisons from channel errors and timing passes."""

import csv
from itertools import product
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import fmean, median

EVIDENCE = Path(__file__).resolve().parents[2] / "evidence" / "sensors"
ORIGINAL = ("CO", "CH4")
INITIAL = ("DAY1", "DAY13")
CONFIRM = tuple(f"DAY{i}" for i in [2, *range(4, 13)])
TARGETS = (0.325, 0.220)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def table(name, keys, expected):
    """Reject duplicate or missing measurement keys before computing averages."""
    rows = {}
    with (EVIDENCE / f"{name}.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = tuple(row[k] for k in keys)
            check(key not in rows, f"{name} duplicate {key}")
            rows[key] = row
    check(set(rows) == set(expected), f"{name} has unexpected or missing rows")
    return rows


def positive(text):
    value = float(text)
    check(isfinite(value) and value > 0, f"invalid measurement {text!r}")
    return value


def close(value, expected, label):
    check(isclose(value, expected, rel_tol=0, abs_tol=5e-9),
          f"{label} expected {expected}, found {value}")


def scores(name, streams, methods):
    """Return one vector of persistence-relative RMSEs per model and recording."""
    channels = {s: range(16 if s in ORIGINAL else 14) for s in streams}
    expected = ((s, str(i)) for s in streams for i in channels[s])
    data = table(name, ("stream", "channel"), expected)
    result = {}
    for s in streams:
        origins = {"CO": 12622, "CH4": 12532}.get(s, 27268)
        result[s] = {m: [] for m in methods}
        for i in channels[s]:
            row = data[s, str(i)]
            check(int(row["origins"]) == origins, f"unexpected origin count for {s}")
            for m in methods:
                ratio = positive(row[m]) / positive(row["persistence"])
                # Equal counts cancel when dividing two mean squared errors.
                result[s][m].append(sqrt(ratio) if name.endswith("_sse") else ratio)
    return result


def compare(data, streams, expected):
    results = {}
    for method, reference in expected.items():
        score = fmean(fmean(data[s][method]) for s in streams)
        close(score, reference, f"{streams[0]} {method}")
        results[method] = score
    return results


def wins(data, streams, left, right):
    return sum(a < b for s in streams
               for a, b in zip(data[s][left], data[s][right], strict=True))


def first_array():
    refs = dict(ridge=0.3480502813, gru=0.4197278490, adam=0.4294274938,
                row=0.4273202671, matched=0.4261509184)
    channels = scores("s07_rmse", ORIGINAL, refs)
    means = compare(channels, ORIGINAL, refs)
    cost = table("s07_cost", ("method",), [(m,) for m in refs])
    expected = {"ridge": (421.148, 14148), "gru": (8391.025, 56696),
                "row": (3347.627, 32768), "matched": (7526.051, 48896),
                "adam": (7513.73, 48896)}
    for m, (wall, state) in expected.items():
        close(positive(cost[m,]["wall_ns"]), wall, m)
        check(int(cost[m,]["bytes"]) == state, f"{m} state bytes changed")
    for baseline in ("gru", "adam"):
        check(wins(channels, ORIGINAL, "ridge", baseline) == 31, "ridge win count")
    gain = 1 - means["ridge"] / means["gru"]
    time_saved = 1 - float(cost["ridge",]["wall_ns"]) / float(cost["gru",]["wall_ns"])
    print(f"07  Ridge {means['ridge']:.4f} vs GRU {means['gru']:.4f}, "
          f"{gain:.2%} lower score, {time_saved:.2%} less wall time, 31/32 wins")


def transfer():
    streams = ORIGINAL + INITIAL + CONFIRM
    data = scores("s09_sse", streams, ("ridge", "blend", "gru", "frozen_switch"))
    validation = table("s09_validation", ("stream",), [(s,) for s in streams])
    for s in streams:
        # A single decision per recording, using only the two validation scores.
        candidates = ("blend", "gru")
        chosen = min(candidates, key=lambda m: positive(validation[s,][m]))
        better = min(candidates, key=lambda m: fmean(data[s][m]))
        check(chosen == better, f"{s} validation choice differs from suffix winner")
    compare(data, ORIGINAL, dict(ridge=0.348050282, gru=0.419727848,
                                 blend=0.329885065, frozen_switch=0.335677433))
    first = compare(data, INITIAL, dict(ridge=0.526048827, gru=0.206911625,
                                        blend=0.519565309, frozen_switch=0.532764193))
    last = compare(data, CONFIRM, dict(ridge=0.516587302, gru=0.223672366,
                                       blend=0.510305921, frozen_switch=0.527114867))
    count = wins(data, CONFIRM, "gru", "ridge")
    check(count == 140, "confirmation win count")
    print(f"08  Initial two days, GRU {first['gru']:.4f} vs ridge {first['ridge']:.4f}")
    print(f"09  Ten more days, GRU {last['gru']:.4f} vs ridge {last['ridge']:.4f}, "
          f"{count}/140 wins. Validation choice correct on all 14 recordings.")


def select_setting():
    grid = table("s10_validation", ("id",), [(str(i),) for i in range(8)])
    ranking = []
    for row in grid.values():
        params = tuple(positive(row[k]) for k in ("a0", "rho", "lambda"))
        ratios = [fmean(positive(row[s]) for s in group) / target
                  for group, target in zip((ORIGINAL, INITIAL), TARGETS, strict=True)]
        ranking.append((max(ratios), sum(ratios), params, int(row["id"])))
    expected = set(product((0.04, 0.125), (0.96, 0.99), (0.9999, 1.0)))
    check({r[2] for r in ranking} == expected, "wrong validation grid")
    best = min(ranking)
    check(best[2:] == ((0.04, 0.99, 0.9999), 2), "unexpected setting")
    close(best[0], 1.0980938764, "validation ratio")
    print(f"10  Selected setting {best[3]} with worst validation ratio {best[0]:.6f}")


def final_test():
    select_setting()
    streams = ORIGINAL + CONFIRM
    methods = ("sano", "gru")
    data = scores("s10_sse", streams, methods + ("constant", "no_rotation", "frozen"))
    passes = [str(i) for i in range(11)]
    timings = table("s10_timing", ("stream", "method", "rep"), product(streams, methods, passes))
    for (_, m, _), row in timings.items():
        expected = 22484 if m == "sano" else 56696
        check(int(row["bytes"]) == expected, "persistent state mismatch")

    for group, target, refs in [
        (ORIGINAL, TARGETS[0], dict(sano=.3349289854, gru=.4197278479, constant=.3285589243,
                                    no_rotation=.3390300612, frozen=.3417442827)),
        (CONFIRM, TARGETS[1], dict(sano=.2256022535, gru=.2236723655, constant=.1823894796,
                                   no_rotation=.4357240853, frozen=.2556781127)),
    ]:
        means = compare(data, group, refs)

        def micros(method, kind):
            return fmean(median(positive(timings[s, method, i][kind]) for i in passes)
                         for s in group) / 1000

        wall, ref_wall = (micros(m, "wall_ns") for m in methods)
        cpu, ref_cpu = (micros(m, "cpu_ns") for m in methods)
        historical = ((0.772717539, 8.423907389, 0.772234639, 8.407749743)
                      if group == ORIGINAL else
                      (0.773496098, 8.380567423, 0.772057287, 8.368335599))
        for value, reference in zip((wall, ref_wall, cpu, ref_cpu), historical, strict=True):
            close(value, reference, f"{group[0]} timing in microseconds")
        size = max(int(timings[s, "sano", i]["bytes"]) for s in group for i in passes)
        cost_ok = (size <= 25000 and wall <= 2.5 and 3 * wall <= ref_wall and 3 * cpu <= ref_cpu)
        check(cost_ok and means["sano"] > target, "unexpected joint decision")
        if group == CONFIRM:
            check(means["sano"] >= means["gru"], "closure criterion changed")
            check(wins(data, group, "sano", "gru") == 71, "unexpected win count")
        rig = 322 if group == ORIGINAL else 487
        print(f"10  UCI {rig} score {means['sano']:.6f} exceeds {target:.3f}. "
              f"Wall {wall:.3f} us ({wall/ref_wall:.2%} of GRU), CPU {cpu/ref_cpu:.2%} of GRU.")
    print("10  Cost limits passed. Both score targets missed. Gas test closed.")


if __name__ == "__main__":
    first_array()
    transfer()
    final_test()
