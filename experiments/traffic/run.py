"""Recompute the reported traffic comparisons without training or timing models."""
import csv
import gzip
import math
import statistics
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "evidence" / "traffic"
SEEDS = (111101, 111102, 111103)
HORIZONS = (15, 30, 60)
MODELS = ("gated", "frozen", "patch", "linear")
DEPLOYMENTS = ("gated", "patch", "linear", "replay")
WEEKS = (105120, 114048, 122400, 131328, 139968, 148896)
mean = statistics.fmean


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check(value, target, tolerance=0.00005):
    require(math.isclose(value, target, rel_tol=0, abs_tol=tolerance),
            f"Computed {value}, reference {target}, tolerance {tolerance}")


def rows(name):
    read = gzip.open if name.endswith(".gz") else open
    with read(DATA / name, "rt", encoding="ascii", newline="") as stream:
        yield from csv.DictReader(stream)


def study10():
    scores, times = {}, {}
    for r in rows("study10.csv"):
        key = r["family"]
        require(key not in scores, f"Duplicate family {key}")
        scores[key] = mean(float(r[f"mae_{h}"]) for h in HORIZONS)
        if r["diagnostic_ms"]:
            times[key] = float(r["diagnostic_ms"])
    extra = 100 * (scores["adaptive"] / scores["patchtst"] - 1)
    gap = 100 * (scores["rls"] / scores["patchtst"] - 1)
    speed = times["patchtst"] / times["rls"]
    check(extra, 5.46, 0.005)
    check(gap, 10.17, 0.005)
    check(speed, 2.89, 0.005)
    print(f"10  PatchTST MAE {scores['patchtst']:.3f}, online correction {extra:+.2f}%")
    print(f"    Later square-root RLS vs PatchTST  {gap:+.2f}% MAE, {speed:.2f}x faster")


def score_records(records):
    """Average station MAEs equally within each horizon, then horizons and seeds."""
    per_horizon = defaultdict(list)
    by_station = {name: defaultdict(list) for name in MODELS}
    counts = defaultdict(int)
    seen = set()
    for r in records:
        h, i, n = int(r["minutes"]), int(r["station_index"]), int(r["targets"])
        require(h in HORIZONS and 0 <= i < 8600 and 0 <= n <= 52404, "Invalid cell")
        require((h, i) not in seen, f"Duplicate station and horizon {(h, i)}")
        seen.add((h, i))
        counts[h] += n
        for model in MODELS:
            for seed in SEEDS:
                total = float(r[f"{model}_{seed}"])
                require(math.isfinite(total) and total >= 0, "Invalid absolute error")
                if not n:
                    require(total == 0, "Loss on an unobserved cell")
                    continue
                value = total / n
                per_horizon[model, h, seed].append(value)
                by_station[model][i].append(value)
    require(len(seen) == 8600 * 3, "Missing station or horizon")
    require([counts[h] for h in HORIZONS] == [442247831, 442248005, 442248249],
            "Unexpected valid target counts")
    station_scores = {}
    scores = {}
    for model in MODELS:
        groups = by_station[model]
        require(len(groups) == 8549 and all(len(g) == 9 for g in groups.values()),
                "Inconsistent coverage across the three horizons and three seeds")
        station_scores[model] = {k: mean(v) for k, v in groups.items()}
        scores[model] = mean(mean(per_horizon[model, h, s]) for s in SEEDS for h in HORIZONS)
        check(scores[model], mean(station_scores[model].values()), 1e-10)
    return scores, station_scores


def timings():
    """Pool equal-length traces before taking the median. Preserve call alignment."""
    ns = {m: [] for m in DEPLOYMENTS}
    seen = set()
    for r in rows("calls.csv.gz"):
        key = (int(r["seed"]), int(r["origin"]))
        require(key not in seen, f"Duplicate clock at {key}")
        seen.add(key)
        for m in DEPLOYMENTS:
            value = int(r[m + "_ns"])
            require(value > 0, f"Nonpositive time for {m}")
            ns[m].append(value)
    expected = {(s, b + k) for s in SEEDS for b in WEEKS for k in range(7 * 288)}
    require(seen == expected, "Timing windows differ from the six matched weeks per seed")
    return {m: statistics.median(v) / 1e6 for m, v in ns.items()}


def resources():
    used, fit = defaultdict(list), defaultdict(list)
    seen = set()
    for r in rows("deployment.csv"):
        m, seed = r["model"], int(r["seed"])
        require(m in DEPLOYMENTS and seed in SEEDS and (m, seed) not in seen, "Bad device row")
        seen.add((m, seed))
        used[m].append(sum(int(r[k]) for k in ("device_bytes", "host_bytes", "cursor_bytes")))
        if m != "replay":
            fit[m].append(float(r["fit_seconds"]))
    require(len(seen) == 12, "Missing deployment record")
    return {m: max(v) for m, v in used.items()}, {m: mean(v) for m, v in fit.items()}


def period_changes():
    periods = ("2020-01", "2020-02", "Jan-Feb", "2020-03", "2020-04", "Mar-Apr")
    data = {}
    for r in rows("periods.csv"):
        key = (r["model"], int(r["seed"]), r["period"])
        require(key not in data, "Duplicate period")
        data[key] = float(r["mae"])
    require(len(data) == 36, "Expected two models, three seeds and six periods")
    def score(m, p):
        return mean(data[m, s, p] for s in SEEDS)
    return [score("gated", p) / score("frozen", p) - 1 for p in periods]


def main():
    study10()
    scores, stations = score_records(rows("absolute_errors.csv.gz"))
    ms = timings()
    used, fit = resources()
    for model, target in zip(MODELS, (16.7554, 16.7173, 16.9093, 18.8967)):
        check(scores[model], target)
    for model, target in zip(DEPLOYMENTS, (0.2902925, 4.184419, 0.8776895, 0.313382)):
        check(ms[model], target, 1e-9)
    print("11  Model         MAE    Median ms    State bytes    Mean fit s")
    for m in (*MODELS, "replay"):
        mae = f"{scores[m]:.4f}" if m in scores else "  -    "
        timing = f"{ms[m]:.7f}    {used[m]:11,d}" if m in ms else "        -              -"
        training = f"{fit[m]:.2f}" if m in fit else "-"
        print(f"    {m:<9} {mae}    {timing}    {training:>10}")
    wins = [sum(v < stations[ref][i] for i, v in stations["gated"].items())
            for ref in ("patch", "frozen")]
    require(wins == [4261, 964], "Station ranking differs")
    speed = ms["patch"] / ms["gated"]
    vs_patch = 100 * (scores["gated"] / scores["patch"] - 1)
    vs_frozen = 100 * (scores["gated"] / scores["frozen"] - 1)
    check(speed, 14.41, 0.005)
    check(vs_patch, -0.91, 0.005)
    check(vs_frozen, 0.228, 0.0005)
    print(f"    Matched PatchTST / gated latency {speed:.2f}x, MAE change {vs_patch:+.2f}%")
    print(f"    Correction vs frozen MAE {vs_frozen:+.3f}%, wins {wins[1]:,}/8,549 stations")
    deltas = period_changes()
    require(all(x > 0 for x in deltas), "Phase results changed")
    require(used["replay"] == 11700736 and used["gated"] == 17310720, "State differs")
    criteria = {
        "forecast": scores["gated"] <= 18.6,
        "latency": ms["gated"] <= 1,
        "fit time": fit["gated"] <= 1.5 * fit["patch"],
        "original state": used["gated"] <= 12000000,
        "overall correction": vs_frozen < 0,
        "early protection": max(deltas[:3]) <= 0.002,
        "shock correction": max(deltas[3:]) < 0,
    }
    require(list(criteria.values()) == [True] * 3 + [False] * 4, "Decision changed")
    print("    Original missed criteria: " + ", ".join(k for k, ok in criteria.items() if not ok))
    print("    Recorded comparisons agree. The joint research claim failed.")


if __name__ == "__main__":
    main()
