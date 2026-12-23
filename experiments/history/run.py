"""Recompute Study 12 validation decisions from paired weekly error sums."""
import csv
import math
from pathlib import Path
from statistics import quantiles

DATA = Path(__file__).resolve().parents[2] / "evidence" / "history"
MODELS = "pooled shared daily weekly leave rotate equal self".split()
CONTROLS = "rotate equal g18_normalized g18_no_paths".split()
PENALTIES = {"low": 0.0001, "high": 0.003}
# Days differ in length because each dataset has a different sampling clock.
# Values are observations/day, number of forecast origins, valid targets, fit limit in ms.
PANELS = {
    "ETTm1": (96, 13841, 387548, 32.353),
    "weather": (144, 10398, 873368, 52.411),
    "electricity": (24, 5238, 6725592, 485.730),
}
# Prior winner, best current design, published change in percent and paired interval.
EXPECTED = {
    "ETTm1": ("g17_self", "self", (0.016, -0.391, 0.451)),
    "weather": ("g13_directed", "daily", (1.532, 0.512, 2.791)),
    "electricity": ("g18_normalized", "leave", (-0.208, -0.354, -0.081)),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def draw_indices(n):
    """Match the recorded NumPy PCG64(121012) bounded integer stream, without NumPy."""
    # The two constants below are the initialized generator state and odd increment.
    state = 309674733841793280193485125084573839411
    increment = 337045436038336641434125164872262063129
    mask = (1 << 64) - 1
    while True:
        state = (state * 47026247687942121848144207491837523525 + increment) % (1 << 128)
        folded = (state ^ (state >> 64)) & mask
        shift = state >> 122
        word = ((folded >> shift) | (folded << (64 - shift))) & mask
        # The bounded sampler consumes the low 32 bits first. Reject the short bin.
        for half in (word & 0xFFFFFFFF, word >> 32):
            product = n * half
            if (product & 0xFFFFFFFF) >= (1 << 32) % n:
                yield product >> 32


def audit(panel, weeks, fits, previous):
    day, origins, targets, ceiling = PANELS[panel]
    count = math.ceil(origins / (7 * day))
    check(len(weeks) == count, f"{panel} missing weeks")
    for j, row in enumerate(weeks):
        size = min(7 * day, origins - j * 7 * day)
        check(int(row["block"]) == j + 1 and int(row["origins"]) == size
              and int(row["targets"]) > 0, f"{panel} malformed block {j+1}")
    check(sum(int(row["targets"]) for row in weeks) == targets, f"{panel} target count")

    def errors(key):
        values = [float(row[key]) for row in weeks]
        check(all(math.isfinite(x) and x > 0 for x in values), f"{panel} invalid {key}")
        return values

    series = {f"{m}_{p}": errors(f"{m}_{p}") for m in MODELS + CONTROLS[2:] for p in PENALTIES}
    series["prior_best"] = errors("prior_best")
    score = {k: math.fsum(v) / targets for k, v in series.items()}
    prior = {row["design"]: float(row[panel]) for row in previous}
    check(len(prior) == len(previous) == 181 and all(0 < x < math.inf for x in prior.values()),
          f"{panel} incomplete prior grid")
    leader = min(prior, key=prior.get)
    check(abs(score["prior_best"] - prior[leader]) < 1e-12, f"{panel} prior score mismatch")
    chosen = {m: min(PENALTIES, key=lambda p: (score[f"{m}_{p}"], PENALTIES[p]))
              for m in MODELS + CONTROLS[2:]}
    for m in CONTROLS[2:]:
        check(abs(score[f"{m}_{chosen[m]}"] - prior[m]) < 1e-12, f"{panel} {m} mismatch")
    trials = {(f["model"], float(f["penalty"])): f for f in fits}
    check(len(fits) == len(trials) == 16, f"{panel} incomplete final grid")
    for m in MODELS:
        for p, rate in PENALTIES.items():
            trial = trials[m, rate]
            check(abs(score[f"{m}_{p}"] - float(trial["mae"])) < 1e-12, f"{panel} {m} MAE")
            check(0 < float(trial["fit_seconds"]) < math.inf, f"{panel} {m} timing")
    best = min(MODELS, key=lambda m: score[f"{m}_{chosen[m]}"])
    pooled = "pooled_" + chosen["pooled"]
    fit_ms = 1000 * float(trials["pooled", PENALTIES[chosen["pooled"]]]["fit_seconds"])

    rng = draw_indices(count)
    samples = [[next(rng) for _ in range(count)] for _ in range(5000)]

    def resample(key):
        sums = series[key]
        return [sum(sums[i] for i in draw) for draw in samples]

    primary = resample(pooled)

    def change(key):
        # Paired models use the same label mask. Their common denominator cancels.
        values = [100 * (x / y - 1) for x, y in zip(primary, resample(key), strict=True)]
        cut = quantiles(values, n=40, method="inclusive")
        return 100 * (score[pooled] / score[key] - 1), cut[0], cut[-1]

    delta = change("prior_best")
    result = (leader, best, tuple(round(v, 3) for v in delta))
    check(result == EXPECTED[panel], f"{panel} unexpected comparison {result}")
    print(f"{panel}  {leader} {prior[leader]:.7f} -> pooled {score[pooled]:.7f}  "
          f"{delta[0]:+.3f}% [{delta[1]:+.3f}%, {delta[2]:+.3f}%]")
    supported = []
    for model in CONTROLS:
        rates = {chosen[model], chosen["pooled"]}
        effects = [change(f"{model}_{p}") for p in sorted(rates)]
        if all(point < 0 and high < 0 for point, _, high in effects):
            supported.append(model)
    expected = {"ETTm1": ["rotate", "equal", "g18_no_paths"], "weather": [], "electricity": CONTROLS}
    check(supported == expected[panel], f"{panel} control verdict")
    best_mae = score[f"{best}_{chosen[best]}"]
    check(score[pooled] > best_mae, f"{panel} unexpected winner")
    check(fit_ms > ceiling, f"{panel} unexpected timing verdict")
    print(f"  Best final design {best} {best_mae:.7f}  "
          f"strict comparisons passed {len(supported)}/4  fit {fit_ms:.2f} ms > {ceiling:.3f} ms")


def main():
    weeks, fits, prior = read("weeks.csv"), read("fits.csv"), read("prior.csv")
    check(len(weeks) == 64 and len(fits) == 48, "Unexpected evidence size")
    for panel in PANELS:
        audit(panel, [r for r in weeks if r["panel"] == panel],
              [r for r in fits if r["panel"] == panel], prior)
    print("Study 12 validation arithmetic verified. Pooled missed all three fit limits.")


if __name__ == "__main__":
    main()
