"""Recompute controlled-study comparisons from paired, per-episode observations."""

import argparse
import csv
import hashlib
import math
from pathlib import Path
from random import Random
from statistics import fmean, median, quantiles

DATA = Path(__file__).resolve().parents[2] / "evidence" / "controlled"
# Hash the LF-normalized extracts, independent of Git checkout line endings.
FILES = {
    "03_dense": (5100, 128, "e2936aeaca45771c758535c9f118175cf84ca8d540a277a0cc2ee7273c95e1e1"),
    "03_followup": (6100, 128, "542764a418425d7e66aaa41f5f78f9f896cd8732fe28c46a272334378c7496c0"),
    "05_blind": (55100, 64, "c84c20a95b0781b8202164329f4610ceba2562d40664dbfba13920111c5c287d"),
    "05_confirm": (60000, 128, "670b458c5a0f460a21e3479e1520348b8bbd5a1827434b44c4c68c65c0275099"),
    "06_transfer": (74100, 96, "e27c94cf3f6d60e9b730c33984215baf0f49814257a48f1f565d29009116d388"),
    "06_matched": (75100, 128, "14196d3bd90abb1ebf8994b2c1be23e4ca595db8a1e0c64dbe556d1b86d3ced6"),
}


def read(name):
    start, count, digest = FILES[name]
    text = (DATA / f"{name}.csv").read_text(encoding="ascii")
    if hashlib.sha256(text.encode("ascii")).hexdigest() != digest:
        raise ValueError(f"{name} checksum mismatch")
    rows = list(csv.DictReader(text.splitlines()))
    if [int(r.pop("seed")) for r in rows] != list(range(start, start + count)):
        raise ValueError(f"{name} seed coverage failed")
    values = {k: [float(r[k]) for r in rows] for k in rows[0]}
    if any(not math.isfinite(x) or x < 0 for col in values.values() for x in col):
        raise ValueError(f"{name} contains invalid measurements")
    return values


def check(label, actual, expected, digits):
    values = tuple(round(v, digits) for v in actual)
    if values != expected:
        raise ValueError(f"{label} gave {values}, expected {expected}")
    print(f"  {label:<27} " + "  ".join(
        str(v) if isinstance(v, int) else f"{v:.{digits}f}" for v in values
    ))


def reduction(candidate, reference):
    return 100 * (1 - candidate / reference)


def interval(candidate, reference):
    """Resample whole episode pairs and take percentile bounds on the ratio of means."""
    rng = Random(2603)
    pairs = list(zip(candidate, reference, strict=True))
    draws = []
    for _ in range(20_000):
        x, y = zip(*rng.choices(pairs, k=len(pairs)))
        draws.append(reduction(fmean(x), fmean(y)))
    bounds = quantiles(draws, n=40, method="inclusive")
    print(f"    paired 95% interval        {bounds[0]:.2f}% to {bounds[-1]:.2f}%")


def main(bootstrap=False):
    # Theoretical result evaluated at d = 64, p = 3. This only checks arithmetic.
    check("02 missed variance (%)", [100 * (1 - 3 / (64 - 3))], (95.1,), 1)
    dense = read("03_dense")
    print("03 dense primary             pair2   decay   oracle")
    errors = []
    for model in ("pair2", "decay", "oracle"):
        pairs = zip(dense[model + "_sse"], dense["energy"], strict=True)
        errors.append(fmean(math.sqrt(sse / energy) for sse, energy in pairs))
    check("normalized error", errors, (1.0364, 0.9726, 0.2695), 4)

    d = read("03_followup")
    print("03 follow-up                 split   SwiGLU  conditioned  reduction %  wins vs SwiGLU")
    for task, expected in {
        "physics": (0.7718, 0.9209, 0.8539, 16.1886, 124),
        "rotation": (0.9162, 0.9745, 0.9180, 5.9793, 109),
        "transfer": (0.6728, 0.7308, 0.7442, 7.9377, 113),
        "deadzone": (0.6037, 0.7752, 0.6530, 22.1250, 128),
    }.items():
        x, y, z = (d[f"{task}_{m}"] for m in ("split", "swi", "compact"))
        wins = sum(a < b for a, b in zip(x, y, strict=True))
        check(task, [fmean(x), fmean(y), fmean(z), reduction(fmean(x), fmean(y)), wins], expected, 4)
        if bootstrap and task == "physics":
            interval(x, y)

    print("05 blind                     early   2,048   4,096")
    d = read("05_blind")
    for method, expected in {
        "local": (0.9091, 0.5346, 0.5028),
        "adam": (0.8215, 0.2338, 0.2003),
        "fixed_local": (0.9009, 0.5333, 0.5014),
        "fixed_adam": (0.8223, 0.2340, 0.1999),
    }.items():
        check(method, [fmean(d[f"{method}_{m}"]) for m in ("early", "late", "persist")], expected, 4)
    print("05 follow-up                 early   2,048   4,096")
    d = read("05_confirm")
    for method, expected in {
        "original": (0.9048, 0.5298, 0.4994),
        "reduced": (0.8472, 0.2583, 0.2397),
        "adam": (0.8195, 0.2419, 0.2075),
    }.items():
        check(method, [fmean(d[f"{method}_{m}"]) for m in ("early", "late", "persist")], expected, 4)
    x, y = d["reduced_late"], d["original_late"]
    check("reduction vs original (%)", [reduction(fmean(x), fmean(y))], (51.2,), 1)
    if bootstrap:
        interval(x, y)

    d = read("06_transfer")
    print("06 transfer                  early   2,048   4,096   train ns  infer ns")
    for method, expected in {
        "local4": (0.8330, 0.2075, 0.1686, 427.4754, 35.7183),
        "local6": (0.7996, 0.1815, 0.1392, 475.7067, 44.5583),
        "baseline": (0.7965, 0.2660, 0.2357, 534.9821, 50.1175),
    }.items():
        scores = [fmean(d[f"{method}_{m}"]) for m in ("early", "late", "persist")]
        times = [median(d[f"{method}_{m}_ns"]) for m in ("train", "infer")]
        check(method, scores + times, expected, 4)
        if d[method + "_hit2048"] != [2] * 96 or any(d[method + "_extra2048"]):
            raise ValueError(f"{method} failed the exact pair check")
    hits = [sum(d[m + "_hit512"]) for m in ("local4", "local6", "baseline")]
    check("hits at 512, same order", hits, (153, 177, 171), 0)
    saving = reduction(median(d["local4_infer_ns"]), median(d["baseline_infer_ns"]))
    check("local4 inference saving %", [saving], (28.7,), 1)
    print("06 matched                   2,048 error reduction %   training saving %")
    d = read("06_matched")
    for model, expected in {
        "local6": (-0.37, 13.76),
        "adam6": (0.18, 13.98),
        "shared6": (-0.08, 14.11),
    }.items():
        gains = [
            reduction(agg(d[f"row_{model}_{m}"]), agg(d[f"coordinate_{model}_{m}"]))
            for m, agg in (("late", fmean), ("train_ns", median))
        ]
        check(model, gains, expected, 2)
    print("PASS  Six controlled-study extracts match the recorded comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="add two paired resampling checks")
    try:
        main(parser.parse_args().bootstrap)
    except (OSError, ValueError) as error:
        raise SystemExit(f"FAIL  {error}") from None
