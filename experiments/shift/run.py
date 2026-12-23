"""Reproduce the 64-channel structured and valve comparisons from Study 04."""
import argparse
import csv
import io
import itertools
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
SYSTEMS = ("structured", "valve")
MODELS = ("cell", "conditioned", "adam")
SEEDS = range(9200, 9328)
FIELDS = ["system", "seed", "model", "early", "at2048", "at4096"]
TOLERANCE = 1e-10


def parse(text):
    """Reject partial, duplicated, nonfinite or otherwise malformed results."""
    rows = csv.reader(io.StringIO(text))
    if next(rows, []) != FIELDS:
        raise ValueError("unexpected CSV header")
    results = {}
    for system, seed, model, early, late, final in rows:
        index = (system, int(seed), model)
        if index in results:
            raise ValueError(f"duplicate episode {index}")
        values = tuple(map(float, (early, late, final)))
        if not all(math.isfinite(x) and x >= 0 for x in values):
            raise ValueError(f"invalid scores at {index}")
        results[index] = values
    if set(results) != set(itertools.product(SYSTEMS, SEEDS, MODELS)):
        raise ValueError("expected three models for each of 128 seeds on two systems")
    return results


def describe(results):
    """Average normalized errors across episodes, then compute relative effects."""
    print(f"{'System':12} {'Model':14} {'Early':>9} {'2,048':>9} {'4,096':>9}")
    for system in SYSTEMS:
        means = {}
        for model in MODELS:
            scores = [results[system, seed, model] for seed in SEEDS]
            means[model] = [statistics.fmean(col) for col in zip(*scores)]
            print(f"{system:12} {model:14}", *(f"{v:9.6f}" for v in means[model]))
        ref = means["conditioned"][1]
        if ref <= 0:
            raise ValueError("zero baseline error")
        gain = 100 * (1 - means["cell"][1] / ref)
        wins = sum(
            results[system, seed, "cell"][1] < results[system, seed, "conditioned"][1]
            for seed in SEEDS
        )
        print(f"  Cell vs conditioned at 2,048  {gain:+.2f}% error reduction, {wins}/128 wins")


def reproduce():
    """Compile and run the simulation in an empty scratch directory."""
    compiler = os.environ.get("CXX", "c++")
    flags = ["-std=c++17", "-O3", "-ffp-contract=fast", "-fno-math-errno"]
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work) / "replay"
        subprocess.run(
            [compiler, *flags, str(ROOT / "replay.cpp"), "-o", str(binary)],
            check=True, cwd=work,
        )
        return subprocess.check_output([str(binary)], text=True, cwd=work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--strict", action="store_true", help="fail on any score difference above 1e-10")
    mode.add_argument("--reference-only", action="store_true", help="summarize the archive without a compiler")
    parser.add_argument("--output", type=Path, help="save fresh per-episode CSV to a new file")
    args = parser.parse_args()
    if args.reference_only and args.output:
        parser.error("--output requires a fresh replay")
    reference = parse((ROOT / "reference.csv").read_text(encoding="ascii"))
    if args.reference_only:
        print("Archived scores only. No models were run.")
        describe(reference)
        return
    text = reproduce()
    generated = parse(text)
    if args.output:
        with args.output.open("x", encoding="ascii", newline="") as out:
            out.write(text)
    print("New simulation results")
    describe(generated)
    differences = [
        abs(x - y)
        for index in reference
        for x, y in zip(reference[index], generated[index])
    ]
    failures = sum(x > TOLERANCE for x in differences)
    print(f"{len(differences)} scores checked, maximum absolute difference {max(differences):.3g}")
    if failures:
        print(f"Mismatch on {failures} scores. Check the compiler and random number library.")
        print("Archived reference")
        describe(reference)
        if args.strict:
            raise SystemExit(1)
    else:
        print(f"All scores match the reference within {TOLERANCE:g}.")


if __name__ == "__main__":
    main()
