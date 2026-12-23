"""Offline Study 07 sensor replay. Invoke without options for a synthetic check."""

import argparse
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zipfile

ARCHIVE = '8b6323b801363e11343ba1a5a7718e76666b715e753b3a40dbdfd1838d953fe7'
# Name, archive member, digest of one-second bins, number of bins, test score.
RECORDINGS = (
    ('CO', 'ethylene_CO.txt',
     'd3882d6cc1afc5135441c35a76eeae622de3f6ad1eef9439f1efd71fd808cb99',
     42087, 0.36661018089),
    ('CH4', 'ethylene_methane.txt',
     '901ffe3d8163fa61ff9c225594770705c61d7bd753b83fd2f5c8b9da5d790e27',
     41790, 0.32949038302),
)
ROW = struct.Struct('<16f')


def average_seconds(raw):
    """Use only the timestamp and 16 readings. Drop the last incomplete bin."""
    if b'Time (seconds)' not in raw.readline():
        raise ValueError('unexpected header')
    data = bytearray()
    last, second, count, sums = -1, 0, 0, [0.0] * 16
    for line in raw:
        if not line.strip():
            continue
        t, _, _, *sensors = map(float, line.split())
        if (len(sensors) != 16 or not math.isfinite(t) or t < last
                or t < 0 or not all(map(math.isfinite, sensors))):
            raise ValueError('invalid observation')
        if int(t) != second:
            if not count or int(t) != second + 1:
                raise ValueError('missing one-second bin')
            data.extend(ROW.pack(*(v / count for v in sums)))
            second, count, sums = second + 1, 0, [0.0] * 16
        for j, v in enumerate(sensors):
            sums[j] += v
        count += 1
        last = t
    return bytes(data)


def fixture():
    # Deterministic triangular wave plus channel-specific integer noise.
    # No public dataset or historical sensor observations are encoded here.
    sample = b'Time (seconds)\n0 4 2' + b' 2' * 16 + b'\n0.5 9 3' + b' 6' * 16
    sample += b'\n1 1 1' + b' 8' * 16 + b'\n'
    if average_seconds(io.BytesIO(sample)) != ROW.pack(*([4.0] * 16)):
        raise ValueError('averaging or partial-bin handling failed')
    state = 71007
    out = bytearray()
    for t in range(6200):
        y = []
        for j in range(16):
            state = (1664525 * state + 1013904223) % (2 ** 32)
            y.append(512 + abs((t + j * 7) % 121 - 60) + (state >> 29))
        out.extend(ROW.pack(*y))
    return bytes(out)


def recordings(args):
    if args.zip:
        with args.zip.open('rb') as raw:
            digest = hashlib.sha256()
            for chunk in iter(lambda: raw.read(1024 * 1024), b''):
                digest.update(chunk)
            if digest.hexdigest() != ARCHIVE:
                raise ValueError('UCI 322 archive SHA-256 mismatch')
            with zipfile.ZipFile(raw) as z:
                for name, member, digest, size, score in RECORDINGS:
                    print(f'Preparing {member} ...', flush=True)
                    with z.open(member) as f:
                        yield name, average_seconds(f), digest, size, score
    elif args.bins:
        for name, _, digest, size, score in RECORDINGS:
            yield name, (args.bins / f'{name}.bin').read_bytes(), digest, size, score
    else:
        yield 'synthetic', fixture(), None, 6200, 0.708532828


def compare_channels(name, ratios, origins):
    table = Path(__file__).resolve().parents[2] / "evidence" / "sensors" / "s07_rmse.csv"
    with table.open(encoding="ascii", newline="") as src:
        rows = [r for r in csv.DictReader(src) if r["stream"] == name]
    if sorted(int(r["channel"]) for r in rows) != list(range(16)):
        raise ValueError(f"{name} incomplete channel coverage")
    for row in rows:
        index = int(row["channel"])
        expected = float(row["ridge"]) / float(row["persistence"])
        if int(row["origins"]) != origins or not math.isclose(
                ratios[index], expected, rel_tol=0, abs_tol=0.0001):
            raise ValueError(f"{name} channel {index} disagrees with archived score")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--zip', type=Path, help='UCI 322 original archive')
    source.add_argument('--bins', type=Path, help='directory with CO.bin and CH4.bin')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work) / 'ridge'
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O3',
                        '-ffp-contract=fast', '-fno-math-errno',
                        str(Path(__file__).with_name('ridge.cpp')), '-o', str(binary)],
                       check=True)
        scores, regressions = [], []
        for name, data, digest, size, goal in recordings(args):
            if len(data) != ROW.size * size or (digest and hashlib.sha256(data).hexdigest() != digest):
                raise ValueError(f'{name} bin count or SHA-256 mismatch')
            run = subprocess.run([str(binary)], input=data, stdout=subprocess.PIPE, check=True)
            residual, *ratios = map(float, run.stdout.split())
            if len(ratios) != 16 or not all(math.isfinite(v) and v >= 0 for v in ratios):
                raise ValueError('invalid per-sensor output')
            score = math.fsum(ratios) / 16
            origins = size - 5 - size * 7 // 10
            print(f'{name}  origins={origins}  relative_RMSE={score:.9f}  '
                  f'prefix=pass  ridge_residual={residual:.3g}', flush=True)
            if abs(score - goal) > 0.0001:
                raise ValueError(f'{name} exceeds replay tolerance')
            if digest:
                compare_channels(name, ratios, origins)
                print(f"{name}  archived channel ratios matched=16/16")
            scores.append(score)
            regressions.extend((name, j) for j, ratio in enumerate(ratios) if ratio >= 1)
        if args.bins or args.zip:
            if regressions != [('CH4', 1)]:
                raise ValueError('unexpected regressions against persistence')
            print(f'UCI 322  macro={math.fsum(scores)/2:.9f}  better_than_persistence=31/32')
        else:
            print('Synthetic fixture passed. Use --zip for the UCI 322 benchmark.')


if __name__ == '__main__':
    main()
