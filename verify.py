"""Verify the evidence and optionally reproduce experiments with a C++17 compiler."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def integrity(root):
    """Check all numerical inputs before reading measurements or compiling anything."""
    root = root.resolve()
    lines = (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    listed = set()
    for line in lines:
        digest, name = line.split("  ", 1)
        path = root / name
        if name in listed or not path.resolve().is_relative_to(root) or path.is_symlink():
            raise ValueError(f"Invalid manifest entry {name}")
        listed.add(name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest mismatch for {name}")
    files = {f.relative_to(root).as_posix() for f in (root / "evidence").rglob("*") if f.is_file()}
    files.add("experiments/shift/reference.csv")
    if files != listed:
        raise ValueError(f"Manifest coverage differs by {sorted(files ^ listed)}")
    print(f"PASS  All {len(files)} evidence digests match.", flush=True)


def run(script, *args):
    print(f"\n--- {script} ---", flush=True)
    subprocess.run([sys.executable, "-I", "-B", f"experiments/{script}", *args],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true",
                        help="also compile and run strict Study 04 and synthetic Study 07")
    parser.add_argument("--uci-zip", type=Path, help="also reproduce Study 07 with original UCI 322 ZIP")
    parser.add_argument("--bootstrap", action="store_true", help="add paired intervals for Studies 03 and 05")
    args = parser.parse_args()
    integrity(ROOT)
    run("controlled/run.py", *(["--bootstrap"] if args.bootstrap else []))
    run("shift/run.py", "--reference-only")
    run("sensor_audit/run.py")
    run("traffic/run.py")
    run("traffic/memory.py")
    run("history/run.py")
    if args.replay:
        run("shift/run.py", "--strict")
        run("sensors/run.py")
    if args.uci_zip:
        run("sensors/run.py", "--zip", args.uci_zip.resolve())
    print("\nPASS  All requested checks completed.")
    print("Study 04:", "strict model replay" if args.replay else "recorded scores only")
    print("Study 07:", "UCI 322 ridge replay" if args.uci_zip else "physical data replay skipped")
    print("Traffic timings are archived measurements. This check does not benchmark the host.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        raise SystemExit(f"Verification failed. {err}") from None
