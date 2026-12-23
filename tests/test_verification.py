"""Small invariant and failure-path tests. No compiler, datasets or network needed."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import verify
from experiments.shift import run as shift
from experiments.sensors import run as sensors
from experiments.traffic import memory
from experiments.traffic import run as traffic
from experiments.history import run as history
from experiments.sensor_audit import run as audit


class EvidenceChecks(unittest.TestCase):
    def test_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "SHA256SUMS").write_text("0" * 64 + "  sample.csv\n")
            (root / "sample.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                verify.integrity(root)

    def test_duplicate_episode(self):
        record = "structured,9200,cell,1,1,1\n"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            shift.parse(",".join(shift.FIELDS) + "\n" + record * 2)

    def test_missing_episode(self):
        with self.assertRaisesRegex(ValueError, "expected three"):
            shift.parse(",".join(shift.FIELDS) + "\n")

    def test_nonfinite_episode(self):
        with self.assertRaisesRegex(ValueError, "invalid"):
            shift.parse(",".join(shift.FIELDS) + "\nvalve,9200,adam,0.2,nan,0.3\n")

    def test_sensor_gap(self):
        row = b" 1" * 18 + b"\n"
        with self.assertRaisesRegex(ValueError, "missing"):
            sensors.average_seconds(io.BytesIO(b"Time (seconds)\n0" + row + b"2" + row))

    def test_corrupt_channel(self):
        with self.assertRaisesRegex(ValueError, "disagrees"):
            sensors.compare_channels("CO", [1.0] * 16, 12622)

    def test_invalid_sensor_denominator(self):
        for value in ("nan", "0", "-1", "inf"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                audit.positive(value)

    def test_expired_signal(self):
        for n in (120, 168):
            bank = memory.Bank(n)
            bank.push(1.0)
            for _ in range(n - 1):
                bank.push(0.0)
            self.assertGreater(max(map(abs, bank.state)), 1e-5)
            bank.push(0.0)
            self.assertLess(max(map(abs, bank.state)), 1e-13)

    def test_bad_station_rows(self):
        r = next(traffic.rows("absolute_errors.csv.gz"))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            traffic.score_records([r, r])
        r["gated_111101"] = "nan"
        with self.assertRaisesRegex(ValueError, "Invalid absolute"):
            traffic.score_records([r])

    def test_missing_calls(self):
        with patch.object(traffic, "rows", return_value=[]):
            with self.assertRaisesRegex(ValueError, "Timing windows"):
                traffic.timings()

    def test_missing_week(self):
        with self.assertRaisesRegex(ValueError, "missing weeks"):
            history.audit("ETTm1", [], [], [])

    def test_unexpected_week_count(self):
        data = [r for r in history.read("weeks.csv") if r["panel"] == "weather"]
        data[0]["targets"] = str(int(data[0]["targets"]) - 1)
        with self.assertRaisesRegex(ValueError, "target count"):
            history.audit("weather", data, [], [])


if __name__ == "__main__":
    unittest.main()
