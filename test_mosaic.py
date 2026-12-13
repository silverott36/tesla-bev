import tempfile
import unittest
from pathlib import Path

import numpy as np

from mosaic import ROLES, choose, export_set, nearest, shared_window


class MosaicTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.paths = [
            Path(self.temp.name) / f"2026-06-16_18-30-52-{k}.mp4" for k in ROLES
        ]
        for i, p in enumerate(self.paths):
            p.write_text(str(i))
        table = np.zeros((500, 10))
        table[:, 0] = np.arange(500) / 36
        table[:, 1] = np.arange(500) + 155
        self.tables = {role: table.copy() for role in ROLES}

    def test_find_siblings(self):
        self.assertEqual(list(choose([self.paths[4]])[1].values()), self.paths)
        self.assertEqual(choose(self.paths), choose(list(reversed(self.paths))))

    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            choose(self.paths + [self.paths[0]])

    def test_missing(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            choose(self.paths[:-1])

    def test_different_timestamp(self):
        with self.assertRaisesRegex(ValueError, "Different recording times"):
            choose(
                [
                    *self.paths[:-1],
                    self.paths[-1].with_name("2026-06-16_18-31-53-right_repeater.mp4"),
                ]
            )

    def test_wrong_sequences(self):
        self.tables["back"][:, 1] += 500
        with self.assertRaisesRegex(ValueError, "frame ranges"):
            shared_window(self.tables)

    def test_wrong_drive(self):
        self.tables["left_pillar"][:, 8] += 0.01
        with self.assertRaisesRegex(ValueError, "telemetry"):
            shared_window(self.tables)

    def test_missing_metadata(self):
        self.tables["front"][:, 1] = -1
        with self.assertRaisesRegex(ValueError, "invalid"):
            shared_window(self.tables)

    def test_alignment(self):
        self.tables["back"][:, 1] += 10
        self.tables["left_repeater"][:, 1] -= 15
        ts, seq = shared_window(self.tables)
        self.assertAlmostEqual(ts[0], 10 / 36)
        for table in self.tables.values():
            i = nearest(table, seq)
            self.assertTrue(np.all(np.diff(i) >= 0))
            self.assertLessEqual(np.max(abs(table[i, 1] - seq)), 0.51)

    def test_changed_files(self):
        with self.assertRaisesRegex(ValueError, "changed"):
            export_set(("", {}, None, None, None, "after", {}), self.paths[0], "before")

    def test_never_replace(self):
        with self.assertRaisesRegex(ValueError, "Existing files"):
            export_set(("", {}, None, None, None, "same", {}), self.paths[0], "same")


if __name__ == "__main__":
    unittest.main()
