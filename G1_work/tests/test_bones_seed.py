import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from data_tools.bones_seed import ROOT_COLUMNS, convert_clip, euler_xyz, joint_names


class BonesSeedConversionTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.raw = Path(work.name) / "walking_fixture.csv"
        self.names = joint_names()

    def fixture(self, frame_count=122, *, gap=False, invalid=False):
        header = ROOT_COLUMNS + [name + "_dof" for name in self.names]
        fps = 120
        time = np.arange(frame_count) / fps
        frame = np.arange(frame_count)
        if gap:
            frame[-1] += 1
        # Keep nonzero roll while rotating around the world vertical axis.
        # Continuous yaw crosses +/- 180 degrees in the source.
        yaw = (170 + np.rad2deg(0.7 * time) + 180) % 360 - 180
        values = np.column_stack(
            (
                frame,
                time * 125,
                time * -25,
                np.full_like(time, 76),
                np.full_like(time, 30),
                np.zeros_like(time),
                yaw,
                np.rad2deg(time[:, None] * (np.arange(1, 30) / 100)),
            )
        )
        if invalid:
            values[0, 2] = np.nan
        order = list(reversed(range(len(header))))
        with self.raw.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([header[i] for i in order])
            writer.writerows(values[:, order])

    def test_world_twists_mapping_and_time_grid(self):
        self.fixture()
        values, report = convert_clip(self.raw, self.names, 120, 50, 122)
        self.assertEqual(report["output_frames"], 51)
        self.assertAlmostEqual(report["output_duration_s"], 1.0)
        self.assertLess(report["input_duration_s"] - report["output_duration_s"], 0.02)
        np.testing.assert_array_equal(values["joint_names"], self.names)
        np.testing.assert_allclose(
            values["root_pos_w"][-1], [1.25, -0.25, 0.76], atol=2e-6
        )
        np.testing.assert_allclose(
            values["root_lin_vel_w"], np.tile([1.25, -0.25, 0], (51, 1)), atol=2e-6
        )
        np.testing.assert_allclose(
            values["root_ang_vel_w"], np.tile([0, 0, 0.7], (51, 1)), atol=2e-6
        )
        expected = np.arange(1, 30) / 100
        np.testing.assert_allclose(values["joint_pos"][-1], expected, atol=1e-6)
        np.testing.assert_allclose(
            values["joint_vel"], np.tile(expected, (51, 1)), atol=1e-6
        )
        q = values["root_quat_w"]
        np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=1e-6)
        self.assertTrue(np.all(np.sum(q[1:] * q[:-1], axis=1) > 0))
        expected_orientation = euler_xyz(np.array([[30, 0, 170 + np.rad2deg(0.7)]]))[0]
        self.assertAlmostEqual(abs(q[-1] @ expected_orientation), 1.0, places=6)

    def test_rejects_gaps_nonfinite_and_inconsistent_metadata(self):
        self.fixture(gap=True)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            convert_clip(self.raw, self.names, 120, 50, 122)
        self.fixture(invalid=True)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            convert_clip(self.raw, self.names, 120, 50, 122)
        self.fixture()
        with self.assertRaisesRegex(ValueError, "v004 records"):
            convert_clip(self.raw, self.names, 120, 50, 100)


if __name__ == "__main__":
    unittest.main()
