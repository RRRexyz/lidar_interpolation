"""B 组位姿插值自测，包含独立组装的稠密样条参考。"""

import csv
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pose_interpolation import METHODS, fit_pose_interpolator, solve_tridiagonal

PROJECT_DIR = Path(__file__).resolve().parent


def dense_spline(times, values, query, endpoint_derivatives=None):
    """用每段四个多项式系数组装完整系统，独立于二阶导数法。"""
    count = times.size - 1
    rows = []
    right = []
    zero = np.zeros(values.shape[1])

    def add_row(terms, target):
        row = np.zeros((count, 4))
        for index, basis in terms:
            row[index] = basis
        rows.append(row.ravel())
        right.append(target)

    for index, step in enumerate(np.diff(times)):
        add_row([(index, (1, 0, 0, 0))], values[index])
        add_row([(index, (1, step, step**2, step**3))], values[index + 1])
        if index + 1 < count:
            add_row([(index, (0, 1, 2 * step, 3 * step**2)), (index + 1, (0, -1, 0, 0))], zero)
            add_row([(index, (0, 0, 2, 6 * step)), (index + 1, (0, 0, -2, 0))], zero)

    last_step = times[-1] - times[-2]
    if endpoint_derivatives is None:
        add_row([(0, (0, 0, 2, 0))], zero)
        add_row([(count - 1, (0, 0, 2, 6 * last_step))], zero)
    else:
        add_row([(0, (0, 1, 0, 0))], endpoint_derivatives[0])
        add_row([(count - 1, (0, 1, 2 * last_step, 3 * last_step**2))], endpoint_derivatives[1])

    coefficients = np.linalg.solve(np.asarray(rows), np.asarray(right)).reshape(count, 4, -1)
    results = []
    for time in query:
        index = min(np.searchsorted(times[1:], time, side="right"), count - 1)
        results.append(np.polynomial.polynomial.polyval(time - times[index], coefficients[index]))
    return np.array(results)


class PoseInterpolationTests(unittest.TestCase):
    def setUp(self):
        self.times = np.array([0.0, 0.2, 0.55, 0.7, 1.0])
        self.values = np.column_stack((np.sin(self.times), np.exp(self.times), np.cos(self.times)))

    def test_thomas_matches_dense_solution_and_residual(self):
        lower = np.array([1.0, -1.0, 0.5])
        main = np.array([4.0, 5.0, 6.0, 7.0])
        upper = np.array([2.0, 0.25, -1.5])
        rhs = np.arange(12, dtype=float).reshape(4, 3)
        matrix = np.diag(main) + np.diag(lower, -1) + np.diag(upper, 1)
        actual = solve_tridiagonal(lower, main, upper, rhs)
        np.testing.assert_allclose(actual, np.linalg.solve(matrix, rhs), rtol=0, atol=1e-12)
        np.testing.assert_allclose(matrix @ actual, rhs, rtol=0, atol=1e-12)
        np.testing.assert_allclose(solve_tridiagonal(lower, main, upper, rhs[:, 0]), actual[:, 0], rtol=0, atol=1e-12)

    def test_all_methods_reproduce_nodes_and_shape(self):
        for method in METHODS:
            with self.subTest(method=method):
                fitted = fit_pose_interpolator(self.times, self.values, method)
                np.testing.assert_allclose(fitted(self.times), self.values, rtol=0, atol=1e-12)
                self.assertEqual(fitted(0.23).shape, (3,))
                self.assertEqual(fitted(np.array([[0.0, 0.23], [0.82, 1.0]])).shape, (2, 2, 3))

    def test_linear_and_natural_reproduce_affine_motion(self):
        times = np.array([0.0, 1.0])
        values = np.array([[1.0, 2.0, 3.0], [3.0, -2.0, 5.0]])
        for method in ("linear", "natural"):
            with self.subTest(method=method):
                fitted = fit_pose_interpolator(times, values, method)
                np.testing.assert_allclose(fitted(0.25), [1.5, 1.0, 3.5], rtol=0, atol=1e-12)

    def test_local_lagrange_and_clamped_reproduce_cubic(self):
        def cubic(t):
            return np.stack((t**3, 4 * t**3 - t, 2 - 3 * t**2), axis=-1)

        query = np.linspace(0.0, 1.0, 41)
        slopes = np.array([[0.0, -1.0, 0.0], [3.0, 11.0, -6.0]])
        cases = [("lagrange", {}), ("clamped", {}), ("clamped", {"endpoint_derivatives": slopes})]
        for method, kwargs in cases:
            with self.subTest(method=method, estimated=not kwargs):
                result = fit_pose_interpolator(self.times, cubic(self.times), method, **kwargs)(query)
                np.testing.assert_allclose(result, cubic(query), rtol=0, atol=1e-12)

    def test_splines_match_independent_piecewise_coefficient_system(self):
        query = np.linspace(0.0, 1.0, 43)
        slopes = np.array([[0.7, 1.0, 0.0], [0.4, 2.0, -0.5]])
        for method, derivatives in [("natural", None), ("clamped", slopes)]:
            with self.subTest(method=method):
                expected = dense_spline(self.times, self.values, query, derivatives)
                fitted = fit_pose_interpolator(self.times, self.values, method, endpoint_derivatives=derivatives)
                actual = fitted(query)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)

    def test_invalid_times_and_singular_pivot_raise(self):
        with self.assertRaises(ValueError):
            fit_pose_interpolator([0.0, 0.5, 0.5], self.values[:3], "linear")
        with self.assertRaises(ValueError):
            fit_pose_interpolator([0.0, 0.5, 1.0], self.values[:3], "lagrange")
        fitted = fit_pose_interpolator(self.times, self.values, "linear")
        for invalid in (np.nan, -0.01, 1.01):
            with self.subTest(query=invalid), self.assertRaises(ValueError):
                fitted(invalid)
        with self.assertRaises(np.linalg.LinAlgError):
            solve_tridiagonal([1.0], [0.0, 1.0], [1.0], [1.0, 2.0])

    def test_a_sample_frame_supports_beam_and_reference_queries(self):
        with np.load(PROJECT_DIR / "data/experiment/pose_samples.npz") as poses:
            fitted = fit_pose_interpolator(poses["times_s"][::4], poses["pose_clean"][::4], "linear")
        with np.load(PROJECT_DIR / "data/sample_scan.npz") as scan:
            beams = fitted(scan["t_beam_s"])
            reference = fitted(scan["t_ref_s"])
        self.assertEqual(beams.shape, (360, 3))
        self.assertEqual(reference.shape, (3,))
        np.testing.assert_allclose(beams[180], reference, rtol=0, atol=1e-12)


class ProjectEntryPointTests(unittest.TestCase):
    def run_script(self, name, *arguments):
        self.assertTrue((PROJECT_DIR / name).is_file(), f"缺少入口 {name}")
        result = subprocess.run(
            [sys.executable, "-X", "utf8", "-B", name, *map(str, arguments)],
            cwd=PROJECT_DIR, capture_output=True, encoding="utf-8", check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_export_reuses_a_scan_keys_and_selected_noisy_nodes(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "poses.npz"
            self.run_script("run_pose_interpolation.py", "export", "--method", "linear",
                            "--rate", 8, "--trial", 1, "--output", output)
            with np.load(output) as result, np.load(PROJECT_DIR / "data/experiment/lidar_scans.npz") as scans:
                with np.load(PROJECT_DIR / "data/experiment/pose_samples.npz") as samples:
                    times = samples["times_s"][::2]
                    knots = samples["pose_noisy"][1, ::2]
                    np.testing.assert_equal(result["trial_seed"], samples["trial_seed"][1])
                for key in ("frame_id", "beam_id", "t_beam_s", "t_ref_s"):
                    np.testing.assert_array_equal(result[key], scans[key])
                for query_key, pose_key in (("t_beam_s", "pose_at_beam"), ("t_ref_s", "pose_at_ref")):
                    query = scans[query_key]
                    expected = np.stack([np.interp(query, times, component) for component in knots.T], axis=-1)
                    np.testing.assert_allclose(result[pose_key], expected, rtol=0, atol=1e-12)

    def test_error_table_contains_clean_and_paired_noisy_runs(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "errors.csv"
            self.run_script("run_pose_interpolation.py", "evaluate", "--output", output)
            with output.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 56)
        noisy = [row for row in rows if int(row["trial_id"]) >= 0]
        self.assertEqual({(row["trial_id"], row["rate_hz"]) for row in noisy},
                         {("0", "4"), ("0", "8"), ("1", "4"), ("1", "8")})
        for trial in ("0", "1"):
            self.assertEqual(len({row["trial_seed"] for row in noisy if row["trial_id"] == trial}), 1)
        self.assertTrue(all(int(row["query_count"]) == 5760 for row in noisy))
        clean_linear = next(row for row in rows if row["method"] == "linear" and row["rate_hz"] == "4"
                            and row["scope"] == "beam" and row["trial_id"] == "-1")
        with np.load(PROJECT_DIR / "data/experiment/pose_samples.npz") as samples, np.load(
            PROJECT_DIR / "data/experiment/ground_truth.npz"
        ) as truth, np.load(PROJECT_DIR / "data/experiment/lidar_scans.npz") as scans:
            queries = scans["t_beam_s"]
            expected = np.stack([
                np.interp(queries, samples["times_s"][::4], values)
                for values in samples["pose_clean"][::4].T
            ], axis=-1)
            errors = expected - truth["pose_at_beam"]
        self.assertAlmostEqual(float(clean_linear["position_rmse_m"]), np.sqrt(np.mean(np.sum(errors[..., :2]**2, axis=-1))))
        self.assertAlmostEqual(float(clean_linear["heading_rmse_rad"]), np.sqrt(np.mean(errors[..., 2]**2)))

    def test_room_comparison_can_be_exported_as_pdf(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "frame.pdf"
            self.run_script("plot_joint_scan.py", "--frame", 6, "--output", output)
            self.assertTrue(output.read_bytes().startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()
