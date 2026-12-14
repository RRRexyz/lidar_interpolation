"""C 组几何、A/B 接口、指标以及命令行复跑自测。"""

import csv
import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from check_scan_walls import nearest_intersection
from deskew import (
    CLOUD_METHODS,
    INTERPOLATION_METHODS,
    deskew,
    deskew_from_poses,
    deskew_truth,
    improvement_pct,
    raw_cloud,
    score_cloud,
)
from pose_interpolation import fit_pose_interpolator
from robot_model import local_to_world, world_to_local
from room_scene import build_scene
from run_deskew import GEOMETRY_TOL_M, METRIC_FIELDS, geometry_checks, metric_rows, run_case, select_frame
from run_joint_simulation import generate_pose_samples, generate_scans
from run_pose_interpolation import export_poses, select_knots


PROJECT_DIR = Path(__file__).resolve().parent
FRAME_ID = 10


def max_point_error(actual, expected):
    return float(np.linalg.norm(actual - expected, axis=-1).max())


class DeskewGeometryTests(unittest.TestCase):
    def test_manual_rotation_translation(self):
        q = np.array([[0.0, -4.0]])
        beam = np.array([[1.0, 2.0, np.pi / 2]])
        for ref, expected in (([0, 0, 0], [[5, 2]]), ([2, 1, np.pi / 2], [[1, -3]])):
            with self.subTest(ref=ref):
                output = deskew_from_poses(q, beam, ref)
                self.assertEqual(output.shape, (1, 2))
                self.assertLessEqual(max_point_error(output, expected), GEOMETRY_TOL_M)
        np.testing.assert_array_equal(q, [[0, -4]])
        raw = raw_cloud(dict(q_lidar=q))
        self.assertFalse(np.shares_memory(q, raw))

    def test_batch_and_single_frame_agree_with_scalar_transforms(self):
        q = np.array([[[1., 2.], [-2., 1.]], [[3., -1.], [2., 2.]]])
        beam = np.array([[[1., 2., 0.2], [2., 3., 0.5]], [[3., 2., -0.1], [2., 1., 0.9]]])
        ref = np.array([[3., -2., 0.6], [-1., 3., 1.1]])
        given = [value.copy() for value in (q, beam, ref)]
        batch = deskew_from_poses(q, beam, ref)
        for k in range(len(q)):
            expected = np.array([world_to_local(local_to_world(point, pose), ref[k])
                                 for point, pose in zip(q[k], beam[k])])
            self.assertLessEqual(max_point_error(batch[k], expected), GEOMETRY_TOL_M)
            self.assertLessEqual(max_point_error(batch[k], deskew_from_poses(q[k], beam[k], ref[k])),
                                 GEOMETRY_TOL_M)
        for before, after in zip(given, (q, beam, ref)):
            np.testing.assert_array_equal(before, after)

    def test_masked_nonfinite_points_keep_their_slots(self):
        q = np.array([[1., 2.], [np.nan, np.inf]])
        beam, ref = np.zeros((2, 3)), np.zeros(3)
        valid = np.array([True, False])
        transformed = deskew_from_poses(q, beam, ref, valid=valid)
        np.testing.assert_array_equal(transformed[0], q[0])
        self.assertTrue(np.isnan(transformed[1]).all())
        with self.assertRaisesRegex(ValueError, "q_lidar"):
            deskew_from_poses(q, beam, ref)
        with self.assertRaisesRegex(ValueError, "valid"):
            deskew_from_poses(q, beam, ref, valid=[1, 0])
        with self.assertRaisesRegex(ValueError, "形状"):
            deskew_from_poses(q[None], beam[None], ref, valid=valid[None])
        with self.assertRaisesRegex(ValueError, "有限"):
            deskew_from_poses(q, beam, [0, 0, np.nan], valid=valid)

    def test_score_mask_p95_and_improvement(self):
        truth = np.zeros((3, 2))
        est = np.array([[0., 0.], [3., 4.], [1000., 1000.]])
        score = score_cloud(est, truth, np.array([True, True, False]))
        self.assertEqual(score["n_valid"], 2)
        self.assertAlmostEqual(score["rmse_m"], np.sqrt(12.5))
        self.assertEqual(score["max_m"], 5.0)
        self.assertEqual(score["p95_m"], 4.75)
        self.assertEqual(improvement_pct(0, 0), "NA")
        self.assertEqual(improvement_pct(1e-12, 1.0), "NA")
        self.assertEqual(improvement_pct(2.0, 3.0), -50.0)
        self.assertEqual(score_cloud(est, truth, np.zeros(3, dtype=bool)),
                         dict(n_valid=0, rmse_m="NA", max_m="NA", p95_m="NA"))
        est[0] = np.nan
        with self.assertRaisesRegex(ValueError, "有限"):
            score_cloud(est, truth, np.ones(3, dtype=bool))

    def test_global_score_uses_points_with_unequal_frame_counts(self):
        truth = np.zeros((2, 3, 2))
        est = truth.copy()
        est[..., 0] = [[2, 100, 100], [4, 4, 100]]
        mask = np.array([[True, False, False], [True, True, False]])
        self.assertAlmostEqual(score_cloud(est, truth, mask)["rmse_m"], np.sqrt((4 + 16 + 16) / 3))
        self.assertNotAlmostEqual(score_cloud(est, truth, mask)["rmse_m"], (2 + 4) / 2)


class DeskewIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 从 A 的当前程序独立生成固定测试输入，测试不依赖本地缓存的 NPZ。
        cls.scans, cls.truth = generate_scans()
        cls.samples = generate_pose_samples()
        cls.fixture = TemporaryDirectory()
        cls.addClassCleanup(cls.fixture.cleanup)
        cls.data_dir = Path(cls.fixture.name)
        for name, data in (("lidar_scans", cls.scans), ("ground_truth", cls.truth),
                           ("pose_samples", cls.samples)):
            np.savez_compressed(cls.data_dir / f"{name}.npz", **data)

    def test_e0_static_truth_and_independent_world_closure(self):
        checks = geometry_checks(self.scans, self.truth)
        self.assertTrue(checks["passed"], checks)
        self.assertEqual(checks["n_valid"], 5760)
        self.assertLessEqual(max(check["max_point_error_m"] for check in checks["checks"].values()),
                             GEOMETRY_TOL_M)
        actual = deskew_truth(self.scans, self.truth)
        self.assertLessEqual(max_point_error(actual, self.truth["q_ref_truth"]), GEOMETRY_TOL_M)
        for k in range(len(self.scans["frame_id"])):
            expected = world_to_local(self.truth["q_world"][k], self.truth["pose_at_ref"][k])
            self.assertLessEqual(max_point_error(actual[k], expected), GEOMETRY_TOL_M)

    def test_independent_ray_intersections_and_reference_times(self):
        k = int(np.flatnonzero(self.scans["frame_id"] == FRAME_ID)[0])
        np.testing.assert_allclose(self.scans["t_beam_s"][k, [0, 180, 359]], [7.13, 7.22, 7.3095],
                                   atol=1e-12, rtol=0)
        self.assertAlmostEqual(float(self.scans["t_ref_s"][k]), 7.22)
        scene = build_scene()
        for j in (0, 180, 359):
            pose = self.truth["pose_at_beam"][k, j]
            angle = pose[2] + self.scans["azimuth_rad"][j]
            direction = np.array([np.cos(angle), np.sin(angle)])
            distance = nearest_intersection(pose[:2], direction, *scene)
            self.assertAlmostEqual(distance, self.scans["range_m"][k, j], places=9)
            np.testing.assert_allclose(pose[:2] + distance * direction, self.truth["q_world"][k, j],
                                       atol=1e-9, rtol=0)

    def test_clean_reference_numbers_and_midpoint_identity(self):
        clouds = run_case(self.scans, self.samples, self.truth, rate_hz=4)
        expected = {
            "raw": (0.161297426158, 0.131517506283),
            "linear": (0.004463860006, 0.003463661837),
            "lagrange": (0.000068477410, 0.000048558350),
            "natural": (0.000009574565, 0.000006586619),
        }
        np.testing.assert_array_equal(clouds["frame_id"], self.scans["frame_id"])
        np.testing.assert_array_equal(clouds["beam_id"], self.scans["beam_id"])
        self.assertTrue(clouds["valid"].all())
        one_scan, one_truth = select_frame(self.scans, self.truth, FRAME_ID)
        single = run_case(one_scan, self.samples, one_truth, rate_hz=4)
        for method in CLOUD_METHODS:
            with self.subTest(method=method):
                point = clouds[f"q_{method}"]
                self.assertEqual(point.shape, (16, 360, 2))
                self.assertLessEqual(max_point_error(point[:, 180], clouds["q_raw"][:, 180]),
                                     GEOMETRY_TOL_M)
                self.assertLessEqual(max_point_error(single[f"q_{method}"][0], point[FRAME_ID]),
                                     GEOMETRY_TOL_M)
                errors = np.linalg.norm(point - clouds["q_ref_truth"], axis=-1)
                if method in expected:
                    values = np.sqrt([np.mean(errors[FRAME_ID]**2), np.mean(errors**2)])
                    np.testing.assert_allclose(values, expected[method], atol=1e-10, rtol=0)
                else:
                    self.assertLessEqual(errors.max(), GEOMETRY_TOL_M)

    def test_b_export_alignment_and_truth_free_prediction(self):
        observation = {key: self.scans[key] for key in ("q_lidar", "t_beam_s", "t_ref_s")}
        times, poses, _ = select_knots(self.samples, 4, None)
        self.assertEqual(len(times), 49)
        with TemporaryDirectory() as temporary:
            for method in INTERPOLATION_METHODS:
                with self.subTest(method=method):
                    path = export_poses(self.data_dir, Path(temporary) / f"{method}.npz", method, 4, None)
                    predict = fit_pose_interpolator(times, poses, method)
                    direct = deskew(observation, predict)
                    with np.load(path, allow_pickle=False) as exported:
                        for key in ("frame_id", "beam_id", "t_beam_s", "t_ref_s"):
                            np.testing.assert_array_equal(exported[key], self.scans[key])
                        np.testing.assert_array_equal(exported["pose_at_beam"], predict(observation["t_beam_s"]))
                        np.testing.assert_array_equal(exported["pose_at_ref"], predict(observation["t_ref_s"]))
                        via_export = deskew_from_poses(
                            observation["q_lidar"], exported["pose_at_beam"], exported["pose_at_ref"]
                        )
                        self.assertLessEqual(max_point_error(direct, via_export), GEOMETRY_TOL_M)
                        for k in (0, FRAME_ID, 15):
                            for j in (0, 180, 359):
                                world = local_to_world(observation["q_lidar"][k, j], exported["pose_at_beam"][k, j])
                                expected = world_to_local(world, exported["pose_at_ref"][k])
                                self.assertLessEqual(np.linalg.norm(direct[k, j] - expected), GEOMETRY_TOL_M)
                    shifted = deskew(observation, lambda t: predict(t) + [1, -2, 0])
                    self.assertLessEqual(max_point_error(shifted, direct), GEOMETRY_TOL_M)

    def test_error_propagation_bound_with_wrapped_angle_difference(self):
        observation = {key: self.scans[key] for key in ("q_lidar", "t_beam_s", "t_ref_s")}
        for rate, trial in ((4, None), (8, 0)):
            times, poses, _ = select_knots(self.samples, rate, trial)
            for method in INTERPOLATION_METHODS:
                with self.subTest(rate=rate, trial=trial, method=method):
                    predict = fit_pose_interpolator(times, poses, method)
                    beam_delta = predict(observation["t_beam_s"]) - self.truth["pose_at_beam"]
                    ref_delta = predict(observation["t_ref_s"]) - self.truth["pose_at_ref"]
                    beam_yaw_delta = beam_delta[..., 2]
                    ref_yaw_delta = ref_delta[:, 2]
                    beam_angle = np.abs(np.arctan2(np.sin(beam_yaw_delta), np.cos(beam_yaw_delta)))
                    ref_angle = np.abs(np.arctan2(np.sin(ref_yaw_delta), np.cos(ref_yaw_delta)))
                    bound = (
                        np.linalg.norm(beam_delta[..., :2], axis=-1)
                        + np.linalg.norm(ref_delta[:, :2], axis=-1)[:, None]
                        + self.scans["range_m"] * beam_angle
                        + np.linalg.norm(self.truth["q_ref_truth"], axis=-1) * ref_angle[:, None]
                    )
                    errors = np.linalg.norm(deskew(observation, predict) - self.truth["q_ref_truth"], axis=-1)
                    self.assertLessEqual(float((errors - bound).max()), GEOMETRY_TOL_M)

    def test_common_mask_and_empty_frame_metrics(self):
        scan_mask = np.ones((16, 360), dtype=bool)
        scan_mask[0] = False
        truth_mask = np.ones_like(scan_mask)
        truth_mask[1, 3] = False
        scans = dict(self.scans, valid=scan_mask)
        truth = dict(self.truth, valid=truth_mask)
        common = scan_mask & truth_mask
        scans["q_lidar"] = np.where(common[..., None], scans["q_lidar"], np.nan)
        scans["range_m"] = np.where(common, scans["range_m"], np.nan)
        truth["q_ref_truth"] = np.where(common[..., None], truth["q_ref_truth"], np.nan)
        clouds = run_case(scans, self.samples, truth, rate_hz=4)
        np.testing.assert_array_equal(clouds["valid"], common)
        for method in CLOUD_METHODS:
            self.assertTrue(np.isnan(clouds[f"q_{method}"][~common]).all())
        rows = metric_rows(clouds, "core")
        self.assertEqual(len(rows), 85)
        for row in rows:
            if row["frame_id"] == 0:
                self.assertEqual(row["n_valid"], 0)
                self.assertTrue(all(row[key] == "NA" for key in ("rmse_m", "max_m", "p95_m", "improvement_pct")))
            if row["scope"] == "all":
                self.assertEqual(row["n_valid"], 5760 - 361)
        with self.assertRaisesRegex(ValueError, "没有公共有效"):
            run_case(dict(scans, valid=np.zeros_like(common)), self.samples, truth, rate_hz=4)

    def test_mismatched_invalid_and_out_of_range_inputs(self):
        duplicated = self.scans["frame_id"].copy()
        duplicated[1] = duplicated[0]
        bad_points = self.scans["q_lidar"].copy()
        bad_points[0, 0, 0] = np.nan
        bad_times = self.samples["times_s"].copy()
        bad_times[1] = bad_times[0]
        cases = [
            (self.scans, self.samples, dict(self.truth, beam_id=self.truth["beam_id"][::-1]), "beam_id"),
            (dict(self.scans, frame_id=duplicated), self.samples, self.truth, "frame_id"),
            (dict(self.scans, q_lidar=bad_points), self.samples, self.truth, "q_lidar"),
            (dict(self.scans, q_lidar=self.scans["q_lidar"][..., :1]), self.samples, self.truth, "q_lidar"),
            (dict(self.scans, t_ref_s=self.scans["t_ref_s"] - 0.00025), self.samples, self.truth, "t_ref_s"),
            (dict(self.scans, t_beam_s=self.scans["t_beam_s"] + 1e-5), self.samples, self.truth, "t_beam_s"),
            (self.scans, dict(self.samples, times_s=bad_times), self.truth, "times_s"),
            (self.scans, dict(self.samples, times_s=self.samples["times_s"] + 20), self.truth, "查询时刻"),
        ]
        for scans, samples, truth, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                run_case(scans, samples, truth, rate_hz=4)
        for rate, trial in ((3, None), (4, 24), (4, -1), (4.0, None)):
            with self.subTest(rate=rate, trial=trial), self.assertRaises(ValueError):
                run_case(self.scans, self.samples, self.truth, rate_hz=rate, trial=trial)

    def _run(self, script, *arguments, cwd=PROJECT_DIR, success=True):
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", script, *map(str, arguments)],
            cwd=cwd, env={**os.environ, "MPLBACKEND": "Agg"},
            capture_output=True, text=True, encoding="utf-8",
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertNotIn("验收通过", result.stdout)
        return result

    def _check_results(self, output, rates, count, frame, trial=-1):
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        checks = json.loads((output / "checks.json").read_text(encoding="utf-8"))
        self.assertTrue(checks["passed"])
        self.assertEqual(checks["n_valid"], count * 360)
        with (output / "metrics.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fieldnames = reader.fieldnames
            if fieldnames is None:
                self.fail("metrics.csv 缺少表头。")
            self.assertEqual(tuple(fieldnames), METRIC_FIELDS)
            rows = list(reader)
        self.assertEqual(len(rows), len(rates) * 5 * (count + 1))
        self.assertEqual([case["rate_hz"] for case in manifest["cases"]], list(rates))
        self.assertEqual({int(row["trial_id"]) for row in rows}, {trial})
        self.assertEqual(len({(row["case_id"], row["method"], row["scope"], row["frame_id"]) for row in rows}), len(rows))
        for case in manifest["cases"]:
            self.assertTrue((output / case["overlay_pdf"]).read_bytes().startswith(b"%PDF-"))
            with np.load(output / case["clouds"], allow_pickle=False) as clouds:
                self.assertEqual(clouds["q_raw"].shape, (count, 360, 2))
                self.assertTrue(clouds["valid"].all())
                self.assertIn(frame, clouds["frame_id"])
                if count == 1:
                    np.testing.assert_array_equal(clouds["frame_id"], [frame])
                if trial >= 0:
                    seed = int(self.samples["trial_seed"][trial])
                    self.assertEqual(int(clouds["trial_seed"]), seed)
                    self.assertEqual(case["trial_seed"], seed)
                    self.assertEqual({row["trial_seed"] for row in rows}, {str(seed)})
                else:
                    self.assertNotIn("trial_seed", clouds.files)
                for row in rows:
                    if row["case_id"] == case["case_id"] and row["scope"] == "all":
                        score = score_cloud(clouds[f"q_{row['method']}"], clouds["q_ref_truth"], clouds["valid"])
                        self.assertEqual(int(row["n_valid"]), count * 360)
                        self.assertAlmostEqual(float(row["rmse_m"]), score["rmse_m"], places=14)
        return manifest

    def test_cli_smoke_core_full_noise_and_replot(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            for suite, rates, count in (("smoke", [4], 1), ("core", [4], 16), ("full", [2, 4, 8, 16], 16)):
                with self.subTest(suite=suite):
                    output = base / suite
                    self._run("run_deskew.py", "--suite", suite, "--data-dir", self.data_dir, "--out", output)
                    self._check_results(output, rates, count, FRAME_ID)
            core = base / "core"
            before = (core / "metrics.csv").read_bytes()
            cloud_path = core / "clean_04hz" / "clouds.npz"
            with np.load(cloud_path, allow_pickle=False) as clouds:
                before_cloud = dict(clouds)
            self._run("run_deskew.py", "--suite", "core", "--data-dir", self.data_dir, "--out", core)
            self.assertEqual((core / "metrics.csv").read_bytes(), before)
            with np.load(cloud_path, allow_pickle=False) as clouds:
                for key in before_cloud:
                    np.testing.assert_array_equal(clouds[key], before_cloud[key])
            self._run("plot_deskew.py", "--clouds", cloud_path, "--frame", FRAME_ID,
                      "--output", base / "independent.pdf")
            self.assertTrue((base / "independent.pdf").read_bytes().startswith(b"%PDF-"))
            noisy = base / "noisy"
            self._run("run_deskew.py", "--suite", "core", "--rate", 8, "--trial", 0, "--frame", 6,
                      "--data-dir", self.data_dir, "--out", noisy)
            self._check_results(noisy, [8], 16, 6, trial=0)

    def test_config_overrides_and_cli_failures(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            config = base / "config.json"
            config.write_text(json.dumps({"deskew": {"baseline_rate_hz": 2, "rates_hz": [2, 16],
                                                      "plot_frame_id": 6}}), encoding="utf-8")
            output = base / "override"
            self._run("run_deskew.py", "--suite", "smoke", "--config", config, "--rate", 8, "--frame", 10,
                      "--data-dir", self.data_dir, "--out", output)
            self._check_results(output, [8], 1, 10)
            for args, message in (
                (("--suite", "full", "--rate", 4), "--rate"),
                (("--frame", 99), "帧号"),
                (("--trial", 24), "试验编号"),
            ):
                result = self._run("run_deskew.py", *args, "--data-dir", self.data_dir,
                                   "--out", base / "failed", success=False)
                self.assertIn(message, result.stderr)
                self.assertFalse((base / "failed" / "manifest.json").exists())
            partial = base / "partial"
            partial.mkdir()
            shutil.copyfile(self.data_dir / "lidar_scans.npz", partial / "lidar_scans.npz")
            result = self._run("run_deskew.py", "--data-dir", partial, "--out", base / "failed", success=False)
            self.assertIn("pose_samples.npz", result.stderr)
            self.assertIn("ground_truth.npz", result.stderr)
            self.assertIn("run_joint_simulation.py", result.stderr)
            np.savez_compressed(partial / "pose_samples.npz", **self.samples)
            np.savez_compressed(partial / "ground_truth.npz",
                                **dict(self.truth, q_ref_truth=self.truth["q_ref_truth"] + [1, 0]))
            result = self._run("run_deskew.py", "--data-dir", partial, "--out", base / "failed", success=False)
            self.assertIn("E0", result.stderr)
            self.assertFalse((base / "failed" / "manifest.json").exists())
            checks = json.loads((base / "failed" / "checks.json").read_text(encoding="utf-8"))
            self.assertFalse(checks["passed"])

    def test_clean_copy_generates_complete_inputs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for path in PROJECT_DIR.glob("*.py"):
                shutil.copy2(path, root / path.name)
            shutil.copytree(PROJECT_DIR / "configs", root / "configs")
            self._run("run_deskew.py", "--suite", "core", "--out", "results/c/core", cwd=root)
            output = root / "results/c/core"
            manifest = self._check_results(output, [4], 16, FRAME_ID)
            self.assertEqual(manifest["dataset"]["source"], "generated")
            self.assertFalse((root / "data" / "experiment").exists())
            for name in ("lidar_scans.npz", "pose_samples.npz", "ground_truth.npz"):
                self.assertTrue((output / "inputs" / name).is_file())


if __name__ == "__main__":
    unittest.main()
