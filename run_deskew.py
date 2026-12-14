"""C 组：运行几何闭环与点云运动补偿，保存逐帧和全场景指标。"""

import argparse
import csv
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from deskew import (
    CLOUD_METHODS,
    INTERPOLATION_METHODS,
    deskew,
    deskew_from_poses,
    deskew_truth,
    improvement_pct,
    raw_cloud,
    score_cloud,
    valid_mask,
)
from make_sample_scan import MAX_RANGE_M, simulate_frame
from pose_interpolation import fit_pose_interpolator
from robot_model import robot_pose, world_to_local
from run_joint_simulation import FIRST_SCAN_S
from run_pose_interpolation import select_knots


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "experiment"
CONFIG_PATH = PROJECT_DIR / "configs" / "default.json"
INPUT_FILES = ("lidar_scans.npz", "pose_samples.npz", "ground_truth.npz")
GEOMETRY_TOL_M = 1e-10
TIME_TOL_S = 1e-12
METRIC_FIELDS = (
    "experiment", "suite", "case_id", "rate_hz", "trial_id", "trial_seed", "method",
    "scope", "frame_id", "n_valid", "rmse_m", "max_m", "p95_m", "improvement_pct",
)


def _field(data, name, shape, *, finite=False):
    if name not in data:
        raise ValueError(f"缺少字段 {name}。")
    values = np.asarray(data[name])
    if values.shape != shape:
        raise ValueError(f"{name} 的形状为 {values.shape}，预期 {shape}。")
    if finite and not np.all(np.isfinite(values)):
        raise ValueError(f"{name} 必须有限。")
    return values


def _ids(data, name, count):
    ids = _field(data, name, (count,))
    if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.unique(ids).size != count:
        raise ValueError(f"{name} 必须是互不重复的非负整数。")
    return ids


def validate_dataset(scans, truth):
    """校验 A 的多帧数据合同，返回扫描与真值共同的有效掩码。"""
    points = np.asarray(scans["q_lidar"])
    if points.ndim != 3 or points.shape[-1] != 2 or not points.size:
        raise ValueError("多帧 q_lidar 须为非空的 (F,J,2) 数组。")
    frames, beams = points.shape[:2]
    for name, count in (("frame_id", frames), ("beam_id", beams)):
        if not np.array_equal(_ids(scans, name, count), _ids(truth, name, count)):
            raise ValueError(f"扫描与真值的 {name} 内容或顺序不一致。")
    beam_id = np.asarray(scans["beam_id"])
    if not np.array_equal(np.sort(beam_id), np.arange(beams)):
        raise ValueError("beam_id 必须覆盖一帧内从 0 开始的全部束号。")

    starts = _field(scans, "t_start_s", (frames,), finite=True)
    duration = _field(scans, "scan_duration_s", (), finite=True)
    beam_times = _field(scans, "t_beam_s", (frames, beams), finite=True)
    ref_times = _field(scans, "t_ref_s", (frames,), finite=True)
    if duration <= 0:
        raise ValueError("scan_duration_s 必须大于零。")
    if not np.allclose(beam_times, starts[:, None] + duration * beam_id[None, :] / beams,
                       rtol=0, atol=TIME_TOL_S):
        raise ValueError("t_beam_s 与帧起扫时间和束号不一致。")
    if not np.allclose(ref_times, starts + duration / 2, rtol=0, atol=TIME_TOL_S):
        raise ValueError("t_ref_s 必须是完整扫描窗口的中点。")

    mask = valid_mask(scans.get("valid"), (frames, beams))
    mask = mask & valid_mask(truth.get("valid"), (frames, beams))
    ranges = _field(scans, "range_m", (frames, beams))[mask]
    if not np.any(mask):
        raise ValueError("所选点云没有公共有效回波。")
    if not np.all((ranges > 0) & (ranges < MAX_RANGE_M)):
        raise ValueError(f"有效测距必须在 (0, {MAX_RANGE_M:g}) m 内。")
    for name, values in (
        ("q_lidar", points),
        ("q_world", _field(truth, "q_world", (frames, beams, 2))),
        ("q_ref_truth", _field(truth, "q_ref_truth", (frames, beams, 2))),
    ):
        if not np.all(np.isfinite(values[mask])):
            raise ValueError(f"有效回波的 {name} 必须有限。")
    _field(truth, "pose_at_beam", (frames, beams, 3), finite=True)
    _field(truth, "pose_at_ref", (frames, 3), finite=True)
    return mask


def _validate_samples(samples):
    times = np.asarray(samples["times_s"], dtype=np.float64)
    if times.ndim != 1 or times.size < 2 or not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0):
        raise ValueError("times_s 必须是有限且严格递增的位姿节点时刻。")
    clean = _field(samples, "pose_clean", (times.size, 3), finite=True)
    seeds = np.asarray(samples["trial_seed"])
    if seeds.ndim != 1 or seeds.dtype.kind not in "iu" or np.any(seeds < 0):
        raise ValueError("trial_seed 必须是一维非负整数数组。")
    noisy = _field(samples, "pose_noisy", (seeds.size, times.size, 3), finite=True)
    base_rate = _field(samples, "sample_rate_hz", ())
    rates = np.asarray(samples["pose_rates_hz"])
    if (base_rate.dtype.kind not in "iu" or base_rate <= 0 or rates.ndim != 1
            or rates.dtype.kind not in "iu" or not rates.size or np.any(rates <= 0)
            or np.unique(rates).size != rates.size or np.any(base_rate % rates != 0)):
        raise ValueError("位姿采样率须为正整数且可从母网格整步抽取。")
    if not np.allclose(np.diff(times), 1 / int(base_rate), rtol=0, atol=TIME_TOL_S):
        raise ValueError("times_s 的间隔与母网格采样率不一致。")
    return dict(times_s=times, pose_clean=clean, pose_noisy=noisy, trial_seed=seeds,
                sample_rate_hz=base_rate, pose_rates_hz=rates)


def _integer(value, name, *, minimum=0):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or value < minimum):
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数。")
    return int(value)


def _observation(scans, mask):
    # 仅把原始局部点、时间和公共有效掩码送入几何变换。
    return dict(q_lidar=scans["q_lidar"], t_beam_s=scans["t_beam_s"],
                t_ref_s=scans["t_ref_s"], valid=mask)


def run_case(scans, samples, truth, *, rate_hz, trial=None):
    """运行一个采样率和一个噪声工况，返回可直接保存的 clouds.npz 字段。"""
    mask = validate_dataset(scans, truth)
    samples = _validate_samples(samples)
    rate_hz = _integer(rate_hz, "rate_hz", minimum=1)
    if trial is not None:
        trial = _integer(trial, "trial")
    times, poses, seed = select_knots(samples, rate_hz, trial)
    observation = _observation(scans, mask)
    result: dict[str, np.ndarray | int | np.integer] = {
        name: np.array(scans[name], copy=True)
        for name in ("frame_id", "beam_id", "t_beam_s", "t_ref_s")
    }
    result.update(
        valid=mask, q_raw=raw_cloud(observation),
        rate_hz=rate_hz, trial_id=-1 if trial is None else trial,
    )
    for method in INTERPOLATION_METHODS:
        predict = fit_pose_interpolator(times, poses, method)
        result[f"q_{method}"] = deskew(observation, predict)
    result["q_truth_pose"] = deskew_truth(observation, truth)
    result["q_ref_truth"] = np.array(truth["q_ref_truth"], dtype=np.float64, copy=True)
    if seed is not None:
        result["trial_seed"] = seed
    return result


def frame_index(frame_ids, frame_id):
    indices = np.flatnonzero(np.asarray(frame_ids) == frame_id)
    if indices.size != 1:
        raise ValueError(f"找不到唯一的帧号 {frame_id}。")
    return int(indices[0])


def select_frame(scans, truth, frame_id):
    """按 ID 截取一帧并保留帧维，公共束号和其他全局字段保持原样。"""
    index = frame_index(scans["frame_id"], frame_id)
    selected_scans = dict(scans)
    selected_truth = dict(truth)
    for data, fields in (
        (selected_scans, ("frame_id", "t_start_s", "t_ref_s", "t_beam_s", "range_m", "q_lidar", "valid")),
        (selected_truth, ("frame_id", "q_world", "q_ref_truth", "pose_at_beam", "pose_at_ref", "valid")),
    ):
        for field in fields:
            if field in data:
                data[field] = data[field][index:index + 1]
    return selected_scans, selected_truth


def geometry_checks(scans, truth):
    """执行 E0 的手算、静止以及两条独立的真值闭环路径。"""
    mask = validate_dataset(scans, truth)
    errors = {}

    point = np.array([[0.0, -4.0]])
    beam = np.array([[1.0, 2.0, np.pi / 2]])
    for name, ref, expected in (
        ("manual_zero_ref", [0, 0, 0], [[5, 2]]),
        ("manual_rotated_ref", [2, 1, np.pi / 2], [[1, -3]]),
    ):
        actual = deskew_from_poses(point, beam, ref)
        errors[name] = score_cloud(actual, expected, np.ones(1, dtype=bool))["max_m"]

    fixed_pose = robot_pose(FIRST_SCAN_S)

    def stationary_pose(times):
        return np.broadcast_to(fixed_pose, np.shape(times) + (3,))

    stationary = simulate_frame(FIRST_SCAN_S, pose_at=stationary_pose)
    static_valid = np.ones_like(stationary["beam_id"], dtype=bool)
    for name, actual in (
        ("stationary_raw", raw_cloud(stationary)),
        ("stationary_compensated", deskew(stationary, stationary_pose)),
    ):
        errors[name] = score_cloud(actual, stationary["q_ref_truth"], static_valid)["max_m"]

    observation = _observation(scans, mask)
    target = truth["q_ref_truth"]
    errors["truth_pose_closure"] = score_cloud(
        deskew_truth(observation, truth), target, mask
    )["max_m"]
    # 用 A 的独立世界交点和单姿态函数复算目标，不经过 C 的逐束变换。
    world_points = np.where(mask[..., None], truth["q_world"], 0.0)
    from_world = np.stack([
        world_to_local(points, pose)
        for points, pose in zip(world_points, truth["pose_at_ref"])
    ])
    errors["world_to_reference"] = score_cloud(from_world, target, mask)["max_m"]
    checks = {name: dict(max_point_error_m=error, passed=error <= GEOMETRY_TOL_M)
              for name, error in errors.items()}
    return dict(
        experiment="E0", threshold_m=GEOMETRY_TOL_M,
        frame_ids=np.asarray(scans["frame_id"]).tolist(), n_valid=int(mask.sum()),
        passed=all(check["passed"] for check in checks.values()), checks=checks,
    )


def case_id(rate_hz, trial_id):
    prefix = "clean" if trial_id == -1 else f"trial_{trial_id:02d}"
    return f"{prefix}_{rate_hz:02d}hz"


def metric_rows(clouds, suite):
    """汇总每帧和全部有效点的指标。全局 RMSE、P95 均从逐点误差重算。"""
    rate, trial = int(clouds["rate_hz"]), int(clouds["trial_id"])
    common = dict(
        experiment="E4" if trial == -1 else "E4_noisy", suite=suite,
        case_id=case_id(rate, trial), rate_hz=rate, trial_id=trial,
        trial_seed="" if trial == -1 else int(clouds["trial_seed"]),
    )
    if not np.any(clouds["valid"]):
        raise ValueError("全场景没有公共有效回波。")
    scopes: list[tuple[str, int | str, int | slice]] = [
        ("frame", int(frame), index) for index, frame in enumerate(clouds["frame_id"])
    ]
    scopes.append(("all", "", slice(None)))
    rows = []
    for scope, frame, index in scopes:
        valid, truth = clouds["valid"][index], clouds["q_ref_truth"][index]
        raw = score_cloud(clouds["q_raw"][index], truth, valid)
        for method in CLOUD_METHODS:
            scores = raw if method == "raw" else score_cloud(clouds[f"q_{method}"][index], truth, valid)
            rows.append(dict(
                **common, method=method, scope=scope, frame_id=frame, **scores,
                improvement_pct=improvement_pct(raw["rmse_m"], scores["rmse_m"]),
            ))
    return rows


def _read_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or not isinstance(config.get("deskew"), dict):
        raise ValueError("配置文件须包含 deskew 对象。")
    settings = config["deskew"]
    baseline = _integer(settings.get("baseline_rate_hz"), "baseline_rate_hz", minimum=1)
    frame = _integer(settings.get("plot_frame_id"), "plot_frame_id")
    rates = settings.get("rates_hz")
    if not isinstance(rates, list) or not rates:
        raise ValueError("rates_hz 须为非空的采样率列表。")
    rates = [_integer(rate, "rates_hz 中的采样率", minimum=1) for rate in rates]
    if len(set(rates)) != len(rates):
        raise ValueError("rates_hz 中有重复采样率。")
    return dict(baseline_rate_hz=baseline, rates_hz=rates, plot_frame_id=frame)


def _load_inputs(data_dir, output):
    """默认输入全缺时完整重建；其余情况下要求三个 NPZ 同时存在。"""
    explicit = data_dir is not None
    directory = DATA_DIR if not explicit else Path(data_dir).resolve()
    source = "existing"
    if output == directory or output == DATA_DIR:
        raise ValueError("输出目录须与 A 的输入目录分开。")
    missing = [name for name in INPUT_FILES if not (directory / name).is_file()]
    if missing:
        if explicit or len(missing) != len(INPUT_FILES):
            command = shlex.join(["python", "run_joint_simulation.py", "--output-dir", str(directory)])
            raise ValueError(f"{directory} 缺少 {', '.join(missing)}。完整重建命令为 {command}")
        directory = output / "inputs"
        subprocess.run(
            [sys.executable, str(PROJECT_DIR / "run_joint_simulation.py"), "--output-dir", str(directory)],
            cwd=PROJECT_DIR, check=True, env={**os.environ, "MPLBACKEND": "Agg"},
        )
        source = "generated"
    inputs = []
    for name in INPUT_FILES:
        with np.load(directory / name, allow_pickle=False) as data:
            inputs.append(dict(data))
    return directory, source, *inputs


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_revision():
    try:
        result = subprocess.run(
            ["git", "-C", str(PROJECT_DIR), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _relative_to_project(path):
    return os.path.relpath(path, PROJECT_DIR)


def _manifest(args, config, directory, source, scans, samples, cases):
    return dict(
        schema_version=1,
        suite=args.suite,
        git_revision=_git_revision(),
        source_sha256={name: _sha256(PROJECT_DIR / name) for name in (
            "deskew.py", "run_deskew.py", "plot_deskew.py", "pose_interpolation.py",
            "run_pose_interpolation.py", "robot_model.py", "room_scene.py",
            "make_sample_scan.py", "run_joint_simulation.py",
        )},
        software=dict(python=platform.python_version(), numpy=np.__version__, matplotlib=version("matplotlib")),
        command=shlex.join(["python", os.path.relpath(Path(__file__).resolve(), Path.cwd()), *sys.argv[1:]]),
        working_directory=_relative_to_project(Path.cwd()),
        effective_config=config,
        config_path=_relative_to_project(args.config),
        dataset=dict(
            source=source, directory=_relative_to_project(directory),
            project_default_trajectory="A fixed trajectory (0-12 s), without motion multipliers",
            node_time_range_s=[float(samples["times_s"][0]), float(samples["times_s"][-1])],
            frame_ids=np.asarray(scans["frame_id"]).tolist(),
            beams_per_frame=int(scans["beam_id"].size),
            scan_duration_s=float(scans["scan_duration_s"]),
            input_sha256={name: _sha256(directory / name) for name in INPUT_FILES},
        ),
        metrics="metrics.csv",
        checks="checks.json",
        cases=cases,
    )


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _save_results(args, output, config, directory, source, scans, samples, checks, case_results):
    from plot_deskew import plot_frame

    # 所有工况与图件写入临时目录后再发布，避免计算或绘图失败导致结果表只写了一部分。
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".deskew-", dir=output) as temporary:
        staging = Path(temporary)
        all_rows, cases = [], []
        for clouds in case_results:
            rate, trial = int(clouds["rate_hz"]), int(clouds["trial_id"])
            name = case_id(rate, trial)
            folder = staging / name
            folder.mkdir()
            cloud_path = folder / "clouds.npz"
            plot_path = folder / f"overlay_frame_{config['plot_frame_id']:02d}.pdf"
            np.savez_compressed(cloud_path, **clouds)
            plot_frame(cloud_path, config["plot_frame_id"], plot_path)
            all_rows.extend(metric_rows(clouds, args.suite))
            cases.append(dict(
                case_id=name, rate_hz=rate, trial_id=trial,
                trial_seed=None if trial == -1 else int(clouds["trial_seed"]),
                clouds=str(cloud_path.relative_to(staging)),
                overlay_pdf=str(plot_path.relative_to(staging)),
            ))

        with (staging / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=METRIC_FIELDS)
            writer.writeheader()
            writer.writerows(all_rows)
        _write_json(staging / "checks.json", checks)
        _write_json(staging / "manifest.json", _manifest(
            args, config, directory, source, scans, samples, cases
        ))

        # 仅替换本次生成的文件，汇总表覆盖写入，manifest 最后发布。
        files = [staging / case[key] for case in cases for key in ("clouds", "overlay_pdf")]
        files.extend(staging / name for name in ("metrics.csv", "checks.json", "manifest.json"))
        for path in files:
            destination = output / path.relative_to(staging)
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.replace(destination)
    return all_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="JSON 配置文件")
    parser.add_argument("--suite", choices=("smoke", "core", "full"), default="core")
    parser.add_argument("--data-dir", type=Path, help="A 组 NPZ 输入目录，缺省使用 data/experiment/")
    parser.add_argument("--out", type=Path, help="结果目录")
    parser.add_argument("--frame", type=int, help="出图帧号，smoke 同时改变计算帧")
    parser.add_argument("--rate", type=int, help="覆盖 smoke/core 的位姿采样率 (Hz)")
    parser.add_argument("--trial", type=int, help="已有含噪试验编号，缺省使用干净节点")
    args = parser.parse_args()

    try:
        config = _read_config(args.config)
        if args.suite == "full" and args.rate is not None:
            raise ValueError("--suite full 与 --rate 不能同时使用。")
        if args.rate is not None:
            config["baseline_rate_hz"] = _integer(args.rate, "--rate", minimum=1)
        if args.frame is not None:
            config["plot_frame_id"] = _integer(args.frame, "--frame")
        if args.trial is not None:
            _integer(args.trial, "--trial")
        output = args.out
        if output is None:
            output = PROJECT_DIR / "results" / "c" / args.suite
            if args.trial is not None:
                output = output.with_name(f"{args.suite}_trial_{args.trial:02d}")
        output = output.resolve()
        rates = config["rates_hz"] if args.suite == "full" else [config["baseline_rate_hz"]]
        config.update(run_rates_hz=rates, trial_id=-1 if args.trial is None else args.trial)

        directory, source, scans, samples, truth = _load_inputs(args.data_dir, output)
        validate_dataset(scans, truth)
        frame_index(scans["frame_id"], config["plot_frame_id"])
        if args.suite == "smoke":
            scans, truth = select_frame(scans, truth, config["plot_frame_id"])

        checks = geometry_checks(scans, truth)
        if not checks["passed"]:
            output.mkdir(parents=True, exist_ok=True)
            diagnostic = "checks_failed.json" if (output / "manifest.json").exists() else "checks.json"
            _write_json(output / diagnostic, checks)
            failed = ", ".join(f"{name}={check['max_point_error_m']:.3e} m"
                               for name, check in checks["checks"].items() if not check["passed"])
            raise ValueError(f"E0 闭环超出 {GEOMETRY_TOL_M:.1e} m，{failed}。详见 {output / diagnostic}")
        case_results = [
            run_case(scans, samples, truth, rate_hz=rate, trial=args.trial) for rate in rates
        ]
        rows = _save_results(args, output, config, directory, source, scans, samples, checks, case_results)
        largest = max(check["max_point_error_m"] for check in checks["checks"].values())
        print(f"E0 验收通过，最大点误差 {largest:.3e} m")
        print(f"{args.suite}，计算 {len(scans['frame_id'])} 帧，出图帧号 {config['plot_frame_id']}")
        for row in rows:
            if row["scope"] == "all":
                print(f"{row['case_id']} {row['method']:>10}  N={row['n_valid']}  RMSE={row['rmse_m']:.9g} m")
        print(f"已保存 {len(rows)} 条指标及点云、图件至 {output}")
    except (OSError, KeyError, ValueError, TypeError, RuntimeError, np.linalg.LinAlgError,
            BadZipFile, EOFError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"补偿实验失败：{error}\n")


if __name__ == "__main__":
    main()
