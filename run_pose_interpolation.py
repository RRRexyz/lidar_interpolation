"""从 A 组数据导出估计位姿，或生成 B 组报告的位姿误差表。"""

import argparse
import csv
from pathlib import Path

import numpy as np

from pose_interpolation import METHODS, fit_pose_interpolator


DATA_ROOT = Path(__file__).resolve().parent / "data"
PAIRED_RATES = (4, 8)
PAIRED_TRIALS = (0, 1)


def select_knots(samples, rate, trial):
    base_rate = int(samples["sample_rate_hz"])
    if rate <= 0 or rate not in samples["pose_rates_hz"] or base_rate % rate:
        raise ValueError(f"位姿采样率须为 {samples['pose_rates_hz'].tolist()} 中的整数。")
    stride = base_rate // rate
    if trial is None:
        return samples["times_s"][::stride], samples["pose_clean"][::stride], None
    if not 0 <= trial < len(samples["trial_seed"]):
        raise ValueError(f"试验编号须在 0 至 {len(samples['trial_seed']) - 1} 之间。")
    return samples["times_s"][::stride], samples["pose_noisy"][trial, ::stride], samples["trial_seed"][trial]


def export_poses(data_dir, output, method, rate, trial):
    with np.load(data_dir / "pose_samples.npz") as samples, np.load(data_dir / "lidar_scans.npz") as scans:
        times, poses, seed = select_knots(samples, rate, trial)
        pose_at = fit_pose_interpolator(times, poses, method)
        result = {key: scans[key] for key in ("frame_id", "beam_id", "t_beam_s", "t_ref_s")}
        result.update(pose_at_beam=pose_at(result["t_beam_s"]), pose_at_ref=pose_at(result["t_ref_s"]),
                      method=method, rate_hz=rate, trial_id=-1 if trial is None else trial)
        if seed is not None:
            result["trial_seed"] = seed

    output = output.with_suffix(".npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result)
    return output


def _error_row(times, expected, pose_at, *, method, rate, trial, seed, slopes, scope):
    estimated = pose_at(times)
    if estimated.shape != expected.shape:
        raise ValueError(f"{scope} 的查询时刻和真值位姿形状不匹配。")
    difference = estimated - expected
    position_squared = np.sum(difference[..., :2] ** 2, axis=-1)
    heading_squared = difference[..., 2] ** 2
    return dict(
        method=method, rate_hz=rate, step_s=1 / rate,
        trial_id=-1 if trial is None else trial, trial_seed="" if seed is None else int(seed),
        endpoint_slopes=slopes, scope=scope, query_count=times.size,
        position_rmse_m=float(np.sqrt(np.mean(position_squared))),
        heading_rmse_rad=float(np.sqrt(np.mean(heading_squared))),
        position_max_m=float(np.sqrt(np.max(position_squared))),
        heading_max_rad=float(np.sqrt(np.max(heading_squared))),
    )


def evaluate_poses(data_dir, output):
    with np.load(data_dir / "pose_samples.npz") as archive:
        samples = dict(archive)
    with np.load(data_dir / "ground_truth.npz") as truth, np.load(data_dir / "lidar_scans.npz") as scans:
        for key in ("frame_id", "beam_id"):
            if not np.array_equal(truth[key], scans[key]):
                raise ValueError("扫描与真值的帧号或束号不匹配。")
        full_times = truth["times_s"]
        if not np.allclose(full_times[[0, -1]], samples["times_s"][[0, -1]], rtol=0, atol=1e-12):
            raise ValueError("解析导数的端点时刻与低频样本不匹配。")
        exact_slopes = truth["pose_d1"][[0, -1]]
        full = ("full", full_times, truth["pose"])
        beam = ("beam", scans["t_beam_s"], truth["pose_at_beam"])

    cases = [(int(rate), None) for rate in samples["pose_rates_hz"]]
    cases.extend((rate, trial) for rate in PAIRED_RATES for trial in PAIRED_TRIALS)
    rows = []
    for rate, trial in cases:
        times, poses, seed = select_knots(samples, rate, trial)
        methods = [(method, "estimated" if method == "clamped" else "none", None) for method in METHODS]
        query_groups = (beam, full) if trial is None else (beam,)
        if trial is None:
            methods.append(("clamped", "analytic", exact_slopes))
        for method, slopes, derivatives in methods:
            pose_at = fit_pose_interpolator(times, poses, method, endpoint_derivatives=derivatives)
            for scope, queries, expected in query_groups:
                rows.append(_error_row(queries, expected, pose_at, method=method, rate=rate,
                                       trial=trial, seed=seed, slopes=slopes, scope=scope))

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT / "experiment", help="A 组联合仿真目录")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="导出逐束和帧中估计位姿供 C 组使用")
    export.add_argument("--method", choices=METHODS, default="linear")
    export.add_argument("--rate", type=int, default=4, help="位姿采样率，单位 Hz")
    export.add_argument("--trial", type=int, help="含噪试验编号，缺省时使用干净位姿")
    export.add_argument("--output", type=Path, default=DATA_ROOT / "interpolation" / "estimated_poses.npz")
    evaluate = commands.add_parser("evaluate", help="复算报告使用的位姿误差 CSV")
    evaluate.add_argument("--output", type=Path, default=DATA_ROOT / "interpolation" / "pose_errors.csv")
    args = parser.parse_args()

    output = args.output
    try:
        if args.command == "export":
            output = export_poses(args.data_dir, output, args.method, args.rate, args.trial)
        else:
            evaluate_poses(args.data_dir, output)
    except (OSError, KeyError, ValueError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"插值实验失败：{error}\n")
    print(f"已保存 {output.resolve()}")


if __name__ == "__main__":
    main()
