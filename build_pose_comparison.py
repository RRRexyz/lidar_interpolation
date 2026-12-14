"""重算报告的 24 组含噪对照，生成逐种子 CSV 和误差趋势图。"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pose_interpolation import METHODS, fit_pose_interpolator
from run_pose_interpolation import select_knots


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "experiment"
RESULTS = ROOT / "data" / "interpolation"
METRICS = ("position_rmse_m", "heading_rmse_rad")
STYLES = (
    ("Linear", "#006d91", "o", "-"),
    ("Local Lagrange", "#a35816", "^", "-"),
    ("Natural spline", "#407252", "s", "-"),
    ("Clamped spline", "#724787", "D", "--"),
)


def noisy_results():
    with np.load(SOURCE / "pose_samples.npz") as archive:
        samples = dict(archive)
    with np.load(SOURCE / "lidar_scans.npz") as scans, np.load(SOURCE / "ground_truth.npz") as truth:
        for key in ("frame_id", "beam_id"):
            if not np.array_equal(truth[key], scans[key]):
                raise ValueError("扫描与真值的帧号或束号不匹配。")
        query = scans["t_beam_s"]
        expected = truth["pose_at_beam"]
    if expected.shape != query.shape + (3,):
        raise ValueError("逐束时间和真值位姿的形状不匹配。")

    rates = [int(rate) for rate in samples["pose_rates_hz"]]
    rows = []
    for trial in range(len(samples["trial_seed"])):
        for rate in rates:
            times, poses, seed = select_knots(samples, rate, trial)
            for method in METHODS:
                pose_at = fit_pose_interpolator(times, poses, method)
                error = pose_at(query) - expected
                rows.append(dict(
                    method=method, rate_hz=rate, trial_id=trial, trial_seed=int(seed),
                    scope="beam", query_count=query.size,
                    position_rmse_m=float(np.sqrt(np.mean(np.sum(error[..., :2] ** 2, axis=-1)))),
                    heading_rmse_rad=float(np.sqrt(np.mean(error[..., 2] ** 2))),
                ))
    return rates, rows


def plot_comparison(clean, noisy, rates, output):
    clean_values = {}
    noisy_values = defaultdict(list)
    for row in clean:
        if row["trial_id"] == "-1" and row["scope"] == "full" and row["endpoint_slopes"] != "analytic":
            key = (row["method"], int(row["rate_hz"]))
            clean_values[key] = [float(row[metric]) for metric in METRICS]
    for row in noisy:
        key = (row["method"], row["rate_hz"])
        noisy_values[key].append([row[metric] for metric in METRICS])

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.35), sharex=True)
    fig.subplots_adjust(left=0.115, right=0.98, top=0.94, bottom=0.19, wspace=0.31, hspace=0.35)
    for method, (label, color, marker, linestyle) in zip(METHODS, STYLES):
        clean_series = 1000 * np.array([clean_values[method, rate] for rate in rates])
        noisy_series = 1000 * np.array([np.mean(noisy_values[method, rate], axis=0) for rate in rates])
        for row_axes, series in zip(axes, (clean_series, noisy_series)):
            for column, ax in enumerate(row_axes):
                ax.plot(rates, series[:, column], color=color, marker=marker, linestyle=linestyle,
                        markersize=4.1, markerfacecolor="white", linewidth=1.35, label=label)

    for column, label in enumerate(("position", "heading")):
        axes[0, column].set(title=f"Noise-free {label}", yscale="log")
        axes[1, column].set(title=f"Noisy {label}", xlabel="Pose sampling rate (Hz)")
        for ax in axes[:, column]:
            ax.set_ylabel("RMSE (mm)" if column == 0 else "RMSE (mrad)")
            ax.set_xscale("log", base=2)
            ax.set_xticks(rates, [str(rate) for rate in rates])
            ax.grid(which="major", color="#dfe5eb", linewidth=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
               ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.035))
    fig.savefig(output)
    plt.close(fig)


def main():
    with (RESULTS / "pose_errors.csv").open(encoding="utf-8", newline="") as stream:
        clean = list(csv.DictReader(stream))
    rates, rows = noisy_results()
    figure_path = ROOT / "report" / "pose_error_comparison.pdf"
    plot_comparison(clean, rows, rates, figure_path)

    csv_path = RESULTS / "pose_errors_noisy_24.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"已保存 {len(rows)} 条逐种子结果至 {csv_path}，对比图至 {figure_path}")


if __name__ == "__main__":
    main()
