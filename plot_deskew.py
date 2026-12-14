"""从已保存的 C 组点云重画同尺度的运动补偿对照图。"""

import argparse
from pathlib import Path
from zipfile import BadZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from deskew import INTERPOLATION_METHODS, score_cloud, valid_mask


PANEL_METHODS = ("raw", *INTERPOLATION_METHODS)
PANEL_TITLES = ("Uncompensated", "Linear", "Local cubic Lagrange", "Natural cubic spline")
TRUTH_COLOR = "#6b747f"
SCAN_COLOR = "#086d91"


def plot_frame(clouds_path, frame_id, output):
    """读取 clouds.npz，只绘制指定帧。四个子图共享帧中雷达坐标范围。"""
    with np.load(clouds_path, allow_pickle=False) as clouds:
        frame_ids = clouds["frame_id"]
        indices = np.flatnonzero(frame_ids == frame_id)
        if frame_ids.ndim != 1 or indices.size != 1:
            raise ValueError(f"找不到唯一的帧号 {frame_id}。")
        index = int(indices[0])
        expected = clouds["q_ref_truth"]
        if expected.ndim != 3 or expected.shape[0] != frame_ids.size or expected.shape[-1] != 2:
            raise ValueError("q_ref_truth 的形状须为 (F,J,2)。")
        mask = valid_mask(clouds["valid"], expected.shape[:-1])[index]
        truth = expected[index]
        points = []
        for method in PANEL_METHODS:
            cloud = clouds[f"q_{method}"]
            if cloud.shape != expected.shape:
                raise ValueError(f"q_{method} 与 q_ref_truth 的形状不匹配。")
            points.append(cloud[index])
        t_ref = float(clouds["t_ref_s"][index])
        rate = int(clouds["rate_hz"])
        trial = int(clouds["trial_id"])

    scores = [score_cloud(point, truth, mask) for point in points]
    if np.any(mask):
        common = np.concatenate([truth[mask], *(point[mask] for point in points)])
        minimum, maximum = common.min(axis=0), common.max(axis=0)
        margin = max(0.1, float((maximum - minimum).max()) * 0.04)
        xlim = (minimum[0] - margin, maximum[0] + margin)
        ylim = (minimum[1] - margin, maximum[1] + margin)
    else:
        xlim = ylim = (-1, 1)

    noise = "Clean pose nodes" if trial == -1 else f"Noisy pose trial {trial}"
    output = Path(output)
    if not output.suffix:
        output = output.with_suffix(".pdf")
    output.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none",
    }):
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.8), sharex=True, sharey=True)
        try:
            fig.subplots_adjust(left=0.105, right=0.965, bottom=0.105, top=0.79, hspace=0.30, wspace=0.12)
            fig.text(0.105, 0.957, "Motion distortion compensation", fontsize=15, fontweight="bold")
            fig.text(0.105, 0.917,
                     f"Frame {frame_id}  |  Midpoint {t_ref:.3f} s  |  {rate} Hz  |  {noise}",
                     fontsize=9.5, color="#465568")
            fig.text(0.105, 0.882, f"{int(mask.sum())} / {mask.size} valid returns", color="#465568")
            legend = [
                Line2D([], [], linestyle="none", marker="o", markerfacecolor="none", markeredgecolor=TRUTH_COLOR,
                       markeredgewidth=0.7, markersize=5, label="Ground truth"),
                Line2D([], [], linestyle="none", marker="o", color=SCAN_COLOR, markersize=3.3, label="Scan points"),
            ]
            fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.42, 0.898),
                       ncol=2, frameon=False, borderaxespad=0)

            for ax, title, point, score in zip(axes.flat, PANEL_TITLES, points, scores):
                if np.any(mask):
                    ax.scatter(*truth[mask].T, s=15, facecolors="none", edgecolors=TRUTH_COLOR,
                               linewidths=0.65, zorder=2)
                    ax.scatter(*point[mask].T, s=6, color=SCAN_COLOR, linewidths=0, zorder=3)
                    rmse = f"{1000 * score['rmse_m']:.4g} mm"
                else:
                    ax.text(0.5, 0.5, "No valid returns", ha="center", va="center", transform=ax.transAxes)
                    rmse = "NA"
                ax.set_title(f"{title}\nRMSE {rmse}", loc="left", fontsize=10, pad=5)
                ax.set(xlim=xlim, ylim=ylim, aspect="equal")
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.set_axisbelow(True)
                ax.grid(color="#e1e6eb", linewidth=0.6)
                ax.spines[["top", "right"]].set_visible(False)
            fig.supxlabel("Frame-midpoint LiDAR x (m)", y=0.025, fontsize=9.5)
            fig.supylabel("Frame-midpoint LiDAR y (m)", x=0.025, fontsize=9.5)
            fig.savefig(output)
        finally:
            plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clouds", type=Path, required=True, help="已生成的 clouds.npz")
    parser.add_argument("--frame", type=int, required=True, help="帧号")
    parser.add_argument("--output", type=Path, required=True, help="图件输出路径")
    args = parser.parse_args()
    try:
        output = plot_frame(args.clouds, args.frame, args.output)
    except (OSError, KeyError, ValueError, TypeError, BadZipFile, EOFError) as error:
        parser.exit(1, f"点云绘图失败：{error}\n")
    print(f"已保存 {output.resolve()}")


if __name__ == "__main__":
    main()
