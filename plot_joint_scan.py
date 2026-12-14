"""在房间世界坐标系中叠画未补偿扫描和同束回波的真值。"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator

from robot_model import local_to_world
from room_scene import plot_scene


DEFAULT_FRAME_ID = 6


def plot_frame(data_dir, frame_id=DEFAULT_FRAME_ID, *, output=None):
    with np.load(data_dir / "lidar_scans.npz") as scans, np.load(data_dir / "ground_truth.npz") as truth:
        indices = np.flatnonzero(scans["frame_id"] == frame_id)
        if indices.size != 1:
            raise ValueError(f"找不到唯一的帧号 {frame_id}。")
        if not np.array_equal(scans["frame_id"], truth["frame_id"]) or not np.array_equal(scans["beam_id"], truth["beam_id"]):
            raise ValueError("原始扫描与真值的回波编号不匹配。")
        index = indices[0]
        raw = scans["q_lidar"][index]
        expected_world = truth["q_world"][index]
        ref_pose = truth["pose_at_ref"][index]
        t_ref = scans["t_ref_s"][index]

    # 所有原始回波共用一个帧中位姿，保留未补偿的畸变，同时与房间地图对齐。
    raw_world = local_to_world(raw, ref_pose)
    rmse = np.sqrt(np.mean(np.sum((raw_world - expected_world) ** 2, axis=1)))
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9, "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(7.0, 5.8))
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.12, top=0.77)
    fig.text(0.12, 0.94, "LiDAR scan on the room map", fontsize=16, fontweight="bold")
    fig.text(0.12, 0.893, f"Frame {frame_id}  |  Midpoint {t_ref:.2f} s  |  {len(raw)} returns  |  Raw RMSE {rmse:.3f} m",
             color="#465568")

    plot_scene(ax)
    for line in ax.lines:
        line.set(color="#74808b", linewidth=0.9)
    for obstacle in ax.patches:
        obstacle.set(edgecolor="#74808b", linewidth=0.9)

    ax.scatter(*expected_world.T, s=17, marker="s", facecolors="none", edgecolors="#4c5560", linewidths=0.7,
               label="Ground-truth hits", zorder=3)
    ax.scatter(*raw_world.T, s=11, color="#006d91", linewidths=0, label="Uncompensated scan", zorder=4)
    ax.scatter(*ref_pose[:2], s=27, color="#28323c", marker="+", linewidths=1.2, label="LiDAR at midpoint", zorder=5)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.12, 0.854),
               borderaxespad=0, ncol=3, frameon=False)
    # 未补偿点可能略微越过外墙，保留这些点用于比较。
    x_left, x_right = ax.get_xlim()
    y_bottom, y_top = ax.get_ylim()
    x_min, y_min = raw_world.min(axis=0) - 0.15
    x_max, y_max = raw_world.max(axis=0) + 0.15
    ax.set(xlim=(min(x_left, x_min), max(x_right, x_max)),
           ylim=(min(y_bottom, y_min), max(y_top, y_max)),
           title="", xlabel="Room x (m)", ylabel="Room y (m)", aspect="equal")
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.set_axisbelow(True)
    ax.grid(color="#e2e8ee", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)

    output = data_dir / f"raw_distortion_frame_{frame_id:02d}.svg" if output is None else Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
    print(f"已保存 {output.resolve()}")


def main():
    from run_joint_simulation import DATA_DIR

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="实验数据目录")
    parser.add_argument("--frame", type=int, default=DEFAULT_FRAME_ID, help="从 0 开始的帧号")
    parser.add_argument("--output", type=Path, help="输出路径，默认生成 SVG")
    args = parser.parse_args()
    plot_frame(args.data_dir, args.frame, output=args.output)


if __name__ == "__main__":
    main()
