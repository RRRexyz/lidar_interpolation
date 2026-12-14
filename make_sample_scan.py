"""用小车真值和房间模型生成一帧带时间戳的二维 LiDAR 回波。"""

import argparse
from pathlib import Path

import numpy as np

from robot_model import T_END, T_START, robot_pose, world_to_local
from room_scene import build_scene, raycast


SAMPLE_PATH = Path(__file__).resolve().parent / "data" / "sample_scan.npz"
SCAN_DURATION_S = 0.18
BEAMS_PER_FRAME = 360
MAX_RANGE_M = 20.0


def simulate_frame(t_start_s=2.13, frame_id=0, *, pose_at=robot_pose):
    """返回一帧的观测和真值，pose_at 可替换为静止位姿以供验收。"""
    if not T_START <= t_start_s <= T_END - SCAN_DURATION_S:
        raise ValueError("扫描时间窗须完整位于小车真值的定义域内。")

    scene = build_scene()
    beam_id = np.arange(BEAMS_PER_FRAME)
    phase = beam_id / BEAMS_PER_FRAME
    t_beam_s = t_start_s + SCAN_DURATION_S * phase
    t_ref_s = t_start_s + SCAN_DURATION_S / 2
    azimuth_rad = 2 * np.pi * phase

    pose = pose_at(t_beam_s)
    world_angle = pose[:, 2] + azimuth_rad
    range_m = np.array([
        raycast(position, angle, max_range=MAX_RANGE_M, scene=scene)
        for position, angle in zip(pose[:, :2], world_angle)
    ])
    if np.any(range_m <= 0) or np.any(range_m >= MAX_RANGE_M):
        raise RuntimeError("样例出现零距离或无回波，请检查轨迹与场景配置。")

    q_lidar = range_m[:, None] * np.column_stack((np.cos(azimuth_rad), np.sin(azimuth_rad)))
    world_direction = np.column_stack((np.cos(world_angle), np.sin(world_angle)))
    q_world = pose[:, :2] + range_m[:, None] * world_direction
    q_ref_truth = world_to_local(q_world, pose_at(t_ref_s))

    return dict(
        frame_id=frame_id, beam_id=beam_id, t_start_s=t_start_s,
        scan_duration_s=SCAN_DURATION_S, t_ref_s=t_ref_s, t_beam_s=t_beam_s,
        azimuth_rad=azimuth_rad, range_m=range_m, q_lidar=q_lidar,
        q_world=q_world, q_ref_truth=q_ref_truth,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=float, default=2.13, help="起扫时刻，单位 s")
    parser.add_argument("--output", type=Path, default=SAMPLE_PATH, help="输出 NPZ 路径")
    args = parser.parse_args()

    frame = simulate_frame(args.start)
    output = args.output.with_suffix(".npz")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **frame)
    print(f"已保存 {output.resolve()}")
    print(f"{BEAMS_PER_FRAME} 束回波，起扫 {args.start:.4f} s，参考时刻 {frame['t_ref_s']:.4f} s")


if __name__ == "__main__":
    main()
