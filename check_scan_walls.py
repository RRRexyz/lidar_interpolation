"""独立复核一帧回波的时间、最近交点和参考帧真值。"""

import argparse
from pathlib import Path

import numpy as np

from robot_model import T_END, T_START, robot_pose
from room_scene import build_scene


SAMPLE_PATH = Path(__file__).resolve().parent / "data" / "sample_scan.npz"
EPS = 1e-12
GEOMETRY_TOL_M = 1e-9


def nearest_intersection(origin, direction, segments, circles):
    """线段使用二元方程组，圆使用圆心对射线的投影。"""
    nearest = np.inf
    for start, end in segments:
        matrix = np.column_stack((direction, start - end))
        if abs(np.linalg.det(matrix)) <= EPS:
            continue
        distance, fraction = np.linalg.solve(matrix, start - origin)
        if distance > 0 and -EPS <= fraction <= 1 + EPS:
            nearest = min(nearest, distance)

    for cx, cy, radius in circles:
        to_center = np.array([cx, cy]) - origin
        projection = to_center @ direction
        perpendicular = abs(to_center[0] * direction[1] - to_center[1] * direction[0])
        if perpendicular <= radius + EPS:
            half_chord = np.sqrt(max(0.0, (radius - perpendicular) * (radius + perpendicular)))
            for distance in (projection - half_chord, projection + half_chord):
                if distance > 0:
                    nearest = min(nearest, distance)
    return nearest


def check_close(name, observed, expected, tolerance):
    error = float(np.max(np.abs(observed - expected)))
    if not np.isfinite(error) or error > tolerance:
        raise ValueError(f"{name}误差 {error:.3e}，超出容差 {tolerance:.1e}。")
    return error


def check_frame(sample_path):
    scene = build_scene()
    hand_cases = (
        ("隔断", (4, 3), (1, 0), 5.5),
        ("外墙", (4, 3), (0, 1), 9.0),
        ("圆形障碍物", (4, 4), (-1, 0), 1.35),
    )
    for name, position, direction, distance in hand_cases:
        result = nearest_intersection(np.array(position), np.array(direction), *scene)
        check_close(name + "手算例", result, distance, GEOMETRY_TOL_M)

    with np.load(sample_path, allow_pickle=False) as frame:
        shapes = {
            "frame_id": (), "t_start_s": (), "scan_duration_s": (), "t_ref_s": (),
            "beam_id": (360,), "t_beam_s": (360,), "azimuth_rad": (360,), "range_m": (360,),
            "q_lidar": (360, 2), "q_world": (360, 2), "q_ref_truth": (360, 2),
        }
        for key, shape in shapes.items():
            if frame[key].shape != shape or not np.all(np.isfinite(frame[key])):
                raise ValueError(f"字段 {key} 的形状或数值无效，预期形状 {shape}。")

        beam_id = frame["beam_id"]
        frame_id = frame["frame_id"]
        if frame_id.dtype.kind not in "iu" or frame_id < 0:
            raise ValueError("frame_id 应为非负整数。")
        if beam_id.dtype.kind not in "iu" or not np.array_equal(beam_id, np.arange(360)):
            raise ValueError("beam_id 应从 0 到 359 连续递增。")

        start, duration, ref = (float(frame[key]) for key in ("t_start_s", "scan_duration_s", "t_ref_s"))
        check_close("扫描时长", duration, 0.18, EPS)
        if start < T_START or start + duration > T_END + EPS:
            raise ValueError("扫描时间窗超出小车真值的定义域。")
        times, azimuth, ranges = (frame[key] for key in ("t_beam_s", "azimuth_rad", "range_m"))
        check_close("逐束时间", times, start + duration * beam_id / 360, EPS)
        check_close("参考时刻", ref, start + duration / 2, EPS)
        check_close("扫描方位角", azimuth, 2 * np.pi * beam_id / 360, EPS)
        if np.any(ranges <= 0) or np.any(ranges >= 20):
            raise ValueError("样例中的距离应在 0 到 20 m 之间。")

        pose = robot_pose(times)
        angle = pose[:, 2] + azimuth
        directions = np.column_stack((np.cos(angle), np.sin(angle)))
        expected_range = np.array([
            nearest_intersection(origin, direction, *scene)
            for origin, direction in zip(pose[:, :2], directions)
        ])
        range_error = check_close("最近交点距离", ranges, expected_range, GEOMETRY_TOL_M)
        expected_world = pose[:, :2] + expected_range[:, None] * directions
        world_error = check_close("世界交点坐标", frame["q_world"], expected_world, GEOMETRY_TOL_M)

        expected_local = ranges[:, None] * np.column_stack((np.cos(azimuth), np.sin(azimuth)))
        check_close("雷达局部坐标", frame["q_lidar"], expected_local, GEOMETRY_TOL_M)
        ref_pose = robot_pose(ref)
        delta = frame["q_world"] - ref_pose[:2]
        c, s = np.cos(ref_pose[2]), np.sin(ref_pose[2])
        expected_ref = np.column_stack((c * delta[:, 0] + s * delta[:, 1], -s * delta[:, 0] + c * delta[:, 1]))
        ref_error = check_close("参考帧坐标", frame["q_ref_truth"], expected_ref, GEOMETRY_TOL_M)

    print(f"第 {int(frame_id)} 帧 {beam_id.size} 束回波及 3 个手算例通过。")
    print(f"最大绝对误差（m） 最近交点距离 {range_error:.3e}，世界坐标 {world_error:.3e}，参考帧坐标 {ref_error:.3e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", nargs="?", type=Path, default=SAMPLE_PATH, help="待验收的 NPZ 文件")
    args = parser.parse_args()
    try:
        check_frame(args.sample)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"验收失败：{error}\n")


if __name__ == "__main__":
    main()
