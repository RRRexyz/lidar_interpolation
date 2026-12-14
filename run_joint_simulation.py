"""生成二维小车与 LiDAR 联合仿真数据及房间坐标系下的扫描对照图。"""

import argparse
import json
from pathlib import Path

import numpy as np

from check_scan_walls import GEOMETRY_TOL_M, check_close, nearest_intersection
from make_sample_scan import BEAMS_PER_FRAME, MAX_RANGE_M, SCAN_DURATION_S, simulate_frame
from robot_model import T_END, T_START, generate_ground_truth, local_to_world, robot_pose, world_to_local
from room_scene import HEIGHT, WIDTH, build_scene


DATA_DIR = Path(__file__).resolve().parent / "data" / "experiment"
FIRST_SCAN_S = 2.13
FRAME_INTERVAL_S = 0.5
FRAME_COUNT = 16
TRUTH_STEP_S = 0.005
POSE_RATES_HZ = (2, 4, 8, 16)
TRIAL_COUNT = 24
ROOT_SEED = 20261202
POSITION_STD_M = 0.015
YAW_STD_DEG = 0.3


def generate_scans():
    starts = FIRST_SCAN_S + FRAME_INTERVAL_S * np.arange(FRAME_COUNT)
    frames = [simulate_frame(start, frame_id) for frame_id, start in enumerate(starts)]

    # 同一帧中的 q_lidar 各自使用对应束时刻的局部坐标系，直接拼成原始畸变点云。
    scans = {
        key: np.stack([frame[key] for frame in frames])
        for key in ("frame_id", "t_start_s", "t_ref_s", "t_beam_s", "range_m", "q_lidar")
    }
    for key in ("beam_id", "azimuth_rad", "scan_duration_s"):
        scans[key] = np.asarray(frames[0][key])

    times, poses = generate_ground_truth(dt=TRUTH_STEP_S)
    truth = {
        key: np.stack([frame[key] for frame in frames])
        for key in ("q_world", "q_ref_truth")
    }
    truth.update(
        frame_id=scans["frame_id"], beam_id=scans["beam_id"],
        times_s=times, pose=poses, pose_d1=robot_pose(times, derivative=1),
        pose_d2=robot_pose(times, derivative=2),
        pose_at_beam=robot_pose(scans["t_beam_s"]), pose_at_ref=robot_pose(scans["t_ref_s"]),
    )
    return scans, truth


def generate_pose_samples():
    """在 16 Hz 母网格上加噪，然后用相同节点比较不同采样率。"""
    sample_rate = max(POSE_RATES_HZ)
    times = np.linspace(T_START, T_END, int((T_END - T_START) * sample_rate) + 1)
    clean = robot_pose(times)
    trial_seeds = np.random.SeedSequence(ROOT_SEED).generate_state(TRIAL_COUNT, dtype=np.uint64)
    std = np.array([POSITION_STD_M, POSITION_STD_M, np.deg2rad(YAW_STD_DEG)])
    noisy = np.stack([clean + np.random.default_rng(seed).normal(size=clean.shape) * std for seed in trial_seeds])
    return dict(times_s=times, pose_clean=clean, pose_noisy=noisy, trial_seed=trial_seeds,
                sample_rate_hz=sample_rate, pose_rates_hz=POSE_RATES_HZ)


def validate_scans(scans, truth):
    """逐束独立复算最近交点，并测量运动、静止两种情况下的点云偏差。"""
    scene = build_scene()
    azimuth = scans["azimuth_rad"]
    nearest_error = 0.0
    closure_error = 0.0
    for index, poses in enumerate(truth["pose_at_beam"]):
        yaw = poses[:, 2] + azimuth
        directions = np.column_stack((np.cos(yaw), np.sin(yaw)))
        distances = np.array([
            nearest_intersection(origin, direction, *scene)
            for origin, direction in zip(poses[:, :2], directions)
        ])
        nearest_error = max(nearest_error, check_close(
            "最近回波距离", scans["range_m"][index], distances, GEOMETRY_TOL_M,
        ))

        world = np.array([local_to_world(point, pose) for point, pose in zip(scans["q_lidar"][index], poses)])
        reference = world_to_local(world, truth["pose_at_ref"][index])
        closure_error = max(closure_error, check_close(
            "真值位姿闭环", reference, truth["q_ref_truth"][index], GEOMETRY_TOL_M,
        ))

    fixed_pose = robot_pose(FIRST_SCAN_S)

    def stationary_pose(times):
        return np.broadcast_to(fixed_pose, np.shape(times) + (3,))

    stationary = simulate_frame(FIRST_SCAN_S, pose_at=stationary_pose)
    static_error = check_close("静止对照", stationary["q_lidar"], stationary["q_ref_truth"], GEOMETRY_TOL_M)
    squared_distance = np.sum((scans["q_lidar"] - truth["q_ref_truth"]) ** 2, axis=-1)
    return dict(
        independent_raycast_max_abs_m=nearest_error,
        true_pose_closure_max_abs_coordinate_m=closure_error,
        stationary_max_abs_coordinate_m=static_error,
        raw_point_rmse_m=float(np.sqrt(np.mean(squared_distance))),
        raw_point_rmse_per_frame_m=np.sqrt(np.mean(squared_distance, axis=1)).tolist(),
    )


def main():
    from plot_joint_scan import plot_frame

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR, help="实验数据输出目录")
    output = parser.parse_args().output_dir

    scans, truth = generate_scans()
    poses = generate_pose_samples()
    checks = validate_scans(scans, truth)
    settings = dict(
        trajectory_start_s=T_START, trajectory_end_s=T_END, truth_step_s=TRUTH_STEP_S,
        room_size_m=[WIDTH, HEIGHT], first_scan_s=FIRST_SCAN_S, frame_interval_s=FRAME_INTERVAL_S,
        frame_count=FRAME_COUNT, scan_duration_s=SCAN_DURATION_S, beams_per_frame=BEAMS_PER_FRAME,
        max_range_m=MAX_RANGE_M, range_noise_std_m=0.0, pose_rates_hz=POSE_RATES_HZ,
        pose_noise_trials=TRIAL_COUNT, root_seed=ROOT_SEED,
        position_noise_std_m=POSITION_STD_M, yaw_noise_std_deg=YAW_STD_DEG,
    )

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "lidar_scans.npz", **scans)
    np.savez_compressed(output / "pose_samples.npz", **poses)
    np.savez_compressed(output / "ground_truth.npz", **truth)
    for name, data in (("settings.json", settings), ("checks.json", checks)):
        (output / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    print(f"已生成 {FRAME_COUNT} 帧、共 {scans['range_m'].size} 束回波，保存至 {output.resolve()}")
    print(f"未补偿点云 RMSE {checks['raw_point_rmse_m']:.6f} m")
    print(f"静止对照最大坐标差 {checks['stationary_max_abs_coordinate_m']:.3e} m")
    plot_frame(output)


if __name__ == "__main__":
    main()
