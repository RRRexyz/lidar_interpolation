"""
二维机器人运动模型模块（LiDAR-Spline 接入版）
------------------------------------------------
用途：
1. 提供连续时间二维机器人位姿 q(t)=[x(t), y(t), theta(t)]；
2. 与 LiDAR-Spline/lidar_experiment.py 中 analytic_pose(t, derivative=0)
   使用相同的轨迹表达式和函数接口；
3. 提供机器人坐标系 <-> 世界坐标系的二维变换。

模型为简化的“位姿轨迹模型”，不涉及底盘、车轮或电机设计。
角度 theta 使用 rad；位置单位 m；时间单位 s。
"""

import numpy as np


# 与 LiDAR-Spline 工程现有参数保持一致
T_START = 0.0
T_END = 12.0


def robot_pose(t, derivative=0):
    """
    返回二维机器人位姿或其时间导数。

    Parameters
    ----------
    t : float or array_like
        查询时刻，单位 s。支持标量或任意形状数组。
    derivative : int
        0: 位姿 [x, y, theta]
        1: 一阶导数 [dx/dt, dy/dt, dtheta/dt]
        2: 二阶导数 [d2x/dt2, d2y/dt2, d2theta/dt2]

    Returns
    -------
    ndarray
        标量 t 返回 shape=(3,)；数组 t 返回 shape=t.shape+(3,)。
    """
    t = np.asarray(t, dtype=float)

    if derivative == 0:
        x = 4.0 + 0.36 * t + 0.62 * np.sin(0.82 * t)
        y = 4.0 + 0.21 * t + 0.78 * np.cos(0.71 * t)
        theta = 0.48 * t + 0.33 * np.sin(1.06 * t) + 0.17 * np.sin(0.58 * t)

    elif derivative == 1:
        x = 0.36 + 0.62 * 0.82 * np.cos(0.82 * t)
        y = 0.21 - 0.78 * 0.71 * np.sin(0.71 * t)
        theta = 0.48 + 0.33 * 1.06 * np.cos(1.06 * t) + 0.17 * 0.58 * np.cos(0.58 * t)

    elif derivative == 2:
        x = -0.62 * 0.82**2 * np.sin(0.82 * t)
        y = -0.78 * 0.71**2 * np.cos(0.71 * t)
        theta = -0.33 * 1.06**2 * np.sin(1.06 * t) - 0.17 * 0.58**2 * np.sin(0.58 * t)

    else:
        raise ValueError("derivative 仅支持 0、1、2。")

    return np.stack((x, y, theta), axis=-1)


def rotation_matrix(theta):
    """二维旋转矩阵 R(theta)，支持标量 theta。"""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=float)


def local_to_world(points_local, pose):
    """
    将机器人坐标系中的二维点转换到世界坐标系。

    points_local : (..., 2)
    pose         : [x, y, theta]
    返回         : (..., 2)
    """
    points_local = np.asarray(points_local, dtype=float)
    pose = np.asarray(pose, dtype=float)
    xy_world = points_local @ rotation_matrix(pose[2]).T
    return xy_world + pose[:2]


def world_to_local(points_world, pose):
    """
    将世界坐标系中的二维点转换到机器人坐标系。

    points_world : (..., 2)
    pose         : [x, y, theta]
    返回         : (..., 2)
    """
    points_world = np.asarray(points_world, dtype=float)
    pose = np.asarray(pose, dtype=float)
    xy_local = points_world - pose[:2]
    return xy_local @ rotation_matrix(pose[2])


def generate_ground_truth(dt=0.005, t_end=T_END):
    """
    生成高频参考轨迹。

    Returns
    -------
    times : (N,)
    poses : (N, 3)  每行为 [x, y, theta]
    """
    if dt <= 0:
        raise ValueError("dt 必须大于 0。")
    times = np.arange(T_START, t_end + 0.5 * dt, dt)
    poses = robot_pose(times, derivative=0)
    return times, poses


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    times, poses = generate_ground_truth(dt=0.005)

    # 机器人二维轨迹
    plt.figure(figsize=(7, 6))
    plt.plot(poses[:, 0], poses[:, 1], label="Robot trajectory")
    plt.scatter(poses[0, 0], poses[0, 1], marker="o", label="Start")
    plt.scatter(poses[-1, 0], poses[-1, 1], marker="x", label="End")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.title("2D Robot Pose Trajectory")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 保存给后续仿真使用
    np.savez("robot_ground_truth.npz", times=times, poses=poses)
    print("完成：已生成 robot_ground_truth.npz")
    print("位姿数据 shape:", poses.shape)
    print("列含义: [x(m), y(m), theta(rad)]")
