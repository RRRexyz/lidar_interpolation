"""二维 LiDAR 的逐束运动补偿与逐点误差指标。"""

import numpy as np


INTERPOLATION_METHODS = ("linear", "lagrange", "natural")
CLOUD_METHODS = ("raw", *INTERPOLATION_METHODS, "truth_pose")


def valid_mask(valid, shape):
    """检查有效回波掩码；缺省时全部有效。"""
    if valid is None:
        return np.ones(shape, dtype=bool)
    mask = np.asarray(valid)
    if mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError(f"valid 必须是形状为 {shape} 的布尔数组。")
    return mask


def _local_points(q_lidar, valid):
    points = np.asarray(q_lidar, dtype=np.float64)
    if points.ndim not in (2, 3) or points.shape[-1] != 2 or not points.size:
        raise ValueError("q_lidar 须为非空的 (J,2) 或 (F,J,2) 数组。")
    mask = valid_mask(valid, points.shape[:-1])
    if not np.all(np.isfinite(points[mask])):
        raise ValueError("有效回波的 q_lidar 必须有限。")
    return points, mask


def deskew_from_poses(q_lidar, pose_at_beam, pose_at_ref, *, valid=None):
    """把每束局部点变换到扫描窗口中点的雷达坐标系。

    多帧输入为 (F,J,2)、(F,J,3)、(F,3)，单帧去掉 F 维。
    位姿末维是 [x (m), y (m), theta (rad)]，航向逆时针为正。
    输出与 q_lidar 同形状。显式标为无效的回波保留其索引，输出 NaN。
    """
    points, mask = _local_points(q_lidar, valid)
    beam = np.asarray(pose_at_beam, dtype=np.float64)
    ref = np.asarray(pose_at_ref, dtype=np.float64)
    if beam.shape != points.shape[:-1] + (3,) or ref.shape != points.shape[:-2] + (3,):
        raise ValueError("逐束位姿、帧中位姿与 q_lidar 的形状不匹配。")
    if not np.all(np.isfinite(beam)) or not np.all(np.isfinite(ref)):
        raise ValueError("逐束位姿和帧中位姿必须有限。")

    # 每帧共用一个参考位姿，在束维上广播。
    ref = ref[..., None, :]
    points = np.where(mask[..., None], points, 0.0)
    x, y = points[..., 0], points[..., 1]
    cos_beam, sin_beam = np.cos(beam[..., 2]), np.sin(beam[..., 2])
    cos_ref, sin_ref = np.cos(ref[..., 2]), np.sin(ref[..., 2])
    delta = beam[..., :2] - ref[..., :2]

    # 先转到世界方向并扣除参考位置，再施加参考航向的逆旋转。
    u = cos_beam * x - sin_beam * y + delta[..., 0]
    v = sin_beam * x + cos_beam * y + delta[..., 1]
    result = np.stack((cos_ref * u + sin_ref * v, -sin_ref * u + cos_ref * v), axis=-1)
    if not np.all(np.isfinite(result[mask])):
        raise ValueError("有效回波的补偿结果必须有限。")
    result[~mask] = np.nan
    return result


def deskew(scan, predict):
    """用同一个位姿预测器查询逐束时刻和帧中时刻。"""
    beam_times = np.asarray(scan["t_beam_s"], dtype=np.float64)
    ref_times = np.asarray(scan["t_ref_s"], dtype=np.float64)
    shape = np.shape(scan["q_lidar"])
    if beam_times.shape != shape[:-1] or ref_times.shape != shape[:-2]:
        raise ValueError("逐束时间和帧中时间与 q_lidar 的形状不匹配。")
    if not np.all(np.isfinite(beam_times)) or not np.all(np.isfinite(ref_times)):
        raise ValueError("查询时间必须有限。")
    return deskew_from_poses(
        scan["q_lidar"], predict(beam_times), predict(ref_times), valid=scan.get("valid")
    )


def raw_cloud(scan):
    """将原始局部点直接视作帧中点，作为未补偿基线。"""
    points, _ = _local_points(scan["q_lidar"], scan.get("valid"))
    return points.copy()


def deskew_truth(scan, truth):
    """以两组解析位姿做真值闭环，输出仍由原始观测计算。"""
    shape = np.shape(scan["q_lidar"])[:-1]
    mask = valid_mask(scan.get("valid"), shape) & valid_mask(truth.get("valid"), shape)
    return deskew_from_poses(
        scan["q_lidar"], truth["pose_at_beam"], truth["pose_at_ref"], valid=mask
    )


def score_cloud(est, truth, valid):
    """统计同束有效回波的欧氏距离。空掩码时各距离指标为 NA。"""
    est = np.asarray(est, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if est.shape != truth.shape or est.ndim not in (2, 3) or est.shape[-1] != 2:
        raise ValueError("评分的估计点与真值须是同形状的 (J,2) 或 (F,J,2) 数组。")
    mask = valid_mask(valid, est.shape[:-1])
    if not np.any(mask):
        return dict(n_valid=0, rmse_m="NA", max_m="NA", p95_m="NA")
    # 先选出公共有效点，跳过无效槽位的 NaN 等占位值。
    errors = np.linalg.norm(est[mask] - truth[mask], axis=-1)
    if not np.all(np.isfinite(errors)):
        raise ValueError("有效回波的点误差必须有限。")
    return dict(
        n_valid=int(errors.size),
        rmse_m=float(np.sqrt(np.mean(errors**2))),
        max_m=float(np.max(errors)),
        p95_m=float(np.quantile(errors, 0.95, method="linear")),
    )


def improvement_pct(raw_rmse, method_rmse):
    """相同工况、范围和掩码下的 RMSE 改善率，单位为百分数。"""
    if raw_rmse == "NA" or method_rmse == "NA" or raw_rmse <= 1e-12:
        return "NA"
    return 100.0 * (1.0 - method_rmse / raw_rmse)
