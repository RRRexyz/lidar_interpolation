"""从低频位姿样本重建连续时间的二维小车位姿。"""

import numpy as np


METHODS = ("linear", "lagrange", "natural", "clamped")


def solve_tridiagonal(lower, diagonal, upper, rhs):
    """追赶法求解三对角系统。上下对角线比主对角线短一项。"""
    lower = np.asarray(lower, dtype=float)
    diagonal = np.array(diagonal, dtype=float, copy=True)
    upper = np.asarray(upper, dtype=float)
    solution = np.array(rhs, dtype=float, copy=True)
    size = diagonal.size
    if (
        size == 0 or diagonal.shape != (size,) or lower.shape != (size - 1,)
        or upper.shape != (size - 1,) or solution.ndim not in (1, 2)
        or solution.shape[0] != size
    ):
        raise ValueError("三对角系数或右端项的形状不匹配。")
    if any(not np.all(np.isfinite(values)) for values in (lower, diagonal, upper, solution)):
        raise ValueError("三对角系统的系数和右端项必须有限。")

    for row in range(size):
        if row > 0:
            factor = lower[row - 1] / diagonal[row - 1]
            diagonal[row] -= factor * upper[row - 1]
            solution[row] -= factor * solution[row - 1]
        if diagonal[row] == 0 or not np.isfinite(diagonal[row]):
            raise np.linalg.LinAlgError(f"追赶法在第 {row} 行遇到零或非有限主元。")

    solution[-1] /= diagonal[-1]
    for row in range(size - 2, -1, -1):
        solution[row] = (solution[row] - upper[row] * solution[row + 1]) / diagonal[row]
    return solution


def _endpoint_slope(times, poses):
    """求局部牛顿插值多项式在首节点的导数。"""
    slope = np.zeros(3)
    divided = poses
    factor = 1.0
    for order in range(1, times.size):
        divided = np.diff(divided, axis=0) / (times[order:] - times[:-order])[:, None]
        slope += factor * divided[0]
        factor *= times[0] - times[order]
    return slope


def _spline_second_derivatives(times, poses, clamped, endpoint_derivatives):
    steps = np.diff(times)
    secants = np.diff(poses, axis=0) / steps[:, None]
    diagonal = np.ones(times.size)
    lower = np.zeros(steps.size)
    upper = np.zeros(steps.size)
    rhs = np.zeros_like(poses)

    lower[:-1] = steps[:-1]
    diagonal[1:-1] = 2 * (steps[:-1] + steps[1:])
    upper[1:] = steps[1:]
    rhs[1:-1] = 6 * np.diff(secants, axis=0)

    if clamped:
        if endpoint_derivatives is None:
            endpoint_derivatives = np.stack((
                _endpoint_slope(times[:4], poses[:4]),
                _endpoint_slope(times[-4:][::-1], poses[-4:][::-1]),
            ))
        diagonal[0], diagonal[-1] = 2 * steps[0], 2 * steps[-1]
        upper[0], lower[-1] = steps[0], steps[-1]
        rhs[0] = 6 * (secants[0] - endpoint_derivatives[0])
        rhs[-1] = 6 * (endpoint_derivatives[1] - secants[-1])

    return solve_tridiagonal(lower, diagonal, upper, rhs)


def _local_lagrange(times, poses, query, left):
    start = np.clip(left - 1, 0, times.size - 4)
    indices = start[..., None] + np.arange(4)
    nodes = times[indices]
    result = np.zeros(query.shape + (3,))
    for column in range(4):
        weight = np.ones_like(query)
        for other in range(4):
            if column != other:
                weight *= (query - nodes[..., other]) / (nodes[..., column] - nodes[..., other])
        result += weight[..., None] * poses[indices[..., column]]
    return result


def fit_pose_interpolator(times_s, poses, method="linear", *, endpoint_derivatives=None):
    """拟合后返回 pose_at(t)。查询结果形状为 t.shape + (3,)。

    poses 的三列为 x、y（m）和连续航向（rad）。仅夹持样条接收
    (2, 3) 的端点一阶导数，缺省时从两端各至多四个样本估算。
    查询范围为首末节点之间，包含端点。
    """
    if method not in METHODS:
        raise ValueError(f"插值方法必须是 {METHODS} 之一。")
    times = np.array(times_s, dtype=float, copy=True)
    poses = np.array(poses, dtype=float, copy=True)
    minimum = 4 if method == "lagrange" else 2
    if times.ndim != 1 or times.size < minimum or poses.shape != (times.size, 3):
        raise ValueError(f"时间须为至少 {minimum} 个节点的一维数组，位姿形状须为 (节点数, 3)。")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(poses)) or not np.all(np.diff(times) > 0):
        raise ValueError("位姿和时间必须有限，时间节点必须严格递增。")
    if endpoint_derivatives is not None:
        endpoint_derivatives = np.asarray(endpoint_derivatives, dtype=float)
        if method != "clamped" or endpoint_derivatives.shape != (2, 3) or not np.all(np.isfinite(endpoint_derivatives)):
            raise ValueError("端点导数仅用于夹持样条，须为有限的 (2, 3) 数组。")

    second = None
    if method in ("natural", "clamped"):
        second = _spline_second_derivatives(times, poses, method == "clamped", endpoint_derivatives)

    def pose_at(t_query):
        query = np.asarray(t_query, dtype=float)
        if not np.all(np.isfinite(query)) or np.any(query < times[0]) or np.any(query > times[-1]):
            raise ValueError("查询时刻须在首末时间节点之间。")
        left = np.searchsorted(times, query, side="right") - 1
        left = np.minimum(left, times.size - 2)
        if method == "lagrange":
            return _local_lagrange(times, poses, query, left)

        right = left + 1
        step = (times[right] - times[left])[..., None]
        a = (times[right] - query)[..., None] / step
        b = (query - times[left])[..., None] / step
        result = a * poses[left] + b * poses[right]
        if second is not None:
            result += step**2 / 6 * ((a**3 - a) * second[left] + (b**3 - b) * second[right])
        return result

    return pose_at
