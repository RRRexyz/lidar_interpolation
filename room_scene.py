import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle

WIDTH, HEIGHT = 14.0, 12.0
RECTANGLES = [(1.0, 7.5, 2.2, 1.4), (10.5, 2.0, 2.0, 1.5), (10.8, 8.0, 1.8, 2.0)]
CIRCLES = [(2.0, 4.0, 0.65), (8.0, 10.0, 0.8)]
L_SHAPE = np.array(
    [[5, 9], [6, 9], [6, 10.5], [7, 10.5], [7, 11.2], [5, 11.2]], dtype=float
)
PARTITIONS = [((3.8, 0), (3.8, 2.5)), ((9.5, 0), (9.5, 3.2)), ((11, 5.5), (14, 5.5))]


def polygon_edges(p):
    p = np.asarray(p, dtype=float)
    return list(zip(p, np.roll(p, -1, axis=0)))


def build_scene():
    segments = polygon_edges([(0, 0), (WIDTH, 0), (WIDTH, HEIGHT), (0, HEIGHT)])
    for x, y, w, h in RECTANGLES:
        segments.extend(polygon_edges([(x, y), (x + w, y), (x + w, y + h), (x, y + h)]))
    segments.extend(polygon_edges(L_SHAPE))
    segments.extend(PARTITIONS)
    return np.asarray(segments, dtype=float), np.asarray(CIRCLES, dtype=float)


def raycast(origin, angle, max_range=20.0, scene=None):
    segments, circles = build_scene() if scene is None else scene
    o = np.asarray(origin, dtype=float)
    d = np.array([np.cos(angle), np.sin(angle)])
    best = float(max_range)
    for a, b in segments:
        v = b - a
        det = d[0] * v[1] - d[1] * v[0]
        if abs(det) < 1e-12:
            continue
        q = a - o
        t = (q[0] * v[1] - q[1] * v[0]) / det
        u = (q[0] * d[1] - q[1] * d[0]) / det
        if 0 <= t < best and 0 <= u <= 1:
            best = t
    for cx, cy, r in circles:
        q = o - np.array([cx, cy])
        b = q @ d
        disc = b * b - (q @ q - r * r)
        if disc >= 0:
            for t in (-b - np.sqrt(disc), -b + np.sqrt(disc)):
                if 0 <= t < best:
                    best = t
    return best


def plot_scene(ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 8))
    for x, y, w, h in RECTANGLES:
        ax.add_patch(
            plt.Rectangle((x, y), w, h, facecolor="#dbe5ee", edgecolor="black")
        )
    ax.add_patch(Polygon(L_SHAPE, facecolor="#dbe5ee", edgecolor="black"))
    for x, y, r in CIRCLES:
        ax.add_patch(Circle((x, y), r, facecolor="#dbe5ee", edgecolor="black"))
    segments, _ = build_scene()
    for a, b in segments:
        ax.plot([a[0], b[0]], [a[1], b[1]], color="black", lw=2)
    ax.set(
        xlim=(-0.4, 14.4),
        ylim=(-0.4, 12.4),
        xlabel="X (m)",
        ylabel="Y (m)",
        title="2D LiDAR simulation environment",
        aspect="equal",
    )
    ax.grid(alpha=0.18)
    return ax


if __name__ == "__main__":
    ax = plot_scene()
    scene = build_scene()
    t = np.linspace(0, 12, 500)
    x = 4 + 0.36 * t + 0.62 * np.sin(0.82 * t)
    y = 4 + 0.21 * t + 0.78 * np.cos(0.71 * t)
    ax.plot(x, y, "b--", label="Reference trajectory")
    o = np.array([x[0], y[0]])
    for a in np.linspace(0, 2 * np.pi, 90, endpoint=False):
        p = o + raycast(o, a, scene=scene) * np.array([np.cos(a), np.sin(a)])
        ax.plot([o[0], p[0]], [o[1], p[1]], color="tab:orange", alpha=0.16, lw=0.7)
        ax.plot(*p, ".", color="tab:red", ms=2)
    ax.plot(*o, "bo", label="Initial robot position")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig("room_scene.png", dpi=180)
    plt.show()
