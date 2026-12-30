"""Ray-cast a crude shaded head with a known pose; no photos needed."""
import cv2
import numpy as np


def head_matrix(yaw, pitch, roll=0.0):
    """Camera axes: x image right, y down, z away. yaw>0: nose to image right,
    pitch>0: nose up."""
    y, p, r = np.radians([yaw, pitch, roll])
    ry = np.array([[np.cos(y), 0, -np.sin(y)], [0, 1, 0], [np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return rz @ ry @ rx


def render(yaw=0, pitch=0, roll=0, center=(0, 0, 700), w=640, h=480, f=752.0):
    R = head_matrix(yaw, pitch, roll)
    c = np.array(center, float)
    u, v = np.meshgrid(np.arange(w) - w / 2, np.arange(h) - h / 2)
    d = np.stack([u / f, v / f, np.ones_like(u)], -1)
    img = np.full((h, w), 45.0)
    depth = np.full((h, w), 1e9)

    def ellipsoid(offset, radii, shade):
        nonlocal img, depth
        S = np.diag(1 / np.array(radii, float))
        M = S @ R.T
        o = M @ (-(c + R @ np.array(offset, float)))
        D = d @ M.T
        A = (D * D).sum(-1); B = (D @ o); C = o @ o - 1
        disc = B * B - A * C
        t = (-B - np.sqrt(np.maximum(disc, 0))) / A
        hit = (disc > 0) & (t > 0) & (t < depth)
        local = o + D * t[..., None]
        n = (local / np.array(radii)) @ R.T
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        light = np.clip(n @ np.array([-0.2, -0.45, -0.87]), 0, 1)
        img = np.where(hit, shade(local * np.array(radii)) * (0.3 + 0.7 * light), img)
        depth = np.where(hit, t, depth)

    def skin(p):
        x, y, z = p[..., 0], p[..., 1], p[..., 2]
        s = np.full(x.shape, 190.0)
        front = z < 0
        for sx in (-1, 1):
            e = ((x - sx*31) / 15)**2 + ((y + 18) / 7)**2
            s = np.where(front & (e < 1), 225, s)
            s = np.where(front & (((x - sx*31)**2 + (y + 18)**2) < 45), 30, s)
            s = np.where(front & (((x - sx*31) / 20)**2 + ((y + 36) / 4)**2 < 1), 45, s)
            s = np.where(front & (((x - sx*31) / 21)**2 + ((y + 18) / 13)**2 < 1) & (e >= 1), 150, s)
        s = np.where(front & ((x / 25)**2 + ((y - 50) / 7)**2 < 1), 105, s)
        s = np.where(front & ((x / 24)**2 + ((y - 50) / 1.5)**2 < 1), 45, s)
        return np.where((y < -68) | (z > 25), 35, s)
    ellipsoid((0, 190, 50), (55, 130, 55), lambda p: np.full(p.shape[:2], 165.0))
    ellipsoid((0, 330, 60), (220, 130, 90), lambda p: np.full(p.shape[:2], 80.0))
    ellipsoid((0, 0, 0), (76, 112, 95), skin)
    ellipsoid((0, 12, -92), (13, 25, 20), lambda p: np.full(p.shape[:2], 195.0))
    for sx in (-1, 1):
        ellipsoid((sx * 76, 0, 10), (9, 28, 18), lambda p: np.full(p.shape[:2], 170.0))
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (0, 0), 1.0)


def darken(img, level, noise, rng):
    """Low-light camera: scaled signal plus shot and read noise."""
    s = img.astype(np.float32) * level
    s = s + rng.normal(size=s.shape) * np.sqrt(noise**2 + s * 0.5)
    return np.clip(s, 0, 255).astype(np.uint8)
