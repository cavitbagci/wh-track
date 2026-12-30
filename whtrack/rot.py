"""Quaternion helpers. Quaternions are numpy arrays (w, x, y, z)."""
import numpy as np


def mul(a, b):
    w, x, y, z = a
    W, X, Y, Z = b
    return np.array([w*W - x*X - y*Y - z*Z, w*X + x*W + y*Z - z*Y,
                     w*Y - x*Z + y*W + z*X, w*Z + x*Y - y*X + z*W])


def conj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def normalize(q):
    return q / np.linalg.norm(q)


def from_rotvec(v):
    angle = np.linalg.norm(v)
    if angle < 1e-9:
        return normalize(np.array([1.0, *(np.asarray(v) * 0.5)]))
    return np.array([np.cos(angle / 2), *(np.asarray(v) / angle * np.sin(angle / 2))])


def to_rotvec(q):
    """Shortest rotation vector (radians)."""
    if q[0] < 0:
        q = -q
    s = np.linalg.norm(q[1:])
    if s < 1e-9:
        return 2.0 * q[1:]
    return q[1:] / s * (2.0 * np.arctan2(s, q[0]))


def slerp(a, b, t):
    return normalize(mul(a, from_rotvec(to_rotvec(mul(conj(a), b)) * t)))


def angle_deg(a, b):
    return float(np.degrees(np.linalg.norm(to_rotvec(mul(conj(a), b)))))


def to_matrix(q):
    w, x, y, z = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
        [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]])


def between(a, b):
    """Rotation that turns direction a into direction b."""
    axis, dot = np.cross(a, b), float(np.dot(a, b))
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return from_rotvec(axis / n * np.arctan2(n, dot))
