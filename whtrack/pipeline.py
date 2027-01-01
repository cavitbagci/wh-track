"""Grey frame in, opentrack pose out. No threads, so recordings replay exactly."""
from dataclasses import dataclass

import numpy as np

from . import rot
from .enhance import Denoiser
from .filter import PoseFilter
from .pose import Pose, PoseNet, face_to_world, to_opentrack
from .state import TRACKING, Stabilizer


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)


@dataclass
class Result:
    values: tuple | None    # TX TY TZ Yaw Pitch Roll
    raw: tuple | None       # same, unfiltered; None if no trusted face
    state: str
    sigma: float
    box: tuple | None


class Pipeline:
    SIGMA_LOST = 16.0       # degrees; an empty scene gives 30+, a 75 degree turn ~11
    SIGMA_FOUND = 12.0
    LOCATE_EVERY = 10       # frames, while tracking

    def __init__(self, cfg, net=None):
        self.cfg = cfg
        self.net = net or PoseNet(cfg["model_dir"], cfg["model"], cfg["threads"], cfg["gpu"])
        self.denoise = Denoiser(cfg["denoise"])
        self.filter = PoseFilter()
        self.stab = Stabilizer(self.filter)
        self.box = None
        self.n = 0
        self.ref_q = None
        self.ref_pos = np.zeros(3)
        self.set_smoothing(cfg["smoothing"], cfg["response"], cfg["lock"])

    def set_smoothing(self, smoothing, response, lock):
        """All 0..100. Higher smoothing: calmer at rest. Higher response: less lag.
        Higher lock: a larger zone in which a still head does not move the view."""
        self.filter.lock = lock / 50
        self.filter.min_cutoff = 2.0 * 0.1 ** (smoothing / 100 * 1.2)
        self.filter.pos_min_cutoff = self.filter.min_cutoff
        self.filter.beta = 0.02 * 15 ** (response / 100)
        self.filter.pos_beta = self.filter.beta / 6

    def recenter(self):
        if self.stab.out_q is not None:
            self.ref_q, self.ref_pos = self.stab.out_q.copy(), self.stab.out_pos.copy()

    def _smooth_box(self, new):
        """A trembling crop makes the network output tremble, so damp small moves."""
        old, new = np.array(self.box), np.array(new)
        move = np.abs(new - old).max() / max(new[2] - new[0], 1.0)
        return tuple(old + np.clip(move / 0.08, 0.15, 1.0) * (new - old))

    def _measure(self, gray):
        tracking = self.stab.state == TRACKING and self.box is not None
        limit = self.SIGMA_LOST if tracking else self.SIGMA_FOUND
        candidates = [self.box] if self.box is not None else []
        if not tracking or self.n % self.LOCATE_EVERY == 0:
            score, found = self.net.locate(gray)
            if score > 0.5 and (not tracking or iou(found, self.box) < 0.25):
                candidates.insert(0, found)
        best = None
        for box in candidates:
            face = self.net.estimate(gray, box)
            if face and not tracking:       # second look with a well-placed crop
                face = self.net.estimate(gray, face.box)
            if face and (best is None or face.sigma_deg < best.sigma_deg):
                best = face
                if face.sigma_deg < limit:
                    break
        if best is None or best.sigma_deg > limit:
            return None, best.sigma_deg if best else float("inf")
        fresh = not tracking or iou(best.box, self.box) < 0.25
        self.box = best.box if fresh else self._smooth_box(best.box)
        return best, best.sigma_deg

    def process(self, gray, t):
        self.n += 1
        self.image = gray           # for the preview: averaged frames smear when moving
        gray = self.denoise(gray)
        face, sigma = self._measure(gray)
        h, w = gray.shape
        meas = face_to_world(face, w, h, self.cfg["fov"]) if face else None
        out = self.stab.update(meas, t)
        return Result(self._relative(*out) if out else None,
                      self._relative(meas.quat, meas.pos) if meas else None,
                      self.stab.state, sigma, self.box if face else None)

    def _relative(self, q, pos):
        if self.ref_q is not None:
            q = rot.mul(rot.conj(self.ref_q), q)
            pos = rot.to_matrix(self.ref_q).T @ (pos - self.ref_pos)
        return to_opentrack(q, pos)
