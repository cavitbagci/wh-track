import numpy as np

from . import rot

WAITING, TRACKING, COASTING, HOLDING = "bekliyor", "takip", "tahmin", "sabit"


class Stabilizer:
    """Turns measurements that may be missing into a pose that never jumps.

    Loss: carry on with the last motion, fading out over COAST seconds, then
    hold. Return: blend from the held pose to the live one over BLEND seconds.
    """
    COAST = 0.15
    BLEND = 0.2
    JUMP_DEG = 25.0         # not a plausible change between two frames
    MAX_REJECTS = 3

    def __init__(self, filt):
        self.filter = filt
        self.reset()

    def reset(self):
        self.state = WAITING
        self.out_q = self.out_pos = None
        self.t = self.lost_at = self.blend_at = None
        self.rejects = 0

    def update(self, meas, t):
        """meas: Pose or None. Returns (quat, pos), or None before the first face."""
        dt = 0.0 if self.t is None else max(t - self.t, 0.0)
        self.t = t
        if meas is not None and self.state == TRACKING:
            if (rot.angle_deg(self.filter.raw_q, meas.quat) > self.JUMP_DEG
                    and self.rejects < self.MAX_REJECTS):
                self.rejects += 1
                meas = None
        if meas is None:
            return self._missing(dt, t)

        if self.state == WAITING:
            self.filter.reset(meas.quat, meas.pos)
            self.out_q, self.out_pos = self.filter.q, self.filter.pos
        elif self.state == TRACKING and not self.rejects:
            self.filter(meas.quat, meas.pos, dt, meas.sigma_deg)
        else:
            self.filter.reset(meas.quat, meas.pos)
            self.blend_at, self.from_q, self.from_pos = t, self.out_q, self.out_pos
        self.state, self.rejects, self.lost_at = TRACKING, 0, None

        q, pos = self.filter.q, self.filter.pos
        if self.blend_at is not None:
            s = (t - self.blend_at) / self.BLEND
            if s >= 1:
                self.blend_at = None
            else:
                s = s * s * (3 - 2 * s)
                q = rot.slerp(self.from_q, q, s)
                pos = self.from_pos + s * (pos - self.from_pos)
        self.out_q, self.out_pos = q, pos
        return q, pos

    def _missing(self, dt, t):
        if self.state == WAITING:
            return None
        if self.lost_at is None:
            self.lost_at = t - dt
        fade = 1.0 - (t - self.lost_at) / self.COAST
        if fade > 0:
            step = np.clip(dt, 0, 0.05) * fade
            self.out_q = rot.normalize(rot.mul(rot.from_rotvec(self.filter.vel * step), self.out_q))
            self.out_pos = self.out_pos + self.filter.pos_vel * step
        # A rejected outlier keeps TRACKING so that the reject counter applies.
        if not self.rejects:
            self.state = COASTING if fade > 0 else HOLDING
        return self.out_q, self.out_pos
