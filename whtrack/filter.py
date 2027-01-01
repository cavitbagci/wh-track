import numpy as np

from . import rot


def _alpha(cutoff_hz, dt):
    r = 2 * np.pi * cutoff_hz * dt
    return r / (r + 1.0)


class PoseFilter:
    """One Euro filter on a quaternion and a position.

    Heavy smoothing while the head is still, little while it moves fast. The
    speed is low-passed as a vector, so zero-mean jitter cancels out instead
    of being mistaken for movement.
    """
    SPEED_CUTOFF = 2.0      # Hz
    SPEED_FLOOR = 4.0       # deg/s that measurement noise alone can produce...
    FLOOR_PER_NOISE = 40.0  # ...plus this much per degree of measured noise
    NOISE_OK = 0.08         # degrees; noisier than this also lowers min_cutoff
    LAG_OK = 0.35           # degrees the output may trail before the filter opens up
    LAG_GAIN = 1.0          # Hz per degree beyond that, scaled by response
    LOCK_MIN, LOCK_MAX = 0.05, 0.8  # degrees, size of the still zone
    LOCK_PER_NOISE = 1.0    # its size relative to the measured noise of each axis
    LOCK_RATE = 6.0         # Hz, how fast the output follows outside the zone
    GOOD_SIGMA = 3.0        # degrees; above this the network is guessing more

    def __init__(self, min_cutoff=0.5, beta=0.12, pos_min_cutoff=0.5, pos_beta=0.02):
        self.min_cutoff, self.beta = min_cutoff, beta            # Hz, Hz per deg/s
        self.pos_min_cutoff, self.pos_beta = pos_min_cutoff, pos_beta  # Hz per mm/s
        self.lock = 1.0                 # 0 = off
        self.q = None
        self.noise = self.NOISE_OK      # survives reset: the light has not changed
        self.axis_noise = np.full(3, self.NOISE_OK)     # degrees: roll, yaw, pitch

    def reset(self, q, pos):
        self.q, self.pos = np.array(q, float), np.array(pos, float)
        self.smooth = self.q            # before the still zone
        self.raw_q, self.raw_pos = self.q, self.pos
        self.vel, self.pos_vel = np.zeros(3), np.zeros(3)        # rad/s, mm/s
        self.step = np.zeros(3)
        self.lag = np.zeros(3)

    def __call__(self, q, pos, dt, sigma_deg=0.0):
        if self.q is None:
            self.reset(q, pos)
            return self.q, self.pos
        dt = min(max(dt, 1e-3), 0.1)
        trust = min(1.0, self.GOOD_SIGMA / max(sigma_deg, 1e-6))
        a = _alpha(self.SPEED_CUTOFF, dt)
        step = rot.to_rotvec(rot.mul(q, rot.conj(self.raw_q)))
        # Second differences see jitter but hardly see smooth head movement.
        jump = np.degrees(step - self.step)
        jerk = min(np.linalg.norm(jump) / np.sqrt(18), 2.0)
        self.axis_noise += _alpha(0.3, dt) * (np.minimum(np.abs(jump) / 2.0, 2.0) - self.axis_noise)
        self.noise += _alpha(0.3, dt) * (jerk - self.noise)
        self.step = step
        self.vel = self.vel + a * (step / dt - self.vel)
        self.pos_vel = self.pos_vel + a * ((pos - self.raw_pos) / dt - self.pos_vel)
        self.raw_q, self.raw_pos = q, pos
        floor = self.SPEED_FLOOR + self.FLOOR_PER_NOISE * max(self.noise - self.NOISE_OK, 0.0)
        speed = max(np.degrees(np.linalg.norm(self.vel)) - floor, 0.0)
        trust *= min(1.0, self.NOISE_OK / max(self.noise, 1e-6)) ** 0.5
        # Slow turns hide below the speed floor, but the output then trails
        # steadily to one side, which zero-mean jitter does not.
        self.lag = self.lag + a * (rot.to_rotvec(rot.mul(q, rot.conj(self.smooth))) - self.lag)
        behind = max(np.degrees(np.linalg.norm(self.lag)) - self.LAG_OK, 0.0)
        speed += self.LAG_GAIN * behind / 0.1
        self.smooth = rot.slerp(self.smooth, q, _alpha((self.min_cutoff + self.beta * speed) * trust, dt))
        self.q = self._still_zone(speed, dt)
        cut = (self.pos_min_cutoff + self.pos_beta * np.linalg.norm(self.pos_vel)) * trust
        self.pos = self.pos + _alpha(cut, dt) * (pos - self.pos)
        return self.q, self.pos

    def _still_zone(self, speed, dt):
        """Hold the view while the smoothed pose only wanders within its noise.

        What smoothing leaves over in the dark is a slow drift, which more
        smoothing would only turn into lag. The zone has a soft edge, grows with
        the noise of each axis and gives way as soon as the head really turns.
        """
        if self.lock <= 0:
            return self.smooth
        off = rot.to_rotvec(rot.mul(self.smooth, rot.conj(self.q)))
        zone = self.lock * np.clip(self.LOCK_PER_NOISE * self.axis_noise, self.LOCK_MIN, self.LOCK_MAX)
        out = np.linalg.norm(np.degrees(off) / zone)            # 1 = at the edge
        edge = np.clip((out - 0.5) / 1.0, 0.0, 1.0)
        follow = edge * edge * (3 - 2 * edge)
        rate = self.LOCK_RATE * follow * max(out, 1.0) + self.beta * speed
        return rot.normalize(rot.mul(rot.from_rotvec(off * _alpha(rate, dt)), self.q))
