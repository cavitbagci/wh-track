import cv2
import numpy as np


class Denoiser:
    """Motion-adaptive temporal averaging.

    Pixels that differ from the running average by no more than the sensor
    noise are averaged over several frames; moving pixels pass straight
    through. In good light the noise is low and the image is left alone.
    """

    def __init__(self, strength=0.7, min_noise=1.5):
        self.strength = strength
        self.min_noise = min_noise
        self.avg = None
        self.noise = 0.0

    def __call__(self, gray):
        if self.strength <= 0:
            return gray
        if self.avg is None or self.avg.shape != gray.shape:
            self.avg = gray.astype(np.float32)
            # Reused every frame: allocating these cost more than the maths.
            self.cur, self.diff, self.gain = (np.empty_like(self.avg) for _ in range(3))
            return gray
        cur, diff, gain = self.cur, self.diff, self.gain
        cv2.accumulateWeighted(gray, cur, 1.0)          # uint8 -> float32 in place
        cv2.subtract(cur, self.avg, dst=diff)
        # Median absolute difference on a sparse grid: robust to motion.
        noise = 1.48 * float(np.median(np.abs(diff[::8, ::8])))
        self.noise += 0.1 * (noise - self.noise)
        if self.noise < self.min_noise:
            self.avg, self.cur = cur, self.avg
            return gray
        # A 7x7 mean of pure noise has sigma noise/7: well above that is motion.
        cv2.blur(diff, (7, 7), dst=gain)
        cv2.absdiff(gain, 0.0, dst=gain)
        cv2.addWeighted(gain, 7.0 / (3.0 * self.noise), gain, 0.0, -0.5, dst=gain)
        cv2.max(gain, 1.0 - self.strength, dst=gain)
        cv2.min(gain, 1.0, dst=gain)
        cv2.multiply(diff, gain, dst=diff)
        cv2.add(self.avg, diff, dst=self.avg)
        # A new array: the preview reads the previous one on another thread.
        return cv2.convertScaleAbs(self.avg)
