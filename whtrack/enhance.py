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
        self.blob_noise = 0.0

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
        # Real sensors blur their noise into blobs (demosaicing), so what is left
        # after averaging 7x7 pixels has to be measured, not derived. Clearly
        # more than that is motion.
        cv2.blur(diff, (7, 7), dst=gain)
        cv2.absdiff(gain, 0.0, dst=gain)
        blob = 1.48 * float(np.median(gain[::8, ::8]))
        self.blob_noise = blob if self.blob_noise == 0 else self.blob_noise + 0.1 * (blob - self.blob_noise)
        cv2.addWeighted(gain, 1.0 / (3.0 * max(self.blob_noise, 0.1)), gain, 0.0, -0.5, dst=gain)
        cv2.max(gain, 1.0 - self.strength, dst=gain)
        cv2.min(gain, 1.0, dst=gain)
        cv2.multiply(diff, gain, dst=diff)
        cv2.add(self.avg, diff, dst=self.avg)
        # A new array: the preview reads the previous one on another thread.
        return cv2.convertScaleAbs(self.avg)


class PreviewCleaner:
    """Makes the preview pleasant to look at. Tracking never sees this image.

    Works within a single frame: averaging over time, as the tracker does, shows
    old positions of a moving face on top of the new one.
    """
    def __call__(self, gray, size=(480, 360)):
        img = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        gain = min(max(120 / max(float(img[::8, ::8].mean()), 1.0), 1.0), 6.0)
        # What a small blur removes is mostly noise, nearly everywhere.
        noise = 1.48 * float(np.median(cv2.absdiff(img, cv2.blur(img, (5, 5)))))
        if gain * noise > 6:        # visible at the brightness it is shown with
            img = self._smooth(self._smooth(img.astype(np.float32), 5, 1.5 * noise), 5, 0.4 * noise)
        return cv2.convertScaleAbs(img, alpha=gain)

    @staticmethod
    def _smooth(img, size, noise):
        """Guided filter: flat areas are averaged, edges well above the noise stay."""
        k = (size, size)
        mean = cv2.blur(img, k)
        var = cv2.blur(img * img, k) - mean * mean
        a = np.maximum(var - noise * noise, 0) / np.maximum(var, 1e-3)
        return cv2.blur(a, k) * img + cv2.blur(mean - a * mean, k)


class GrayMixer:
    """Colour to grey with the weights that give the best signal to noise.

    White balance amplifies some channels more than others, in dim warm light
    above all blue, so the usual 11/59/30 mix is far from the cleanest one.
    """
    EVERY = 10              # frames between measurements
    STANDARD = np.array([0.114, 0.587, 0.299])

    def __init__(self):
        self.weights = self.STANDARD.copy()     # blue, green, red
        self.n = 0
        self.prev = None

    def __call__(self, frame):
        if frame.ndim == 2:
            return frame
        phase = self.n % self.EVERY
        self.n += 1
        if phase == 0:
            self.prev = frame[::6, ::6].reshape(-1, 3).astype(np.float32)
        elif phase == 1 and self.prev is not None:
            self._measure(frame[::6, ::6].reshape(-1, 3).astype(np.float32))
        return cv2.transform(frame, self.weights.reshape(1, 3))

    def _measure(self, cur):
        if cur.shape != self.prev.shape:
            return
        diff, level = cur - self.prev, 0.5 * (cur + self.prev)
        # Only pixels that did not move, were not clipped and have some light.
        size = np.abs(diff).sum(1)
        ok = (size <= 3.0 * np.median(size) + 1.0) & (level.min(1) > 3) & (level.max(1) < 250)
        if ok.sum() < 500:
            return
        cov = np.cov(diff[ok].T) + np.eye(3)    # +1: rounding noise keeps it well behaved
        best = np.clip(np.linalg.solve(cov, level[ok].mean(0)), 0.0, None)
        if not np.isfinite(best).all() or best.sum() <= 0:
            return
        best = np.clip(best / best.sum(), 0.05, 0.85)
        # Slowly, so that the changing mix does not look like motion.
        self.weights += 0.1 * (best / best.sum() - self.weights)
