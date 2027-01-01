import threading
import time

import cv2

from .enhance import GrayMixer


class Camera:
    """Reads on its own thread and only ever hands out the newest frame."""

    def __init__(self, index=0, fps=60):
        self.index, self.fps = index, fps
        self.mix = GrayMixer()
        self.cond = threading.Condition()
        self.frame = None
        self.stamp = 0.0
        self.seq = 0
        self.status = "Kamera açılıyor"
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True, name="camera")
        self.thread.start()

    def _open(self):
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            return cap
        cap.release()
        return None

    def _run(self):
        while self.running:
            cap = self._open()
            if cap is None:
                self.status = "Kamera açılamadı (takılı mı, AITrack açık mı?)"
                time.sleep(1.0)
                continue
            last = time.perf_counter()
            while self.running:
                ok, frame = cap.read()
                now = time.perf_counter()
                if ok:
                    last = now
                    gray = self.mix(frame)
                    with self.cond:
                        self.frame, self.stamp = gray, now
                        self.seq += 1
                        self.status = "Kamera hazır"
                        self.cond.notify_all()
                elif now - last > 1.0:
                    self.status = "Kamera koptu, yeniden bağlanılıyor"
                    break
                else:
                    time.sleep(0.002)
            cap.release()

    def next(self, seen, timeout=0.05):
        """Newest frame after sequence number `seen`: (seq, frame, stamp) or None."""
        with self.cond:
            if not self.cond.wait_for(lambda: self.seq > seen, timeout):
                return None
            return self.seq, self.frame, self.stamp

    def close(self):
        self.running = False
        self.thread.join(3)
