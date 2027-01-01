import collections
import ctypes
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera
from .output import UdpOut
from .pipeline import Pipeline


def keep_responsive():
    """Stop Windows from slowing us down while DCS has the focus."""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    h = ctypes.c_void_p(k.GetCurrentProcess())
    k.SetPriorityClass(h, 0x8000)                       # ABOVE_NORMAL
    state = (ctypes.c_ulong * 3)(1, 0x1 | 0x4, 0)       # no EcoQoS, honour timers
    k.SetProcessInformation(h, 4, ctypes.byref(state), ctypes.sizeof(state))


class Recorder:
    """Lossless grey video plus frame times, for bench.py."""

    def __init__(self, path, fps):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.video = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (640, 480), False)
        if not self.video.isOpened():
            raise RuntimeError("Kayıt dosyası açılamadı")
        self.times = []

    def add(self, gray, t):
        self.video.write(gray)
        self.times.append(t)

    def close(self):
        self.video.release()
        np.save(self.path.with_suffix(".npy"), np.array(self.times))


class Engine:
    def __init__(self, cfg):
        self.cfg = cfg
        cv2.setNumThreads(2)
        self.pipe = Pipeline(cfg)
        self.out = UdpOut(cfg["ip"], cfg["port"])
        self.cam = Camera(cfg["camera"], cfg["fps"])
        self.lock = threading.Lock()
        self.recorder = None
        self.result = None
        self.preview = None
        self.error = None
        self.latency = collections.deque(maxlen=120)
        self.stamps = collections.deque(maxlen=60)
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True, name="tracker")
        self.thread.start()

    def _run(self):
        seen = 0
        try:
            while self.running:
                item = self.cam.next(seen)
                if item is None:
                    continue
                seen, gray, stamp = item
                with self.lock:
                    if self.recorder:
                        self.recorder.add(gray, stamp)
                    res = self.pipe.process(gray, stamp)
                    if res.values:
                        self.out.send(res.values)
                    self.result, self.preview = res, self.pipe.image
                self.latency.append((time.perf_counter() - stamp) * 1000)
                self.stamps.append(stamp)
        except Exception:
            self.error = traceback.format_exc()

    @property
    def fps(self):
        s = list(self.stamps)
        if len(s) < 2 or time.perf_counter() - s[-1] > 1:
            return 0.0
        return (len(s) - 1) / (s[-1] - s[0])

    def recenter(self):
        with self.lock:
            self.pipe.recenter()

    def set_smoothing(self, smoothing, response, lock):
        with self.lock:
            self.pipe.set_smoothing(smoothing, response, lock)

    def start_recording(self, path):
        with self.lock:
            self.recorder = Recorder(path, self.cfg["fps"])

    def stop_recording(self):
        with self.lock:
            rec, self.recorder = self.recorder, None
        if rec:
            rec.close()

    def close(self):
        self.running = False
        self.thread.join(3)
        self.stop_recording()
        self.cam.close()
        self.out.close()
