"""Threads, UDP and recording, with a fake camera on a private port."""
import socket
import struct
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import synth

from whtrack import config, engine

pytestmark = pytest.mark.skipif(not Path(config.load("x")["model_dir"]).is_dir(), reason="opentrack yok")


class FakeCamera:
    status = "Kamera hazır"

    def __init__(self, *_):
        self.img = synth.render(20)
        self.t0 = time.perf_counter()

    def next(self, seen, timeout=0.05):
        time.sleep(1 / 60)
        return seen + 1, self.img, time.perf_counter()

    def close(self):
        pass


def test_engine_streams_pose_and_records(monkeypatch, tmp_path):
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    rx.settimeout(5)
    monkeypatch.setattr(engine, "Camera", FakeCamera)
    e = engine.Engine({**config.load("x"), "port": rx.getsockname()[1]})
    try:
        yaws = [struct.unpack("<6d", rx.recv(64))[3] for _ in range(30)]
        assert -28 < yaws[-1] < -12
        e.start_recording(tmp_path / "a.avi")
        time.sleep(0.5)
        e.stop_recording()
        e.recenter()
        time.sleep(0.4)
        while True:
            rx.setblocking(False)
            try:
                last = struct.unpack("<6d", rx.recv(64))
            except BlockingIOError:
                break
        assert abs(last[3]) < 1 and e.error is None
        print("latency p95 ms", np.percentile(e.latency, 95), "fps", e.fps)
    finally:
        e.close()
        rx.close()
    assert len(np.load(tmp_path / "a.npy")) > 10 and (tmp_path / "a.avi").stat().st_size > 10000
