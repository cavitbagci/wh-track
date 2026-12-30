"""Ölçüm.
  python bench.py %USERPROFILE%\\.wh-track\\kayitlar\\kayit_X.avi [--model AD] [--gpu]   kaydı yeniden oynat
  python bench.py --udp 20        4242 portuna gelen takibi dinle (opentrack kapalıyken;
                                  AITrack ile aynı ölçüm için)
"""
import argparse
import socket
import struct
import time
from pathlib import Path

import cv2
import numpy as np

from whtrack import config


def jitter(yp, t):
    """Std around a 1 s moving average: tremble, not slow posture drift."""
    n = max(3, int(1.0 / np.median(np.diff(t))) | 1)
    if len(yp) < 2 * n:
        return np.full(yp.shape[1], np.nan)
    k = np.ones(n) / n
    slow = np.stack([np.convolve(c, k, "valid") for c in yp.T], 1)
    return (yp[n // 2:len(yp) - n // 2] - slow).std(0)


def replay(path, cfg):
    from whtrack.app import STEPS
    from whtrack.pipeline import Pipeline
    from whtrack.state import TRACKING
    cv2.setNumThreads(2)
    times = np.load(Path(path).with_suffix(".npy"))
    times -= times[0]
    video, pipe = cv2.VideoCapture(path), Pipeline(cfg)
    rows, cost = [], []
    for t in times:
        ok, frame = video.read()
        if not ok:
            break
        gray = frame[:, :, 0]
        a = time.perf_counter()
        r = pipe.process(gray, t)
        cost.append((time.perf_counter() - a) * 1000)
        nan = (np.nan,) * 6
        rows.append((t, r.state == TRACKING, r.sigma, *(r.raw or nan), *(r.values or nan), gray[::8, ::8].mean()))
    d = np.array(rows, float)
    print(f"{len(d)} kare, {1 / np.median(np.diff(d[:, 0])):.1f} fps, işlem ortanca {np.median(cost):.1f} ms, "
          f"%95 {np.percentile(cost, 95):.1f} ms, ortalama parlaklık {d[:, 15].mean():.0f}/255")
    print("bölüm    takip%  belirsizlik  ham titreme(y,p)  çıkış titremesi(y,p)  yaw aralığı   pitch aralığı  en büyük adım")
    start = 0
    for sec, _, name in STEPS:
        s = d[(d[:, 0] >= start) & (d[:, 0] < start + sec)]
        start += sec
        s = s[np.isfinite(s[:, 12])]
        if len(s) < 10:
            print(f"{name:8} veri yok")
            continue
        raw = s[np.isfinite(s[:, 6])]
        jr, jo = jitter(raw[:, 6:8], raw[:, 0]) if len(raw) > 9 else (np.nan,) * 2, jitter(s[:, 12:14], s[:, 0])
        step = np.abs(np.diff(s[:, 12:14], axis=0)).max()
        sig = s[np.isfinite(s[:, 2]), 2]
        print(f"{name:8} {s[:, 1].mean() * 100:5.1f}  {np.median(sig) if len(sig) else np.nan:8.1f}      {jr[0]:.2f} {jr[1]:.2f}"
              f"          {jo[0]:.3f} {jo[1]:.3f}          {s[:, 12].min():+4.0f}..{s[:, 12].max():+4.0f}"
              f"     {s[:, 13].min():+4.0f}..{s[:, 13].max():+4.0f}     {step:.1f}°")


def listen(seconds, port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", port))
    s.settimeout(1)
    print(f"{seconds:.0f} sn kıpırdamadan bekle...")
    end, rows = time.perf_counter() + seconds, []
    while time.perf_counter() < end:
        try:
            data = s.recv(256)
        except socket.timeout:
            continue
        if len(data) == 48:
            rows.append((time.perf_counter(), *struct.unpack("<6d", data)))
    if len(rows) < 30:
        print("Yeterli veri gelmedi: takip programı çalışıyor mu?")
        return
    d = np.array(rows)
    j, gaps = jitter(d[:, 4:7], d[:, 0]), np.diff(d[:, 0])
    print(f"{1 / np.median(gaps):.0f} paket/sn, titreme yaw {j[0]:.3f}° pitch {j[1]:.3f}° roll {j[2]:.3f}°, "
          f"en uzun boşluk {gaps.max() * 1000:.0f} ms, en büyük adım {np.abs(np.diff(d[:, 4:6], axis=0)).max():.1f}°")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--udp", type=float, metavar="SANİYE")
    ap.add_argument("--model")
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    cfg = config.load()
    cfg["model"] = a.model or cfg["model"]
    cfg["gpu"] = a.gpu or cfg["gpu"]
    if a.udp:
        listen(a.udp, cfg["port"])
    elif a.video:
        replay(a.video, cfg)
    else:
        ap.print_help()
