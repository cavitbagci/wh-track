"""End to end on rendered heads with known angles. Needs opentrack's models."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import synth

from whtrack import config
from whtrack.pipeline import Pipeline
from whtrack.state import HOLDING, TRACKING

CFG = config.load("missing")
pytestmark = pytest.mark.skipif(not Path(CFG["model_dir"]).is_dir(), reason="opentrack yok")


def test_tracks_known_angles_past_45_degrees():
    pipe, yaw = Pipeline(CFG), []
    angles = np.r_[np.zeros(10), np.linspace(0, 60, 40), np.full(20, 60)]
    with ThreadPoolExecutor(6) as pool:
        frames = list(pool.map(synth.render, angles))
    for i, (a, frame) in enumerate(zip(angles, frames)):
        r = pipe.process(frame, i / 60)
        assert r.state == TRACKING, a
        yaw.append(-r.values[3])
    at45 = yaw[int(np.argmax(angles >= 45))]
    assert abs(yaw[9]) < 5 and 35 < at45 < 55 and 48 < yaw[-1] < 72


def test_dark_image_is_steady_and_empty_scene_is_not_a_face():
    rng = np.random.default_rng(0)
    base, pipe, raw, out = synth.render(10), Pipeline(CFG), [], []
    for i in range(300):
        r = pipe.process(synth.darken(base, 0.1, 4, rng), i / 60)
        assert r.state == TRACKING
        raw.append(r.raw[3:5]); out.append(r.values[3:5])
    print("dark raw", np.std(raw[100:], 0), "out", np.std(out[100:], 0))
    assert np.std(out[100:], 0).max() < 0.35
    held = out[-1]
    empty = np.full_like(base, 45)
    for i in range(300, 400):
        r = pipe.process(synth.darken(empty, 0.1, 4, rng), i / 60)
    assert r.state == HOLDING and np.abs(np.subtract(r.values[3:5], held)).max() < 2
    for i in range(400, 460):
        r = pipe.process(synth.darken(base, 0.1, 4, rng), i / 60)
    assert r.state == TRACKING and np.abs(np.subtract(r.values[3:5], held)).max() < 3
