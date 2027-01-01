import struct

import cv2
import numpy as np
import pytest

from whtrack import config, rot
from whtrack.enhance import Denoiser, GrayMixer, PreviewCleaner
from whtrack.filter import PoseFilter
from whtrack.output import pack
from whtrack.pose import Pose, face_to_world, focal_lengths, to_opentrack
from whtrack.state import HOLDING, TRACKING, Stabilizer

DT = 1 / 60
Z = np.zeros(3)


def yaw_q(deg):
    return rot.from_rotvec(np.radians([0, deg, 0]))


def ypr(q):
    return np.array(to_opentrack(q, Z)[3:])


def default_filter():
    """The filter with the slider positions that ship as default."""
    from whtrack.pipeline import Pipeline
    p = Pipeline(config.load("missing"), net=object())
    return p.filter


def test_packet_layout():
    data = pack((1, 2, 3, 4, 5, 6))
    assert len(data) == 48 and struct.unpack("<6d", data) == (1, 2, 3, 4, 5, 6)
    with pytest.raises(ValueError):
        pack((0, 0, 0, float("nan"), 0, 0))


def test_rotations_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(50):
        a, b = (rot.normalize(rng.normal(size=4)) for _ in range(2))
        assert np.allclose(rot.to_matrix(rot.mul(a, b)), rot.to_matrix(a) @ rot.to_matrix(b))
        assert np.allclose(rot.to_matrix(rot.slerp(a, b, 1)), rot.to_matrix(b))
        assert np.allclose(rot.to_matrix(rot.from_rotvec(rot.to_rotvec(a))), rot.to_matrix(a))
    d, e = np.array([-1.0, 0, 0]), rot.normalize(np.array([-1.0, 0.3, -0.2]))
    assert np.allclose(rot.to_matrix(rot.between(d, e)) @ d, e)


def test_axes_are_independent():
    assert np.allclose(np.abs(ypr(yaw_q(30))), [30, 0, 0], atol=1e-6)
    assert np.allclose(np.abs(ypr(rot.from_rotvec(np.radians([0, 0, 20])))), [0, 20, 0], atol=1e-6)
    assert np.allclose(np.abs(ypr(rot.from_rotvec(np.radians([15, 0, 0])))), [0, 0, 15], atol=1e-6)


def test_focal_length_matches_diagonal_fov():
    fw, fh = focal_lengths(56, 640, 480)
    assert np.isclose(2 * np.degrees(np.arctan(np.hypot(1 / fw, 1 / fh))), 56)
    assert np.isclose(fw * 640, fh * 480)


def test_still_head_is_calm():
    rng = np.random.default_rng(0)
    f, out = default_filter(), []
    for _ in range(1200):
        q = rot.from_rotvec(np.radians(rng.normal(0, 0.4, 3)))
        out.append(ypr(f(q, rng.normal(0, 1, 3), DT, 2.2)[0]))
    std = np.std(out[120:], axis=0)
    print("still std", std)
    assert std.max() < 0.1


def test_fast_turn_has_little_lag():
    f, lag = default_filter(), []
    for i in range(90):
        t = i * DT
        target = np.clip((t - 0.5) * 120, 0, 60)        # 60 degrees in half a second
        got = abs(ypr(f(yaw_q(target), Z, DT, 2.5)[0])[0])
        if 0.7 < t < 0.95:
            lag.append((target - got) / 120 * 1000)
    print("lag ms", np.mean(lag))
    assert np.mean(lag) < 45


def run(stab, seq):
    out = []
    for i, m in enumerate(seq):
        r = stab.update(None if m is None else Pose(yaw_q(m), Z, 2.0), i * DT)
        out.append(None if r is None else abs(ypr(r[0])[0]))
    return out


def test_loss_holds_and_return_does_not_jump():
    s = Stabilizer(PoseFilter())
    out = run(s, [None] * 5 + [20] * 60 + [None] * 120)
    assert out[:5] == [None] * 5
    assert s.state == HOLDING and abs(out[-1] - 20) < 0.5
    out = run_more(s, [-5] * 60, 185)
    assert abs(out[-1] - 5) < 0.1 and s.state == TRACKING
    signed = np.array([20.0] + SIGNED)
    assert np.abs(np.diff(signed)).max() < 4            # 25 degrees spread over 200 ms


SIGNED = []


def run_more(s, seq, start):
    SIGNED.clear()
    sign = np.sign(ypr(yaw_q(1))[0])
    for i, m in enumerate(seq):
        SIGNED.append(sign * ypr(s.update(Pose(yaw_q(m), Z, 2.0), (start + i) * DT)[0])[0])
    return [abs(v) for v in SIGNED]


def test_single_outlier_is_ignored_but_real_move_is_followed():
    s = Stabilizer(PoseFilter())
    out = run(s, [10] * 60 + [70] + [10] * 60)
    assert max(abs(v - 10) for v in out) < 0.5
    s = Stabilizer(PoseFilter())
    out = run(s, [10] * 60 + [70] * 60)
    assert abs(out[-1] - 70) < 0.5
    assert np.abs(np.diff(out)).max() < 10


def test_coasting_is_bounded():
    s = Stabilizer(PoseFilter())
    out = run(s, list(np.linspace(0, 40, 30)) + [None] * 60)
    assert 0 <= out[-1] - out[29] < 12
    assert out[-1] == out[-20]


def test_denoiser_reduces_noise_and_follows_motion():
    rng = np.random.default_rng(0)
    base = np.full((480, 640), 30, np.float32)
    d = Denoiser(0.7)
    for _ in range(60):
        out = d(np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8))
    assert out.std() < 4
    moved = base.copy()
    moved[200:300, 200:300] = 80
    out = d(np.clip(moved + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8))
    assert out[220:280, 220:280].mean() > 70


def test_denoiser_handles_blobby_sensor_noise():
    # Demosaicing spreads noise over neighbours; it must not pass for motion.
    rng = np.random.default_rng(0)
    d = Denoiser(0.7)

    def frame(img):
        noise = cv2.GaussianBlur(rng.normal(0, 25, img.shape).astype(np.float32), (0, 0), 0.8)
        return np.clip(img + noise, 0, 255).astype(np.uint8)
    base = np.full((480, 640), 60, np.float32)
    raw = frame(base).std()
    for _ in range(60):
        out = d(frame(base))
    assert out.std() < 0.6 * raw


def test_preview_is_clean_and_shows_only_the_current_frame():
    rng, clean = np.random.default_rng(0), PreviewCleaner()

    def frame(x):
        img = np.full((480, 640), 12, np.float32)
        img[120:360, x:x + 160] = 45
        n = cv2.GaussianBlur(rng.normal(0, 18, img.shape).astype(np.float32), (0, 0), 0.7)
        return np.clip(img + n, 0, 255).astype(np.uint8)
    for _ in range(10):
        clean(frame(60))
    last = frame(400)
    out = clean(last)
    assert np.array_equal(out, PreviewCleaner()(last))      # nothing left of earlier frames
    face, grain = out[110:250, 320:400], cv2.resize(last, (480, 360), interpolation=cv2.INTER_AREA)
    assert face.mean() > 2 * out[110:250, 60:140].mean()
    assert face.std() / face.mean() < 0.5 * grain[110:250, 320:400].std() / grain[110:250, 320:400].mean()


def test_still_zone_stops_wander_without_sticking():
    rng = np.random.default_rng(0)
    drift = np.cumsum(rng.normal(0, 0.02, (900, 3)), 0)         # slow wander
    drift -= np.linspace(0, 1, 900)[:, None] * drift[-1]
    drift *= 0.25 / drift.std()
    noisy = [rot.from_rotvec(np.radians(d + rng.normal(0, 0.4, 3))) for d in drift]

    def travel(lock):
        f = default_filter()
        f.lock = lock
        o = np.array([ypr(f(q, Z, DT, 2.2)[0]) for q in noisy])
        return np.abs(np.diff(o[120:], axis=0)).sum()
    assert travel(1.0) < 0.5 * travel(0.0)

    f, err = default_filter(), []
    for i in range(480):                                        # 3 degrees per second
        target = max(i * DT - 2, 0) * 3
        err.append(target - abs(ypr(f(yaw_q(target), Z, DT, 2.2)[0])[0]))
    assert max(err) < 1.5


def test_gray_mixer_prefers_the_clean_channel():
    rng = np.random.default_rng(0)
    mix = GrayMixer()

    def frame():
        f = 60 + rng.normal(size=(480, 640, 3)) * [22, 15, 8]
        return np.clip(f, 0, 255).astype(np.uint8)
    frames = [frame() for _ in range(11)]       # not a multiple of EVERY: pairs differ
    for i in range(600):
        out = mix(frames[i % 11])
    blue, green, red = mix.weights
    assert red > green > blue and np.isclose(mix.weights.sum(), 1)
    assert out.std() < 0.85 * cv2.cvtColor(frame(), cv2.COLOR_BGR2GRAY).std()
    assert abs(out.mean() - 60) < 1.5


def test_config_round_trip(tmp_path):
    cfg = config.load(tmp_path / "none.toml")
    cfg["smoothing"], cfg["gpu"] = 77, True
    config.save(cfg, tmp_path / "c.toml")
    assert config.load(tmp_path / "c.toml") == cfg
