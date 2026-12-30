"""Face localisation and head pose from the ONNX models shipped with opentrack.

Crop, normalisation and axis conventions follow opentrack's NeuralNet tracker
(tracker-neuralnet/model_adapters.cpp, ftnoir_tracker_neuralnet.cpp), so the
output has the same signs as that tracker.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from . import rot

HEAD_SIZE_MM = 200.0


@dataclass
class Face:
    quat: np.ndarray      # image convention, (w, x, y, z)
    center: tuple         # pixels
    size: float           # pixels
    box: tuple            # x0, y0, x1, y1 in pixels
    sigma_deg: float      # the network's own rotation uncertainty


@dataclass
class Pose:
    quat: np.ndarray      # opentrack world convention
    pos: np.ndarray       # millimetres, x forward, y up, z right
    sigma_deg: float = 0.0


def _session(path, threads, use_gpu):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    opt.inter_op_num_threads = 1
    opt.log_severity_level = 3
    # Idle worker threads must not burn CPU that DCS needs.
    opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
    providers = ["CPUExecutionProvider"]
    if use_gpu:
        opt.enable_mem_pattern = False
        providers.insert(0, "DmlExecutionProvider")
    return ort.InferenceSession(str(path), opt, providers=providers)


class PoseNet:
    def __init__(self, model_dir, model="head-pose-0.4-small-f32.onnx", threads=3, use_gpu=False):
        model_dir = Path(model_dir)
        for name in ("head-localizer.onnx", model):
            if not (model_dir / name).is_file():
                raise FileNotFoundError(f"Model bulunamadı: {model_dir / name}")
        self.loc = _session(model_dir / "head-localizer.onnx", 1, False)
        self.net = _session(model_dir / model, threads, use_gpu)
        self.loc_h, self.loc_w = self.loc.get_inputs()[0].shape[2:]
        self.net_in = self.net.get_inputs()[0].name
        self.net_size = self.net.get_inputs()[0].shape[2]
        self.outputs = [o.name for o in self.net.get_outputs()]
        version = self.net.get_modelmeta().version
        self.legacy = not 2 <= version <= 4

    def locate(self, gray):
        """Search the whole frame. Returns (score, box)."""
        h, w = gray.shape
        x = cv2.resize(gray, (self.loc_w, self.loc_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        # Unlike opentrack we brighten dark frames here: the localizer goes
        # blind at about a tenth of normal brightness otherwise.
        gain = np.clip(150.0 / max(np.percentile(x[::2, ::2], 97), 1.0), 1.0, 20.0)
        x = (np.minimum(x * gain, 255.0) / 255.0 - 0.5).astype(np.float32)[None, None]
        r = self.loc.run(None, {"x": x})[0][0]
        score = 1.0 / (1.0 + np.exp(-float(np.clip(r[0], -50, 50))))
        b = 0.5 * (r[1:5] + 1.0) * np.array([w, h, w, h])
        return score, tuple(float(v) for v in b)

    def estimate(self, gray, box):
        h, w = gray.shape
        x0, y0, x1, y1 = box
        patch = max(x1 - x0, y1 - y0)
        if not np.isfinite(patch) or patch < 16 or patch > 3 * max(w, h):
            return None
        cx = float(np.clip((x0 + x1) / 2, 0, w - 1))
        cy = float(np.clip((y0 + y1) / 2, 0, h - 1))
        n = max(2, int(round(patch)))
        crop = cv2.getRectSubPix(gray, (n, n), (cx, cy))
        crop = cv2.resize(crop, (self.net_size, self.net_size), interpolation=cv2.INTER_AREA)
        cum = np.cumsum(np.bincount(crop.ravel(), minlength=256))
        bright = int(np.argmax(cum > int(crop.size * 0.9)))
        alpha = 0.45 / max(5, bright) if bright < 127 else 1.0 / 255.0
        x = (crop.astype(np.float32) * alpha - 0.5)[None, None]
        out = dict(zip(self.outputs, self.net.run(None, {self.net_in: x})))

        half = 0.5 * patch
        px, py, ps = (float(v) for v in out["pos_size"][0])
        qx, qy, qz, qw = out["quat"][0].astype(float)
        q = rot.normalize(np.array([qw, qx, qy, qz]))
        if self.legacy:
            q = image_to_world_quat(q)
        b = out["box"][0].astype(float)
        tril = out.get("rotaxis_scales_tril")
        sigma = float(np.degrees(np.linalg.norm(tril[0]) / np.sqrt(3))) if tril is not None else 0.0
        face = Face(q, (cx + half * px, cy + half * py), half * ps,
                    (cx + half*b[0], cy + half*b[1], cx + half*b[2], cy + half*b[3]), sigma)
        ok = np.all(np.isfinite([*q, *face.center, face.size, *face.box, sigma])) and face.size > 4
        return face if ok else None


def image_to_world_quat(q):
    w, x, y, z = q
    return np.array([w, -z, -y, -x])


def focal_lengths(fov_diag_deg, width, height):
    """Normalised focal lengths (half image width / height = 1)."""
    t = np.tan(np.radians(fov_diag_deg) / 2)
    a = width / height
    return np.sqrt(1 + 1 / a**2) / t, np.sqrt(1 + a**2) / t


def face_to_world(face, width, height, fov_deg, neck_offset_mm=100.0):
    fw, fh = focal_lengths(fov_deg, width, height)
    x = -(fw * width * 0.5) / (2 * face.size) * HEAD_SIZE_MM
    p = np.array([x, (face.center[1] / height * 2 - 1) * x / fh,
                  (face.center[0] / width * 2 - 1) * x / fw])
    q = rot.mul(rot.between(np.array([-1.0, 0, 0]), p), image_to_world_quat(face.quat))
    q = rot.normalize(q)
    # Move the origin from the face towards the neck: turning the head then
    # no longer looks like sideways movement.
    p = p + rot.to_matrix(q) @ np.array([-neck_offset_mm, 0.0, 0.0])
    return Pose(q, p, face.sigma_deg)


def to_opentrack(q, pos):
    """(TX, TY, TZ in cm, Yaw, Pitch, Roll in degrees)."""
    r = rot.to_matrix(q)
    yaw = np.arctan2(r[2, 0], r[0, 0])
    pitch = -np.arctan2(-r[1, 0], np.hypot(r[2, 0], r[0, 0]))
    roll = -np.arctan2(-r[1, 2], r[1, 1])
    return (-pos[2] * 0.1, pos[1] * 0.1, -pos[0] * 0.1,
            *(float(np.degrees(a)) for a in (yaw, pitch, roll)))
