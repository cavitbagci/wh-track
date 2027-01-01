import sys
import time
import traceback

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QFormLayout, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget)

from . import config
from .engine import Engine, keep_responsive
from .enhance import PreviewCleaner
from .state import TRACKING

# (seconds, instruction, segment name used by bench.py)
STEPS = [(3, "Hazırlan: ekrana düz bak", "hazir"),
         (8, "Kıpırdamadan ekrana bak", "sabit"),
         (10, "Yavaşça sağa ve sola dön, birkaç kez", "yaw"),
         (8, "Yavaşça yukarı ve aşağı bak, birkaç kez", "pitch"),
         (6, "Başını sola/sağa HIZLI çevir", "hizli"),
         (5, "Kıpırdamadan ekrana bak", "sabit2")]


class Window(QWidget):
    def __init__(self, cfg):
        super().__init__()
        self.cfg, self.engine, self.rec_start = cfg, None, None
        self.clean = PreviewCleaner()
        self.setWindowTitle("wh-track - opentrack için kafa takibi")
        self.view = QLabel("Durduruldu", alignment=Qt.AlignCenter)
        self.view.setFixedSize(480, 360)
        self.view.setStyleSheet("background:#111;color:#aaa;font-size:16px")
        self.info = QLabel()
        self.info.setMinimumHeight(56)
        self.info.setWordWrap(True)
        self.toggle = QPushButton("Durdur", clicked=self.on_toggle)
        self.center = QPushButton("Ortala", clicked=self.on_center)
        self.record = QPushButton("Test kaydı (40 sn)", clicked=self.on_record)
        self.preview = QCheckBox("Önizleme", checked=True)
        row = QHBoxLayout()
        for w in (self.toggle, self.center, self.record, self.preview):
            row.addWidget(w)
        self.sliders = {}
        form = QFormLayout()
        for key, label in (("smoothing", "Dururken yumuşatma"), ("response", "Harekette tepki"),
                           ("lock", "Dururken kilit")):
            s = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=int(cfg[key]))
            s.valueChanged.connect(self.on_slider)
            self.sliders[key] = s
            form.addRow(label, s)
        box = QVBoxLayout(self)
        for part in (self.view, self.info):
            box.addWidget(part)
        box.addLayout(form)
        box.addLayout(row)
        self.timer = QTimer(self, interval=66, timeout=self.refresh)
        self.timer.start()
        self.start()

    def start(self):
        try:
            self.engine = Engine(self.cfg)
        except Exception as e:
            traceback.print_exc()
            QMessageBox.critical(self, "wh-track", str(e))
        self.toggle.setText("Durdur" if self.engine else "Başlat")

    def stop(self):
        if self.engine:
            self.engine.close()
        self.engine = self.rec_start = None
        self.record.setEnabled(True)
        self.view.setText("Durduruldu")
        self.toggle.setText("Başlat")

    def on_toggle(self):
        self.stop() if self.engine else self.start()

    def on_center(self):
        if self.engine:
            self.engine.recenter()

    def on_slider(self):
        for key, s in self.sliders.items():
            self.cfg[key] = s.value()
        if self.engine:
            self.engine.set_smoothing(self.cfg["smoothing"], self.cfg["response"], self.cfg["lock"])

    def on_record(self):
        if self.engine and self.rec_start is None:
            try:
                name = time.strftime("kayit_%Y%m%d_%H%M%S.avi")
                self.engine.start_recording(config.RECORDINGS / name)
            except Exception as e:
                QMessageBox.critical(self, "wh-track", str(e))
                return
            self.rec_start = time.perf_counter()
            self.record.setEnabled(False)

    def recording_text(self):
        left = time.perf_counter() - self.rec_start
        for seconds, text, _ in STEPS:
            if left < seconds:
                return f"● KAYIT: {text} ({int(seconds - left) + 1})"
            left -= seconds
        self.engine.stop_recording()
        self.rec_start = None
        self.record.setEnabled(True)
        return ""

    def refresh(self):
        e = self.engine
        if not e:
            self.info.setText("")
            return
        if e.error:
            error = e.error
            self.stop()
            QMessageBox.critical(self, "wh-track", error)
            return
        rec = self.recording_text() if self.rec_start is not None else ""
        r, img = e.result, e.preview
        if e.fps == 0 or r is None:
            self.view.setText(e.cam.status)
            self.info.setText(e.cam.status)
            return
        lat = max(e.latency) if e.latency else 0
        text = f"<b>{r.state.upper()}</b> &nbsp; {e.fps:.0f} fps &nbsp; en kötü işlem süresi {lat:.0f} ms"
        dark = img[::8, ::8].mean() < 14
        if r.state == TRACKING:
            text += f" &nbsp; belirsizlik {r.sigma:.1f}°"
        if r.values:
            text += "<br>Yaw {3:+.1f}° &nbsp; Pitch {4:+.1f}° &nbsp; Roll {5:+.1f}°".format(*r.values)
        if rec:
            text = f"<b style='color:#d33;font-size:16px'>{rec}</b>"
        elif dark:
            text += "<br><span style='color:#d80'>Görüntü çok karanlık: yüzüne biraz ışık ver.</span>"
        self.info.setText(text)
        if self.isMinimized():
            return
        if not self.preview.isChecked():
            self.view.setText("Önizleme kapalı")
            return
        clean = self.clean(img)
        rgb = cv2.cvtColor(clean, cv2.COLOR_GRAY2RGB)
        if r.box:
            k = clean.shape[1] / img.shape[1]
            x0, y0, x1, y1 = (int(v * k) for v in r.box)
            cv2.rectangle(rgb, (x0, y0), (x1, y1), (60, 220, 90), 2)
        rgb = cv2.flip(rgb, 1).copy()
        h, w = rgb.shape[:2]
        pix = QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888))
        self.view.setPixmap(pix.scaled(self.view.size(), Qt.KeepAspectRatio))

    def closeEvent(self, event):
        self.stop()
        try:
            config.save(self.cfg)
        except OSError:
            traceback.print_exc()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(config.ICON)))
    try:
        cfg = config.load()
    except Exception as e:
        QMessageBox.critical(None, "wh-track", str(e))
        return 1
    if not config.PATH.exists():
        config.save(cfg)
    keep_responsive()
    win = Window(cfg)
    win.show()
    return app.exec()
