"""logo.svg -> wh-track.ico. Çalıştır: python assets/make_icon.py"""
import struct
from pathlib import Path

from PySide6.QtCore import QBuffer, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

HERE = Path(__file__).parent
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def render(size):
    # Draw large and shrink: cleaner edges at 16 px than drawing small.
    big = QImage(1024, 1024, QImage.Format_ARGB32_Premultiplied)
    big.fill(Qt.transparent)
    p = QPainter(big)
    p.setRenderHint(QPainter.Antialiasing)
    QSvgRenderer(str(HERE / "logo.svg")).render(p)
    p.end()
    while big.width() >= size * 4:
        big = big.scaled(big.width() // 2, big.width() // 2, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    return big.scaled(size, size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)


def png(image):
    buf = QBuffer()
    buf.open(QIODevice.WriteOnly)
    image.save(buf, "PNG")
    return bytes(buf.data())


if __name__ == "__main__":
    app = QGuiApplication([])
    blobs = [png(render(s)) for s in SIZES]
    offset, table = 6 + 16 * len(SIZES), b""
    for s, b in zip(SIZES, blobs):
        table += struct.pack("<4B2H2I", s % 256, s % 256, 0, 0, 1, 32, len(b), offset)
        offset += len(b)
    (HERE / "wh-track.ico").write_bytes(struct.pack("<3H", 0, 1, len(SIZES)) + table + b"".join(blobs))
