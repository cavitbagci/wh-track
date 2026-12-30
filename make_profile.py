"""opentrack profilini yazar: python make_profile.py <çıktı.ini>  (var olanın üstüne yazmaz)"""
import struct
import sys


def variant(type_name, payload):
    raw = struct.pack(">I", 127) + struct.pack(">I", len(type_name) + 1) + type_name + b"\0" + payload
    return "@Variant(" + "".join(f"\\x{b:02x}" for b in raw) + ")"


def spline(*points):
    return variant(b"QList<QPointF>", struct.pack(">I", len(points)) + b"".join(struct.pack(">2d", *p) for p in points))


def slider(cur, lo, hi):
    return variant(b"::options::slider_value", struct.pack(">3d", cur, lo, hi))


# Turning the head x degrees turns the view y degrees. Small angles stay calm
# for reading instruments, large ones still reach the tail.
PROFILE = f"""[migrations]
last-migration-at=20220126_00~

[modules]
tracker-dll=udp

[opentrack-ui]
keycode-center=Num+5

[udp-tracker]
port=4242

[accela-sliders]
rotation-sensitivity={slider(0.5, 0.05, 2.5)}
translation-sensitivity={slider(0.5, 0.05, 1.5)}
rotation-deadzone={slider(0, 0, 0.2)}
translation-deadzone={slider(0, 0, 1)}

[opentrack-mappings]
yaw-alt-axis-sign=false
yaw-max-value=45
pitch-alt-axis-sign=false
pitch-max-value=45

[spline-yaw]
points={spline((2, 0), (10, 22), (20, 75), (30, 130), (40, 180))}

[spline-pitch]
points={spline((2, 0), (10, 22), (20, 65), (30, 110))}
"""

if __name__ == "__main__":
    with open(sys.argv[1], "x", encoding="utf-8", newline="\r\n") as f:
        f.write(PROFILE)
    print("yazıldı:", sys.argv[1])
