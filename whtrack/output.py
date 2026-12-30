import math
import socket
import struct


def pack(values):
    """opentrack 'UDP over network': six doubles TX TY TZ Yaw Pitch Roll."""
    values = tuple(float(v) for v in values)
    if len(values) != 6 or not all(map(math.isfinite, values)):
        raise ValueError("six finite values expected")
    return struct.pack("<6d", *values)


class UdpOut:
    def __init__(self, ip="127.0.0.1", port=4242):
        self.addr = (ip, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

    def send(self, values):
        try:
            self.sock.sendto(pack(values), self.addr)
        except OSError:
            pass  # opentrack not listening yet

    def close(self):
        self.sock.close()
