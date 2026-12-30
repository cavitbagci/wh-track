from make_profile import slider, spline


def test_encoding_matches_what_opentrack_writes():
    # Byte for byte from a profile saved by opentrack 2026.1.0.
    head = r"@Variant(\x00\x00\x00\x7f\x00\x00\x00"
    assert spline((3, 0), (30, 180)) == head + r"\x0f" + "".join(f"\\x{b:02x}" for b in
        b"QList<QPointF>\0\0\0\0\x02@\x08" + b"\0" * 14 + b"@>" + b"\0" * 6 + b"@f\x80" + b"\0" * 5) + ")"
    assert slider(2.5, 0.05, 2.5).startswith(head + r"\x18\x3a\x3a")
