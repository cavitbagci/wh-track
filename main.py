import sys


def check():
    """wh-track.exe --check: load everything and run one frame, without window or camera."""
    import cv2  # noqa: F401
    import numpy as np
    from PySide6 import QtWidgets  # noqa: F401

    from whtrack import app, config  # noqa: F401
    from whtrack.pipeline import Pipeline
    result = Pipeline(config.load()).process(np.zeros((480, 640), np.uint8), 0.0)
    return 0 if result.values is None else 1


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(check())
    from whtrack.app import main
    sys.exit(main())
