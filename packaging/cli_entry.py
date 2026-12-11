"""PyInstaller entry point for the standalone rigdoctor binary.

The frozen binary runs the host checks natively and delegates the Python-env checks to
an external interpreter (see rigdoctor.envprobe). It never imports numpy/torch/mediapipe;
those are checked on the target interpreter, not bundled.
"""
from rigdoctor.doctor import main

if __name__ == "__main__":
    raise SystemExit(main())
