"""PyInstaller entry point for the standalone setup-ready-gui desktop binary.

Launches the PySide6 doctor window. Qt (PySide6/shiboken) is bundled by the spec; the heavy
libraries the doctor CHECKS (numpy/torch/mediapipe/...) are not - those are inspected on the
target interpreter, not tools of this binary.
"""
from setup_ready.doctor_gui import main

if __name__ == "__main__":
    raise SystemExit(main())
