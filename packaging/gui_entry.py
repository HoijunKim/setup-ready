"""PyInstaller entry point for the standalone setup-ready-gui desktop binary.

Opens the web UI in the OS webview (pywebview). The heavy libraries the doctor CHECKS
(numpy/torch/mediapipe/...) are not bundled - those are inspected on the target interpreter.
"""
from setup_ready.gui_web import main

if __name__ == "__main__":
    raise SystemExit(main())
