# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-15

First public release.

### Added
- Health check CLI (`setup-ready`): Python version, numpy ABI and OpenCV GUI checks, NVIDIA
  driver, torch build and GPU memory, webcam and serial devices, workspace write access and
  free disk. JSON output, CI-friendly exit codes and `--version`.
- Project profiles (`--profile`): presets that follow the requirement files of PyTorch,
  Hugging Face Transformers, Ultralytics YOLO, ComfyUI, Whisper, llama-cpp-python and
  OpenCV/MediaPipe, with minimum versions, required tools (ffmpeg), Python floors and GPU
  memory. The default overview shows one readiness row per preset.
- Project requirements (`--requirements`): checks any folder's `requirements.txt` or
  `pyproject.toml` against the target interpreter, with its environment markers. A file with
  pip options such as its own package index, or with hashes, is only ever installed whole
  (`pip install -r`).
- `--fix` installs torch-family packages first from the GPU-matched wheel index, then the rest.
- PyTorch provisioner: picks the official CUDA (or CPU) wheel for the installed driver,
  installs it into the target environment and verifies it with a GPU matmul.
- Desktop window (`setup-ready-gui`) on Windows, macOS and Linux, through the system webview
  (pywebview): use-case cards with one-click setup, per-check fixes that show their exact
  command first, functional self-tests, a package manager, an environment manager, an activity
  log, a command palette and drag-and-drop of a project folder. English and Korean, light and
  dark. When the window cannot start, it says why and how to fix it, then shows the report in
  the terminal.
- A target environment without pip is reported, and fixes add pip first (`ensurepip`).
- Standalone binaries for Windows, macOS and Linux.

### Security
- Child interpreters never import modules from the working directory being checked.
- The desktop window's bridge answers only the app's own page: every call carries a key made
  per launch, the page is served with a content security policy, and the window returns to the
  app if anything navigates it elsewhere.

[Unreleased]: https://github.com/HoijunKim/setup-ready/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/HoijunKim/setup-ready/releases/tag/v0.1.0
