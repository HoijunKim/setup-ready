# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-14

First public release.

### Added
- Health check CLI (`setup-ready`): Python version, numpy ABI and OpenCV GUI checks, NVIDIA
  driver, torch build and GPU memory, webcam and serial devices, workspace write access and
  free disk. JSON output and CI-friendly exit codes.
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
- Desktop GUI (`setup-ready-gui`, PySide6): a project picker (presets or a project folder),
  one-click fixes, functional
  self-tests, a package manager and an environment manager. English and Korean, light and
  dark themes that meet WCAG AA contrast, keyboard shortcuts and keyboard-reachable filters.
- Standalone binaries for Windows, macOS and Linux.

### Security
- Child interpreters never import modules from the working directory being checked.

[Unreleased]: https://github.com/HoijunKim/setup-ready/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/HoijunKim/setup-ready/releases/tag/v0.1.0
