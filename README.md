# setup-ready

A flutter-doctor-style health check for Python machine-learning workstations, with a
desktop GUI. It answers whether this machine can run a given ML project *right now*: a
well-known one (PyTorch, Hugging Face, YOLO, ComfyUI, Whisper, llama.cpp, OpenCV/MediaPipe)
or your own, from its `requirements.txt` or `pyproject.toml`. It also sets up the right
PyTorch build for the GPU it finds.

- **Checks**: Python version, the project's packages and minimum versions, required
  command-line tools (such as ffmpeg for Whisper), a cross-package numpy ABI check, OpenCV
  GUI-vs-headless detection, the NVIDIA driver, torch build and GPU memory, devices (webcam,
  serial), and the workspace (writable project folder, free disk).
  Every check is pass / warn / fail with an exact fix. The exit code suits CI: 0 means no
  failures, and `--strict` also fails on warnings. A `--fix` whose install fails also exits
  non-zero. The checks only read: nothing is created or changed unless you ask for a fix.
- **PyTorch provisioning**: maps the driver's maximum CUDA version to the highest compatible
  official wheel (cpu, cu118, cu124, cu128, ...), installs it into the target environment
  without admin rights, then verifies it with a real GPU matmul. The official wheels
  bundle the CUDA runtime and cuDNN, so only an NVIDIA driver is needed.
- **Desktop window** on Windows, macOS and Linux: an overview with one card per use case and a
  one-click "fix everything", per-check fixes that show the exact command before it runs, a
  package manager, an environment manager (venv and conda: create, clone, import, export,
  delete), an activity log, a command palette (Ctrl+K) and drag-and-drop of a project folder.
  English and Korean, light and dark. Each scan runs in a fresh child process, so a package
  just installed or removed is never reported from a stale import.

It never installs or replaces GPU drivers by itself. A system CUDA toolkit and admin
elevation (UAC on Windows, sudo on Linux) are reachable only through explicit opt-in flags
(`--system-cuda`, `--elevate`).

## Install

```bash
pipx install setup-ready            # CLI only (needs only `packaging`)
pipx install "setup-ready[gui]"     # CLI + desktop window
```

The window uses the system webview through pywebview: WebView2 on Windows (built into
Windows 10 and 11), WebKit on macOS, and Qt WebEngine on Linux, which `[gui]` installs. On a
minimal Linux system the window may also need a few system libraries; when it cannot start, it
says which (for example `sudo apt install libnss3 libnspr4 libasound2t64 libxkbfile1
libxcb-cursor0`) and shows the report in the terminal instead.

`pip install setup-ready` works too; `pipx` (or `uv tool install`) keeps the doctor out of the
environments it checks. Standalone binaries for Windows, macOS and Linux are attached to each
[GitHub release](https://github.com/HoijunKim/setup-ready/releases). From a checkout:
`pip install -e ".[gui]"`.

### What it checks for

Pick what to check with `--profile` (CLI) or "What to check" in the window. The package lists
follow each project's own requirement files:

| Profile | Packages | Also checks |
|---|---|---|
| `all` (default) | one readiness row per preset below | every category |
| `pytorch` | torch, torchvision, numpy | Python 3.11+ |
| `huggingface` | transformers, torch, accelerate, safetensors (datasets optional) | Python 3.11+ |
| `yolo` | ultralytics, torch>=1.8, torchvision>=0.9, opencv-python>=4.7 | webcam |
| `comfyui` | torch, torchvision, torchsde, numpy>=1.25, einops, transformers>=4.50.3, safetensors>=0.4.2, aiohttp>=3.11.8, av>=17.1, kornia>=0.7.1, spandrel | Python 3.12+, 4 GB GPU memory |
| `whisper` | openai-whisper, torch, numba, tiktoken | the `ffmpeg` command |
| `llm` | llama-cpp-python (huggingface-hub optional) | |
| `vision` | opencv-python, mediapipe, numpy (pyserial optional) | webcam, serial |

`--requirements PATH` checks your own project instead: a folder with `requirements.txt` or
`pyproject.toml`, or the file itself. Environment markers are evaluated for the target
interpreter, so `triton; sys_platform == "linux"` is skipped on Windows. Editable, URL and
path requirements are listed as not checked. A file with pip options that can change where
packages come from (`--index-url`, `--find-links`, `-c`, ...) or with hashes is never installed
package by package: the doctor
points at `pip install -r <file>`, so a private index and hash pins stay in force and a
same-named public package cannot be pulled in instead. The same holds for a `pyproject.toml`
whose `[tool.uv]`, Poetry or PDM tables set a package index (`uv sync`, `poetry install`,
`pdm install`).

torch, torchvision and torchaudio are never installed from plain PyPI, where the Windows
wheel is CPU-only: `--fix` and the window install them first, from the wheel index that
matches the GPU, then the rest of the missing packages. An environment without pip (a venv
made by uv, for one) gets pip first, with the standard library's `ensurepip`.

## Usage

```bash
# health check (default action)
setup-ready                        # detect + report, no changes
setup-ready --probe                # also open the webcam / --port serial device
setup-ready --profile comfyui      # what ComfyUI needs (see the table above)
setup-ready --requirements ./myproj  # check a project's requirements.txt / pyproject.toml
setup-ready --profile yolo --fix   # install what is missing (torch first, GPU build)
setup-ready --json                 # machine-readable report
setup-ready --strict               # non-zero exit on warnings too
setup-ready --only devices workspace

# PyTorch provisioning
setup-ready --install -y           # install the recommended torch wheel
setup-ready --use-ltt              # let light-the-torch pick the wheel
setup-ready --backend cu128        # force a channel
setup-ready --verify               # confirm an install with a real GPU matmul

# desktop window
setup-ready-gui                    # or: setup-ready --gui
```

`python -m setup_ready` works the same as `setup-ready`.

## Standalone binary

The doctor also builds into single-file binaries for Windows, macOS and Linux, so a
machine with no Python installed can be checked and set up. A frozen binary would
otherwise inspect its own bundle, so the checks split: host and device checks run natively
(webcam and serial through bundled opencv and pyserial), and the Python environment checks
run against a detected interpreter or the one given with `--python`.

```bash
pip install -e ".[build,gui]"
python scripts/build_exe.py --all            # dist/setup-ready[.exe], dist/setup-ready-gui[.exe]
./dist/setup-ready --python /path/to/python    # check a specific interpreter
```

On macOS the build also makes `dist/setup-ready.app`. CI (`.github/workflows/ci.yml`) runs
the tests on Windows and Linux for Python 3.10 to 3.13 and opens the real window on all three
OSes. PyInstaller cannot cross-compile, so each OS builds its binaries on its own runner.

## Releasing

1. Set `__version__` in `src/setup_ready/__init__.py` (the package version reads it), move the
   `Unreleased` notes in `CHANGELOG.md` under it, and merge.
2. Push a matching tag: `git tag v0.1.0 && git push origin v0.1.0`.

On the tag, CI runs the tests, builds and smoke-tests the binaries on all three OSes,
publishes the sdist and wheel to PyPI, and creates a GitHub release with the binaries
attached. PyPI publishing uses Trusted Publishing, so no token is stored. Before the first
release, add a pending publisher on pypi.org (project `setup-ready`, repository
`HoijunKim/setup-ready`, workflow `ci.yml`, environment `pypi`).

## Development

```bash
pip install -e ".[dev,gui]"
pytest -q                                   # tests
pytest -q --cov=setup_ready                 # tests + coverage gate (pyproject)
ruff check src tests packaging scripts      # lint
mypy                                        # types (config in pyproject)
python -m setup_ready.gui_web --self-check  # open the window hidden, check the UI loads
```

The window's interface lives in `frontend/` (React and the Astryx design system, built with
Vite); see [frontend/README.md](frontend/README.md). Its build is committed in
`src/setup_ready/web/`, so installing never needs Node, and CI fails when that build is stale.

CI runs the same lint and type gates, and enforces the coverage gate on Windows with
Python 3.12 (coverage differs by platform). The tests point the settings folder at a
temporary directory (`tests/conftest.py`), so they never touch your real settings.

### Layout

| Module | Role |
|---|---|
| `health.py` | The checks, the report model and its JSON form, the `--fix` plan |
| `profiles.py`, `requirements.py` | Project presets; reading a project's own requirements |
| `doctor.py` | CLI entry point, GPU/driver detection, the PyTorch provisioner |
| `envprobe.py`, `envtype.py` | Probe and classify other interpreters and environments |
| `remedies.py` | One-click fixes per failed check (shared by the CLI hints and the window) |
| `packages.py` | pip/conda command builders for the package and environment managers |
| `selftest.py` | Functional self-tests (GPU, accelerator, CPU, camera) |
| `i18n.py` | Every user-facing string, in English and Korean (the web UI reads it too) |
| `core_session.py` | The app's state and actions, independent of any UI: scans, plans, fixes |
| `core_packages.py`, `core_envs.py` | The package manager and the environment manager |
| `core_jobs.py`, `core_settings.py` | Background jobs with streamed output; saved settings |
| `gui_model.py` | Report rows and verdicts, atomic writes, process helpers |
| `gui_web.py` | The desktop window: pywebview, the JS bridge allowlist, dialogs |
| `web/` | The built web UI (from `frontend/`) |

## License

MIT, see [LICENSE](LICENSE). The window uses pywebview (BSD-3-Clause) and, on Linux, PySide6
(LGPLv3); the standalone binaries bundle them, together with opencv-python and pyserial. The
web UI bundles React and Astryx (MIT) and the Pretendard font (SIL OFL 1.1); their notices
ship in `src/setup_ready/web/THIRD_PARTY_LICENSES.txt`.
