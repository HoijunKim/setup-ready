# setup-ready

A flutter-doctor-style health check for Python machine-learning workstations, with a
desktop GUI. It answers whether this machine can record, label and train *right now*,
and it sets up the right PyTorch build for the GPU it finds.

- **Checks**: Python version and per-interpreter wheel availability (for example, MediaPipe
  has no wheel for 3.13), dependencies grouped by feature (including a cross-package numpy
  ABI check and OpenCV GUI-vs-headless detection), the NVIDIA driver and torch build,
  devices (webcam, serial), and the workspace (writable output folder, free disk).
  Every check is pass / warn / fail with an exact fix. The exit code suits CI: 0 means no
  failures, and `--strict` also fails on warnings. A `--fix` whose install fails also exits
  non-zero. The checks only read: the output-folder check probes the nearest existing parent
  instead of creating the folder.
- **PyTorch provisioning**: maps the driver's maximum CUDA version to the highest compatible
  official wheel (cpu, cu118, cu124, cu128, ...), installs it into the target environment
  without admin rights, then verifies it with a real GPU matmul. The official wheels
  bundle the CUDA runtime and cuDNN, so only an NVIDIA driver is needed.
- **Desktop GUI** (PySide6): colour-coded panels, use-case profiles, per-check fixes,
  a package manager and an environment manager. English and Korean. Each scan runs in a
  fresh child process, so a package the GUI just installed or removed is never reported
  from a stale import.

It never installs or replaces GPU drivers by itself. A system CUDA toolkit and admin
elevation (UAC on Windows, sudo on Linux) are reachable only through explicit opt-in flags
(`--system-cuda`, `--elevate`).

## Install

```bash
pip install -e ".[gui]"          # CLI + desktop GUI
pip install -e .                 # CLI only (stdlib, no dependencies)
```

## Usage

```bash
# health check (default action)
setup-ready                        # detect + report, no changes
setup-ready --probe                # also open the webcam / --port serial device
setup-ready --fix                  # pip-install missing feature dependencies (opt-in)
setup-ready --json                 # machine-readable report
setup-ready --strict               # non-zero exit on warnings too
setup-ready --only devices workspace

# PyTorch provisioning
setup-ready --install -y           # install the recommended torch wheel
setup-ready --use-ltt              # let light-the-torch pick the wheel
setup-ready --backend cu128        # force a channel
setup-ready --verify               # confirm an install with a real GPU matmul

# desktop GUI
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

CI (`.github/workflows/ci.yml`) runs the tests on Windows and Linux for Python 3.10 to 3.13,
and builds, smoke-tests and uploads binaries for each OS on a `v*` tag. PyInstaller cannot
cross-compile, so each OS builds on its own runner.

## Development

```bash
pip install -e ".[dev,gui]"
QT_QPA_PLATFORM=offscreen pytest -q                     # tests
QT_QPA_PLATFORM=offscreen pytest -q --cov=setup_ready   # tests + coverage gate (pyproject)
ruff check src tests packaging scripts                  # lint
mypy                                                    # types (config in pyproject)
```

CI runs the same lint and type gates, and enforces the coverage gate on Windows with
Python 3.12 (coverage differs by platform). The test suite redirects Qt settings to a
temporary folder (`tests/conftest.py`), so tests never touch the real settings store.

### Layout

| Module | Role |
|---|---|
| `health.py` | The checks, the report model and its JSON form, the `--fix` plan |
| `doctor.py` | CLI entry point, GPU/driver detection, the PyTorch provisioner |
| `envprobe.py`, `envtype.py` | Probe and classify other interpreters and environments |
| `remedies.py` | One-click fixes per failed check (shared by the CLI hints and the GUI) |
| `packages.py` | pip/conda command builders for the package and environment managers |
| `selftest.py`, `profiles.py` | Functional self-tests and use-case profiles |
| `project.py` | Every name specific to the target pipeline (see Status) |
| `i18n.py`, `theme.py`, `icons.py` | Strings (en/ko), colours, SVG icons |
| `doctor_gui.py` | The main window and `main()` |
| `gui_model.py` | Qt-free view-model helpers |
| `gui_workers.py` | Background threads (scan, subprocess streaming, fetch, delete) |
| `gui_widgets.py` | Shared widgets and the worker-dialog plumbing |
| `gui_packages.py`, `gui_envs.py` | The package-manager and environment-manager dialogs |

## Status

Private, pre-release. setup-ready was extracted from the kinelabel research repository
(commit recorded in `.extracted_from`). Its program identity is renamed, but the checks
still target the kinelabel pipeline. The pipeline's names (the pip distribution behind the
extras hints, the `kinelabel-label` / `.venv-label` autolabel environments, the
`configs/default.yaml` and `outputs/` workspace layout, the model cache folder) live in
`project.py`. What remains pipeline-specific outside it:

- The feature/dependency table (`health.FEATURES`).
- The NinaPro dataset check under `data/` (`health.check_real_dataset`, `i18n` keys
  `detail.dataset_*`).
- The serial device check's default of an 8-channel EMG sensor (`health.check_serial`,
  `i18n` key `detail.serial_candidates`).

## License

Not licensed yet. A license will be chosen before the repository is made public.
