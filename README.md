# setup-ready

A flutter-doctor-style health check for Python machine-learning workstations, with a
desktop GUI. It answers whether this machine can record, label and train *right now*,
and it sets up the right PyTorch build for the GPU it finds.

- **Checks**: Python version and per-interpreter wheel availability (for example, MediaPipe
  has no wheel for 3.13), dependencies grouped by feature (including a cross-package numpy
  ABI check and OpenCV GUI-vs-headless detection), the NVIDIA driver and torch build,
  devices (webcam, serial), and the workspace (writable output folder, free disk).
  Every check is pass / warn / fail with an exact fix. The exit code suits CI: 0 means no
  failures, and `--strict` also fails on warnings.
- **PyTorch provisioning**: maps the driver's maximum CUDA version to the highest compatible
  official wheel (cpu, cu118, cu124, cu128, ...), installs it into the target environment
  without admin rights, then verifies it with a real GPU matmul. The official wheels
  bundle the CUDA runtime and cuDNN, so only an NVIDIA driver is needed.
- **Desktop GUI** (PySide6): colour-coded panels, use-case profiles, per-check fixes,
  a package manager and an environment manager. English and Korean.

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
QT_QPA_PLATFORM=offscreen pytest -q
```

The test suite redirects Qt settings to a temporary folder (`tests/conftest.py`), so tests
never touch the real settings store.

## Status

Private, pre-release. setup-ready was extracted from the kinelabel research repository
(commit recorded in `.extracted_from`). Its program identity is renamed, but some checks
still target the kinelabel pipeline. These are the decoupling work before a public release:

- Feature groups and fix hints name kinelabel extras (`pip install 'kinelabel[acq]'`,
  `health.FEATURES`, `health.check_dependencies`).
- The auto-labelling environment check and its fix assume a conda env named
  `kinelabel-label` (`health.check_autolabel_env`, `remedies.LABEL_CONDA_ENV`, `i18n`
  key `remedy.note_conda_env`).
- Workspace checks look for kinelabel's layout: `configs/default.yaml`, `outputs/`, and
  NinaPro data under `data/` (`health.check_config_file`, `check_real_dataset`).
- The serial device check defaults to an 8-channel EMG sensor (`health.check_serial`,
  `i18n` key `detail.serial_candidates`).
- The MediaPipe self-test caches its model in `~/.cache/kinelabel` (`selftest.py`).
- The minimum Python hint reads "kinelabel needs Python >= ..." (`health.py`, `i18n.py`).

## License

Not licensed yet. A license will be chosen before the repository is made public.
