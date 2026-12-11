"""Map a health ``Check`` to concrete, runnable remediation actions.

Pure and display-free: the GUI turns each :class:`Remedy` into a button and runs it (subprocess
kinds off the UI thread, instant kinds inline). Kept honest - only actions that actually help the
reported problem are offered (e.g. no "install driver" for a machine with no NVIDIA GPU, no
"reinstall torch" when the engine says a reinstall will not fix a driver/runtime mismatch).
"""
from __future__ import annotations

import platform
import sys
from dataclasses import dataclass, field

from . import health
from .envtype import detect_environment, find_conda
from .health import Status

# Remedy kinds.
PIP = "PIP"                 # install concrete pip dists into the target interpreter
TORCH = "TORCH"            # run the doctor's GPU-aware torch provisioner
PYTHON312 = "PYTHON312"    # install a specific CPython (3.12 for autolabel) via the OS pkg manager
PYTHON_PICK = "PYTHON_PICK"  # GUI-driven: pick a version, then install it (no fixed argv)
VENV_LABEL = "VENV_LABEL"  # find a 3.12 interpreter -> venv -> install the autolabel stack
CONDA_ENV = "CONDA_ENV"    # conda create -n <env> python=3.12 -> pip install the autolabel stack
OPEN_URL = "OPEN_URL"      # open a documentation/download page
OPEN_SETTINGS = "OPEN_SETTINGS"  # open an OS settings page (e.g. camera privacy)
COPY = "COPY"              # copy a shell command to the clipboard (manual step)

SUBPROCESS_KINDS = frozenset({PIP, TORCH, PYTHON312, VENV_LABEL, CONDA_ENV})
INSTANT_KINDS = frozenset({OPEN_URL, OPEN_SETTINGS, COPY})

PYTHON_VERSIONS = ("3.13", "3.12", "3.11", "3.10")   # user-choosable base-Python install versions


def python_install_command(system: str, minor: int):
    """(kind, argv, copy_text) to install CPython 3.<minor> via the OS package manager. winget on
    Windows and brew on macOS spawn directly; the Linux apt path needs sudo/interaction, so it is a
    copy-command (returned as copy_text with kind COPY) rather than a spawned process."""
    ver = f"3.{minor}"
    if system == "Windows":
        return (PYTHON312, ["winget", "install", "-e", "--id", f"Python.Python.{ver}",
                            "--accept-source-agreements", "--accept-package-agreements"], None)
    if system == "Darwin":
        return (PYTHON312, ["brew", "install", f"python@{ver}"], None)
    return (COPY, None, f"sudo apt-get install -y python{ver} python{ver}-venv")

# The autolabel stack a fresh 3.12 env should carry (acquire + mediapipe autolabel).
LABEL_STACK = ("mediapipe", "opencv-python", "numpy")
LABEL_VENV_DIR = ".venv-label"
LABEL_CONDA_ENV = "kinelabel-label"

_UNSET = object()   # distinguishes "auto-detect conda" from an explicit "no conda" (None)

# torch_build WARN details where a reinstall via the provisioner genuinely fixes the problem.
# The driver/runtime-mismatch WARNs (where the engine itself says a reinstall will not help) are
# deliberately excluded so the button never promises a fix it cannot deliver.
_TORCH_REINSTALL_HELPS = (
    "torch not installed",
    "fails to import",
    "CPU-only build but an NVIDIA GPU is present",
)


@dataclass
class Remedy:
    """One actionable fix for a check. ``label_key``/``note_key`` are i18n keys."""
    id: str
    kind: str
    label_key: str
    argv: list | None = None
    url: str | None = None
    settings_uri: str | None = None
    copy_text: str | None = None
    needs_admin: bool = False
    danger: bool = False
    note_key: str | None = None
    conda_exe: str | None = None      # resolved conda/mamba path for a CONDA_ENV remedy
    fmt: dict = field(default_factory=dict)


def _python312_remedy(system: str) -> Remedy:
    """CPython 3.12 for the autolabel stack (mediapipe has no wheel above 3.12, so this one is
    version-locked - not user-choosable). apt (sudo/interactive) is a copyable command."""
    kind, argv, copy = python_install_command(system, 12)
    if kind == COPY:
        return Remedy("py312", COPY, "remedy.install_python312", danger=True,
                      note_key="remedy.note_manual", copy_text=copy)
    return Remedy("py312", kind, "remedy.install_python312", danger=True, argv=argv)


def remedies_for(check, report, system=None, python_exe=None, py_version=None,
                 env=None, conda_exe=_UNSET) -> list[Remedy]:
    """Return the remediation actions for a single check (may be empty). ``env`` is the active
    Python environment (from :func:`envtype.detect_environment`); it steers the 3.12 setup
    toward a conda env vs a plain venv and flags installs into a shared environment.
    ``conda_exe`` is a resolved conda path (from :func:`envtype.find_conda`); pass it explicitly
    (the GUI computes it once) to avoid re-scanning the filesystem per check."""
    system = system or platform.system()
    py = python_exe or sys.executable
    if getattr(sys, "frozen", False) and py == sys.executable:
        py = None                                  # the frozen app binary is not a Python target
    pyver = py_version or tuple(sys.version_info[:2])
    env = env or detect_environment()
    if conda_exe is _UNSET:                        # explicit None means "no conda available"
        conda_exe = find_conda()
    name = check.name
    st = check.status
    out: list[Remedy] = []

    # Missing pip dependency with an available wheel -> install it. Requires a real interpreter to
    # install INTO (py is None only in a frozen binary with no target picked - can't pip there).
    if (check.category == "dependencies" and check.fix_dists
            and st in (Status.WARN, Status.FAIL) and py is not None):
        installable, _ = health.missing_fix_dists(report)
        shared_note = "remedy.note_shared_env" if env.is_shared else None
        for dist in check.fix_dists:
            if dist == "torch" or dist not in installable:
                continue
            out.append(Remedy(f"pip:{name}:{dist}", PIP, "remedy.install_dist",
                              fmt={"dist": dist}, note_key=shared_note,
                              argv=[py, "-m", "pip", "install", "--upgrade", dist]))

    # mediapipe has no wheel for this interpreter -> stand up a 3.12 environment. Prefer a conda
    # env whenever conda is available (even from a plain venv on a machine with Anaconda
    # installed but not on PATH - offering a winget Python 3.12 there is silly); only fall back
    # to a system Python 3.12 + venv when there is no conda at all. If a dedicated autolabel env
    # is already ready (the create remedy succeeded), offer nothing - the job is done.
    if name == "wheels:mediapipe" and st is Status.WARN and not _autolabel_env_ready(report):
        if env.is_conda() or conda_exe:
            out.append(Remedy("conda:label", CONDA_ENV, "remedy.create_conda_label",
                              danger=True, note_key="remedy.note_conda_env", conda_exe=conda_exe))
        else:
            out.append(_python312_remedy(system))
            out.append(Remedy("venv:label", VENV_LABEL, "remedy.create_venv_label", danger=True,
                              note_key="remedy.no_py312"))

    # torch build problem the provisioner can fix -> run it (GPU-aware, non-interactive).
    # Suppressed above the torch wheel ceiling (e.g. Python 3.14+), where no wheel resolves and
    # the install would only fail - mirroring how the mediapipe path is ceiling-gated.
    torch_ceiling = health.WHEEL_PY_CEILING.get("torch")
    if (name == "torch_build" and st is Status.WARN and py is not None
            and any(frag in check.detail for frag in _TORCH_REINSTALL_HELPS)
            and not (torch_ceiling and pyver > torch_ceiling)):
        # Install torch straight INTO the target interpreter with pip; the runner appends the
        # GPU-appropriate --index-url (from the provisioner's detect(), which runs where setup-ready
        # IS - the app/dev env). Do NOT run `-m setup_ready.doctor` in the target: the target env
        # (an arbitrary picked conda env) generally does not have setup-ready installed.
        out.append(Remedy("torch", TORCH, "remedy.install_torch",
                          argv=[py, "-m", "pip", "install", "--upgrade", "torch"]))

    # onnxruntime absent -> install the OS-appropriate build so GPU/NPU accelerators can be
    # detected and tested. DirectML is the universal Windows runtime (any DX12 GPU/NPU).
    if name == "accelerators" and st is Status.INFO and "not installed" in check.detail and py is not None:
        dist = "onnxruntime-directml" if system == "Windows" else "onnxruntime"
        out.append(Remedy("pip:onnxruntime", PIP, "remedy.install_onnxruntime",
                          argv=[py, "-m", "pip", "install", "--upgrade", dist]))

    # Windows desktop-app camera consent is off -> open the exact settings page.
    if name == "camera_privacy" and st is Status.WARN and system == "Windows":
        out.append(Remedy("camset", OPEN_SETTINGS, "remedy.open_camera_settings",
                          settings_uri="ms-settings:privacy-webcam"))

    # No Python on the machine (a frozen binary with nothing to delegate to) -> offer to install
    # one, letting the user pick the version (the GUI resolves it to a winget/brew/apt command).
    if name == "target_python" and st is Status.WARN and "no Python" in check.detail:
        out.append(Remedy("py-pick", PYTHON_PICK, "remedy.install_python", danger=True))

    return out


def _autolabel_env_ready(report) -> bool:
    """True if the report already shows a ready dedicated autolabel env (so the create-env
    remedy should not be offered again)."""
    return any(c.name == "autolabel_env" and c.status is Status.OK for c in report.checks)


def fix_all_safe(report, python_exe=None, features=None) -> list[Remedy]:
    """A single PIP remedy installing every missing, wheel-available dep (torch excluded - torch is
    offered explicitly per-check because the build choice is GPU-dependent). ``features`` scopes it
    to one use-case profile: only deps whose check belongs to those features are installed (None =
    every feature), so 'Make ready' in the AI profile does not pull the labeling stack."""
    py = python_exe or sys.executable
    if getattr(sys, "frozen", False) and py == sys.executable:
        return []                                  # frozen app is not a pip target; pick an env first
    installable, _ = health.missing_fix_dists(report)
    dists = [d for d in installable if d != "torch"]
    if features is not None:
        wanted = {d for c in report.checks for d in c.fix_dists if c.feature in features}
        dists = [d for d in dists if d in wanted]
    if not dists:
        return []
    return [Remedy("fixall", PIP, "remedy.fixall",
                   argv=[py, "-m", "pip", "install", "--upgrade", *dists])]
