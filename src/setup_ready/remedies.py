"""Map a health ``Check`` to concrete, runnable remediation actions.

Pure and display-free: the GUI turns each :class:`Remedy` into a button and runs it (subprocess
kinds off the UI thread, instant kinds inline). Kept honest - only actions that actually help the
reported problem are offered (e.g. no "install driver" for a machine with no NVIDIA GPU, no
"reinstall torch" when the engine says a reinstall will not fix a driver/runtime mismatch).

Checks are matched on their stable i18n handles (``detail_key`` / ``hint_key``), never on the
English ``detail`` text, so rewording a message cannot silently remove its fix button.
"""
from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass, field

from . import health, packages, project
from .envtype import EnvInfo, detect_environment, find_conda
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

# The autolabel stack a fresh 3.12 env should carry (acquire + mediapipe autolabel).
LABEL_STACK = ("mediapipe", "opencv-python", "numpy")
LABEL_VENV_DIR = project.AUTOLABEL_VENV_DIR
LABEL_CONDA_ENV = project.AUTOLABEL_CONDA_ENV
LABEL_PYTHON = "3.12"

_UNSET = object()   # distinguishes "auto-detect conda" from an explicit "no conda" (None)

# torch_build hints where a reinstall via the provisioner genuinely fixes the problem. The
# driver/runtime-mismatch WARNs (whose hint says a reinstall will not help) are deliberately
# excluded so the button never promises a fix it cannot deliver.
_TORCH_REINSTALL_HINTS = frozenset({
    "hint.torch_install_reco",      # torch not installed
    "hint.torch_reinstall",         # installed but fails to import
    "hint.torch_reinstall_cuda",    # CPU-only build while an NVIDIA GPU is present
})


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


def label_venv_dir() -> str:
    """Absolute folder of the autolabel venv: ``.venv-label`` in the current working directory
    (one of the places :func:`health.check_autolabel_env` looks)."""
    return os.path.abspath(LABEL_VENV_DIR)


def venv_label_steps(py312: list[str], venv_dir: str | None = None) -> list[list[str]]:
    """The exact commands the VENV_LABEL remedy runs: create the venv with the 3.12 interpreter
    (an argv PREFIX such as ``['py', '-3.12']``), then pip-install the stack with the venv's own
    interpreter. The confirm dialog renders these same lists, so what it shows is what runs."""
    venv_dir = venv_dir or label_venv_dir()
    vpy = os.path.join(venv_dir, "Scripts" if os.name == "nt" else "bin",
                       "python.exe" if os.name == "nt" else "python")
    return [[*py312, "-m", "venv", venv_dir],
            [vpy, "-m", "pip", "install", "--upgrade", *LABEL_STACK]]


def conda_label_steps(conda: str, env_name: str = LABEL_CONDA_ENV) -> list[list[str]]:
    """The exact commands the CONDA_ENV remedy runs. ``pip`` is listed explicitly because on
    conda-forge/Miniforge the python package has no pip dependency. conda/mamba ``run`` captures
    output unless given --no-capture-output; micromamba streams natively and REJECTS that flag."""
    run = [conda, "run"]
    if not packages.is_micromamba(conda):
        run.append("--no-capture-output")
    return [[conda, "create", "-y", "-n", env_name, f"python={LABEL_PYTHON}", "pip"],
            [*run, "-n", env_name, "python", "-m", "pip", "install", "--upgrade", *LABEL_STACK]]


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


@dataclass(frozen=True)
class _Context:
    """Everything a remedy rule needs besides the check itself."""
    report: health.HealthReport
    system: str
    py: str | None            # the interpreter to install INTO (None: frozen app, no target)
    pyver: tuple
    env: EnvInfo
    conda_exe: str | None


def _python312_remedy(system: str) -> Remedy:
    """CPython 3.12 for the autolabel stack (mediapipe has no wheel above 3.12, so this one is
    version-locked - not user-choosable). apt (sudo/interactive) is a copyable command."""
    kind, argv, copy = python_install_command(system, 12)
    if kind == COPY:
        return Remedy("py312", COPY, "remedy.install_python312", danger=True,
                      note_key="remedy.note_manual", copy_text=copy)
    return Remedy("py312", kind, "remedy.install_python312", danger=True, argv=argv)


def _pip_dep_remedies(check, ctx: _Context) -> list[Remedy]:
    """Missing pip dependency with an available wheel -> install it into the target. torch is
    excluded (its wheel is GPU-dependent; the torch rule below offers it)."""
    if not (check.category == "dependencies" and check.fix_dists
            and check.status in (Status.WARN, Status.FAIL) and ctx.py is not None):
        return []
    installable, _, _ = health.pip_fix_plan(ctx.report)
    shared_note = "remedy.note_shared_env" if ctx.env.is_shared else None
    return [Remedy(f"pip:{check.name}:{dist}", PIP, "remedy.install_dist",
                   fmt={"dist": dist}, note_key=shared_note,
                   argv=[ctx.py, "-m", "pip", "install", "--upgrade", dist])
            for dist in check.fix_dists if dist in installable]


def _label_env_remedies(check, ctx: _Context) -> list[Remedy]:
    """mediapipe has no wheel for this interpreter -> stand up a 3.12 environment. Prefer a conda
    env whenever conda is available (even from a plain venv on a machine with Anaconda installed
    but not on PATH); only fall back to a system Python 3.12 + venv when there is no conda at all.
    Once a dedicated autolabel env is ready, offer nothing - the job is done."""
    if not (check.name == "wheels:mediapipe" and check.status is Status.WARN
            and not autolabel_env_ready(ctx.report)):
        return []
    if ctx.env.is_conda() or ctx.conda_exe:
        return [Remedy("conda:label", CONDA_ENV, "remedy.create_conda_label", danger=True,
                       note_key="remedy.note_conda_env", conda_exe=ctx.conda_exe,
                       fmt={"env": LABEL_CONDA_ENV})]
    return [_python312_remedy(ctx.system),
            Remedy("venv:label", VENV_LABEL, "remedy.create_venv_label", danger=True,
                   note_key="remedy.no_py312")]


def _torch_remedies(check, ctx: _Context) -> list[Remedy]:
    """A torch build problem a reinstall fixes -> pip-install torch straight INTO the target (the
    runner appends the GPU-appropriate --index-url from the provisioner's detect(), which runs where
    setup-ready IS). Never `-m setup_ready.doctor` in the target: an arbitrary picked env generally
    does not have setup-ready. Suppressed above the torch wheel ceiling, where no wheel resolves."""
    ceiling = health.WHEEL_PY_CEILING.get("torch")
    if not (check.name == "torch_build" and check.status is Status.WARN and ctx.py is not None
            and check.hint_key in _TORCH_REINSTALL_HINTS
            and not (ceiling and ctx.pyver > ceiling)):
        return []
    return [Remedy("torch", TORCH, "remedy.install_torch",
                   argv=[ctx.py, "-m", "pip", "install", "--upgrade", "torch"])]


def _onnxruntime_remedies(check, ctx: _Context) -> list[Remedy]:
    """onnxruntime absent -> install the OS-appropriate build so GPU/NPU accelerators can be
    detected and tested. DirectML is the universal Windows runtime (any DX12 GPU/NPU)."""
    if not (check.name == "accelerators" and check.detail_key == "detail.accel_missing"
            and ctx.py is not None):
        return []
    dist = "onnxruntime-directml" if ctx.system == "Windows" else "onnxruntime"
    return [Remedy("pip:onnxruntime", PIP, "remedy.install_onnxruntime",
                   argv=[ctx.py, "-m", "pip", "install", "--upgrade", dist])]


def _camera_privacy_remedies(check, ctx: _Context) -> list[Remedy]:
    """Windows desktop-app camera consent is off -> open the exact settings page."""
    if not (check.name == "camera_privacy" and check.status is Status.WARN
            and ctx.system == "Windows"):
        return []
    return [Remedy("camset", OPEN_SETTINGS, "remedy.open_camera_settings",
                   settings_uri="ms-settings:privacy-webcam")]


def _python_pick_remedies(check, ctx: _Context) -> list[Remedy]:
    """No Python on the machine (a frozen binary with nothing to delegate to) -> offer to install
    one, letting the user pick the version (the GUI resolves it to a winget/brew/apt command)."""
    if not (check.name == "target_python" and check.detail_key == "detail.no_python_found"):
        return []
    return [Remedy("py-pick", PYTHON_PICK, "remedy.install_python", danger=True)]


_RULES = (_pip_dep_remedies, _label_env_remedies, _torch_remedies, _onnxruntime_remedies,
          _camera_privacy_remedies, _python_pick_remedies)


def _install_target(python_exe: str | None) -> str | None:
    """The interpreter to pip-install into; None for the frozen app (not a Python)."""
    py = python_exe or sys.executable
    if getattr(sys, "frozen", False) and py == sys.executable:
        return None
    return py


def remedies_for(check, report, system=None, python_exe=None, py_version=None,
                 env=None, conda_exe=_UNSET) -> list[Remedy]:
    """Return the remediation actions for a single check (may be empty). ``env`` is the active
    Python environment (from :func:`envtype.detect_environment`); it steers the 3.12 setup
    toward a conda env vs a plain venv and flags installs into a shared environment.
    ``conda_exe`` is a resolved conda path (from :func:`envtype.find_conda`); pass it explicitly
    (the GUI computes it once) to avoid re-scanning the filesystem per check."""
    ctx = _Context(
        report=report,
        system=system or platform.system(),
        py=_install_target(python_exe),
        pyver=tuple(py_version or sys.version_info[:2]),
        env=env or detect_environment(),
        conda_exe=find_conda() if conda_exe is _UNSET else conda_exe)
    return [rem for rule in _RULES for rem in rule(check, ctx)]


def autolabel_env_ready(report) -> bool:
    """True if the report already shows a ready dedicated autolabel env (so the create-env
    remedy should not be offered again)."""
    return any(c.name == "autolabel_env" and c.status is Status.OK for c in report.checks)


def fix_all_safe(report, python_exe=None, features=None) -> list[Remedy]:
    """A single PIP remedy installing every missing, wheel-available dep (torch excluded - torch is
    offered explicitly per-check because the build choice is GPU-dependent). ``features`` scopes it
    to one use-case profile: only deps whose check belongs to those features are installed (None =
    every feature), so 'Make ready' in the AI profile does not pull the labeling stack."""
    py = _install_target(python_exe)
    if py is None:
        return []                                  # frozen app is not a pip target; pick an env first
    dists, _, _ = health.pip_fix_plan(report)
    if features is not None:
        wanted = {d for c in report.checks for d in c.fix_dists if c.feature in features}
        dists = [d for d in dists if d in wanted]
    if not dists:
        return []
    return [Remedy("fixall", PIP, "remedy.fixall",
                   argv=[py, "-m", "pip", "install", "--upgrade", *dists])]
