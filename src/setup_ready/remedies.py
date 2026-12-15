"""Map a health ``Check`` to concrete, runnable remediation actions.

Pure and display-free: the GUI turns each :class:`Remedy` into a button and runs it (subprocess
kinds off the UI thread, instant kinds inline). Kept honest - only actions that actually help the
reported problem are offered (e.g. no "install driver" for a machine with no NVIDIA GPU, no
"reinstall torch" when the engine says a reinstall will not fix a driver/runtime mismatch).

Checks are matched on their stable i18n handles (``detail_key`` / ``hint_key``), never on the
English ``detail`` text, so rewording a message cannot silently remove its fix button.
"""
from __future__ import annotations

import platform
import sys
from dataclasses import dataclass, field

from . import health, profiles
from .envtype import EnvInfo, detect_environment
from .health import Status

# Remedy kinds.
PIP = "PIP"                 # install concrete pip dists into the target interpreter
TORCH = "TORCH"            # run the doctor's GPU-aware torch provisioner
PYTHON = "PYTHON"          # install a specific CPython via the OS package manager
PYTHON_PICK = "PYTHON_PICK"  # GUI-driven: pick a version, then install it (no fixed argv)
OPEN_URL = "OPEN_URL"      # open a documentation/download page
OPEN_SETTINGS = "OPEN_SETTINGS"  # open an OS settings page (e.g. camera privacy)
COPY = "COPY"              # copy a shell command to the clipboard (manual step)

SUBPROCESS_KINDS = frozenset({PIP, TORCH, PYTHON})
INSTANT_KINDS = frozenset({OPEN_URL, OPEN_SETTINGS, COPY})

PYTHON_VERSIONS = ("3.14", "3.13", "3.12", "3.11", "3.10")   # user-choosable base-Python install versions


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
        return (PYTHON, ["winget", "install", "-e", "--id", f"Python.Python.{ver}",
                            "--accept-source-agreements", "--accept-package-agreements"], None)
    if system == "Darwin":
        return (PYTHON, ["brew", "install", f"python@{ver}"], None)
    return (COPY, None, f"sudo apt-get install -y python{ver} python{ver}-venv")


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
    fmt: dict = field(default_factory=dict)


@dataclass(frozen=True)
class _Context:
    """Everything a remedy rule needs besides the check itself."""
    report: health.HealthReport
    system: str
    py: str | None            # the interpreter to install INTO (None: frozen app, no target)
    env: EnvInfo


def _is_torch(spec: str) -> bool:
    return health.spec_name(spec) in profiles.TORCH_FAMILY


def _torch_gap(report) -> bool:
    """True when a WARN/FAIL row still wants a torch-family package installed."""
    return any(_is_torch(d) for d in health.missing_fix_dists(report))


def _torch_remedy(py, specs) -> Remedy:
    """Install torch-family packages INTO the target. The runner appends the GPU-appropriate
    --index-url from the provisioner's detect(), which runs where setup-ready IS. Never
    `-m setup_ready.doctor` in the target: an arbitrary picked env generally lacks setup-ready."""
    return Remedy("torch", TORCH, "remedy.install_torch",
                  argv=[py, "-m", "pip", "install", "--upgrade", *specs])


def _pip_dep_remedies(check, ctx: _Context) -> list[Remedy]:
    """Missing/outdated dependency (or a device library such as opencv / pyserial) -> install it
    into the target. torch-family packages go to the GPU-aware torch remedy (a plain PyPI wheel
    can be CPU-only). A preset's overview row (INFO) offers one install for all its missing
    packages; a per-package row offers that package."""
    if not (check.category in ("dependencies", "devices") and check.fix_dists and ctx.py is not None
            and (check.status in (Status.WARN, Status.FAIL) or check.name.startswith("profile:"))):
        return []
    torch = [d for d in check.fix_dists if _is_torch(d)]
    rest = [d for d in check.fix_dists if d not in torch]
    out = [_torch_remedy(ctx.py, torch)] if torch else []
    # pip resolving a package that needs torch would pull the CPU-only PyPI wheel first
    note = ("remedy.note_torch_first" if torch or _torch_gap(ctx.report)
            else "remedy.note_shared_env" if ctx.env.is_shared else None)
    if check.name.startswith("profile:") and len(rest) > 1:
        out.append(Remedy(f"pip:{check.name}", PIP, "remedy.install_missing",
                          fmt={"n": len(rest)}, note_key=note,
                          argv=[ctx.py, "-m", "pip", "install", "--upgrade", *rest]))
    else:
        out += [Remedy(f"pip:{check.name}:{d}", PIP, "remedy.install_dist",
                       fmt={"dist": health.spec_name(d)}, note_key=note,
                       argv=[ctx.py, "-m", "pip", "install", "--upgrade", d]) for d in rest]
    return out


def _torch_remedies(check, ctx: _Context) -> list[Remedy]:
    """A torch build problem a reinstall fixes -> reinstall torch with the GPU-matched wheel."""
    if not (check.name == "torch_build" and check.status is Status.WARN and ctx.py is not None
            and check.hint_key in _TORCH_REINSTALL_HINTS):
        return []
    return [_torch_remedy(ctx.py, ["torch"])]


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


def _ensurepip(py: str) -> Remedy:
    return Remedy("ensurepip", PIP, "remedy.ensurepip", argv=[py, "-m", "ensurepip", "--upgrade"])


def _pip_missing_remedies(check, ctx: _Context) -> list[Remedy]:
    """No pip in the target -> install it with the stdlib ensurepip."""
    if not (check.name == "pip" and check.status is Status.WARN and ctx.py is not None):
        return []
    return [_ensurepip(ctx.py)]


def with_pip(queue: list[Remedy], report) -> list[Remedy]:
    """``queue`` with ensurepip first when the report found no pip in the target and a step runs
    ``python -m pip`` (it would fail with "No module named pip")."""
    if not any(c.name == "pip" and c.status is Status.WARN for c in report.checks):
        return queue
    pip_argv = next((r.argv for r in queue if r.argv and r.argv[1:3] == ["-m", "pip"]), None)
    if pip_argv is None or any(r.id == "ensurepip" for r in queue):
        return queue
    return [_ensurepip(str(pip_argv[0])), *queue]


_RULES = (_pip_missing_remedies, _pip_dep_remedies, _torch_remedies, _onnxruntime_remedies,
          _camera_privacy_remedies, _python_pick_remedies)


def _install_target(python_exe: str | None) -> str | None:
    """The interpreter to pip-install into; None for the frozen app (not a Python)."""
    py = python_exe or sys.executable
    if getattr(sys, "frozen", False) and py == sys.executable:
        return None
    return py


def remedies_for(check, report, system=None, python_exe=None, env=None) -> list[Remedy]:
    """Return the remediation actions for a single check (may be empty). ``env`` is the active
    Python environment (from :func:`envtype.detect_environment`); installs into a shared
    environment carry a note."""
    ctx = _Context(
        report=report,
        system=system or platform.system(),
        py=_install_target(python_exe),
        env=env or detect_environment())
    return [rem for rule in _RULES for rem in rule(check, ctx)]


def fix_all_safe(report, python_exe=None) -> list[Remedy]:
    """Every missing dependency of the report's WARN/FAIL rows, as at most two remedies run in
    order: the torch-family install first (GPU-matched wheel; packages that depend on torch would
    otherwise pull the CPU-only PyPI build), then one pip install for the rest."""
    py = _install_target(python_exe)
    if py is None:
        return []                                  # frozen app is not a pip target; pick an env first
    rest, torch = health.pip_fix_plan(report)
    out = [_torch_remedy(py, torch)] if torch else []
    if rest:
        out.append(Remedy("fixall", PIP, "remedy.fixall",
                          argv=[py, "-m", "pip", "install", "--upgrade", *rest]))
    return with_pip(out, report)
