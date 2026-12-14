"""Full-system health check for kinelabel (the ``doctor``'s default action).

Answers one question: *can this machine record a session, auto-label it, and train a
model right now - and if not, what is wrong and how do I fix it?*

The torch/CUDA provisioning lives in :mod:`setup_ready.doctor`; this module owns every
other check and the report model. It is intentionally near-stdlib (only the checked
libraries are imported, lazily and guarded) so the doctor runs in a bare environment
*before* the pipeline's dependencies are installed.

Design notes (from an adversarial review that ran on the real dev box):

  * ``sys.stdout`` is a legacy codepage (cp949) when redirected/piped, so a non-ASCII
    glyph - or a non-ASCII path/GPU name - crashes the report with UnicodeEncodeError.
    :func:`ensure_utf8_stdout` reconfigures the streams and the renderer stays ASCII.
  * A dependency that imports in isolation can still be broken: numpy 2.x beside a
    torch/mediapipe built for numpy<2 imports fine alone then hard-crashes together
    (:func:`check_numpy_abi`), and ``opencv-python-headless`` imports but has no
    ``imshow`` (:func:`check_opencv_gui`).
  * ``mediapipe`` publishes no wheel for every interpreter (none for 3.13 as of writing),
    so a stage can be *unreachable now* rather than one ``pip install`` away
    (:func:`check_interpreter_wheels`); the fix hint must say so.

Every check is a small function that takes an injected probe, so the whole catalog is
unit-testable with no hardware, no real installs and no network.
"""
from __future__ import annotations

import enum
import importlib
import importlib.metadata as ilmd
import importlib.util
import os
import platform
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from . import project, winproc

# --------------------------------------------------------------------------- #
# Result model.                                                               #
# --------------------------------------------------------------------------- #

class Status(enum.Enum):
    OK = "ok"
    INFO = "info"
    WARN = "warn"
    FAIL = "fail"


_SEVERITY = {Status.OK: 0, Status.INFO: 1, Status.WARN: 2, Status.FAIL: 3}
_TAG = {Status.OK: "PASS", Status.INFO: "INFO", Status.WARN: "WARN", Status.FAIL: "FAIL"}


@dataclass
class Check:
    """One diagnostic result. ``feature``/``extra`` drive the rollup and ``--fix``.

    ``detail`` is the English source string (the CLI renders it verbatim; JSON keeps it as the
    stable API surface). ``detail_key``/``detail_args`` are an OPTIONAL parallel i18n handle: when
    set, a localized surface (the GUI) renders ``i18n.tr(detail_key, lang, **detail_args)`` so a
    Korean user reads translated status text; when unset it falls back to ``detail``. Adding them is
    purely additive - ``detail`` stays authoritative, so the CLI and every detail-substring test are
    unaffected."""
    name: str
    category: str
    status: Status
    detail: str = ""
    hint: str | None = None
    feature: str | None = None          # which pipeline stage this dep belongs to
    extra: str | None = None            # pyproject extra that would install it
    fix_dists: tuple[str, ...] = ()     # concrete distributions --fix would install
    detail_key: str | None = None       # i18n key for `detail` (localized surfaces translate it)
    detail_args: dict = field(default_factory=dict)   # format args for detail_key
    hint_key: str | None = None         # i18n key for `hint` (same additive contract as detail_key)
    hint_args: dict = field(default_factory=dict)     # format args for hint_key


@dataclass
class HealthReport:
    checks: list[Check] = field(default_factory=list)

    def add(self, check: Check) -> Check:
        self.checks.append(check)
        return check

    def extend(self, checks) -> None:
        self.checks.extend(checks)

    def counts(self) -> dict[Status, int]:
        out = dict.fromkeys(Status, 0)
        for c in self.checks:
            out[c.status] += 1
        return out

    def worst(self) -> Status:
        return max((c.status for c in self.checks), key=lambda s: _SEVERITY[s],
                   default=Status.OK)

    def exit_code(self, strict: bool = False) -> int:
        """0 = no FAIL (WARN allowed); 1 = a FAIL, or any WARN under ``strict``."""
        for c in self.checks:
            if c.status is Status.FAIL:
                return 1
            if strict and c.status is Status.WARN:
                return 1
        return 0

    def feature_rollup(self) -> list[tuple[str, Status, list[Check]]]:
        """Per-feature readiness: worst status across that feature's dep checks."""
        order: list[str] = []
        groups: dict[str, list[Check]] = {}
        for c in self.checks:
            if c.feature is None:
                continue
            if c.feature not in groups:
                groups[c.feature] = []
                order.append(c.feature)
            groups[c.feature].append(c)
        rollup = []
        for feat in order:
            members = groups[feat]
            worst = max((m.status for m in members), key=lambda s: _SEVERITY[s])
            rollup.append((feat, worst, members))
        return rollup


# --------------------------------------------------------------------------- #
# Encoding guard (must run before anything prints).                           #
# --------------------------------------------------------------------------- #

def ensure_utf8_stdout() -> None:
    """Best-effort: reconfigure stdout/stderr to utf-8 so a legacy codepage (cp949)
    cannot crash the report on a non-ASCII byte. Never raises."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass


def detected_encoding() -> str | None:
    return getattr(sys.stdout, "encoding", None)


def safe_print(text: str, stream=None) -> None:
    """Write ``text`` + newline, degrading characters the console codepage cannot encode
    to '?' instead of raising UnicodeEncodeError. The report interpolates external strings
    (OS-localized serial-port descriptions, GPU names, paths) that may be non-ASCII even
    after :func:`ensure_utf8_stdout`; on a legacy codepage where the utf-8 reconfigure did
    not take, a raw print would crash the whole report - this is the last line of defense."""
    stream = stream or sys.stdout
    try:
        stream.write(text + "\n")
    except UnicodeEncodeError:
        enc = getattr(stream, "encoding", None) or "ascii"
        stream.write(text.encode(enc, "replace").decode(enc, "replace") + "\n")


# --------------------------------------------------------------------------- #
# Feature -> dependency table (only what src/ actually imports).              #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Feature:
    name: str
    dists: tuple[tuple[str, str], ...]   # (distribution name, import name)
    extra: str | None                    # pyproject extra ('acq', 'label', ...)
    required: bool = False               # a missing required dep is FAIL, else WARN


FEATURES: tuple[Feature, ...] = (
    Feature("core", (("numpy", "numpy"), ("scipy", "scipy")), extra=None, required=True),
    Feature("acquire",
            (("opencv-python", "cv2"), ("pyserial", "serial"), ("matplotlib", "matplotlib")),
            extra="acq"),
    Feature("label", (("mediapipe", "mediapipe"), ("opencv-python", "cv2")), extra="label"),
    Feature("train", (("torch", "torch"),), extra="torch"),
    Feature("ui", (("streamlit", "streamlit"),), extra="ui"),
)

MIN_PYTHON = (3, 10)


# Highest CPython (major, minor) each heavy dep publishes a wheel for. Heuristic, kept
# conservative; used to avoid handing the user a pip command that cannot resolve.
WHEEL_PY_CEILING = {"mediapipe": (3, 12), "torch": (3, 13)}

LOW_DISK_GB = 2.0


# --------------------------------------------------------------------------- #
# Dependency probing.                                                         #
# --------------------------------------------------------------------------- #

@dataclass
class DepInfo:
    dist: str
    import_name: str
    present: bool
    version: str | None = None
    feature_ok: bool = True     # importable AND the API we rely on is real
    note: str = ""


def probe_dep(dist: str, import_name: str) -> DepInfo:
    """Real dependency probe. Presence via find_spec (cheap; does not execute heavy
    modules); the API-shape check imports only the light modules we must inspect."""
    try:
        present = importlib.util.find_spec(import_name) is not None
    except Exception:
        present = False
    version = None
    try:
        version = ilmd.version(dist)
    except Exception:
        version = None
    feature_ok, note = True, ""
    if present and import_name in ("serial", "cv2"):
        try:
            mod = importlib.import_module(import_name)
        except Exception as e:
            return DepInfo(dist, import_name, False, version, False, f"import failed: {e}")
        if import_name == "serial":
            has_serial = hasattr(mod, "Serial")
            try:
                # find_spec on the dotted name imports parent 'serial.tools'; a non-pyserial
                # 'serial' (no tools subpackage) raises ModuleNotFoundError here instead of
                # returning None - guard it so this becomes a WARN, not a doctor crash.
                has_ports = importlib.util.find_spec("serial.tools.list_ports") is not None
            except Exception:
                has_ports = False
            feature_ok = bool(has_serial and has_ports)
            if not feature_ok:
                note = "module 'serial' is not pyserial (no Serial/list_ports)"
        elif import_name == "cv2" and "imshow" not in dir(mod):
            note = "headless build - no cv2.imshow (live view will fail)"
    return DepInfo(dist, import_name, present, version, feature_ok, note)


def check_dependencies(prober=probe_dep) -> list[Check]:
    """One check per (feature, distribution). Deduplicated distributions are probed once."""
    cache: dict[str, DepInfo] = {}
    checks: list[Check] = []
    for feat in FEATURES:
        for dist, imp in feat.dists:
            info = cache.get(imp)
            if info is None:
                info = cache[imp] = prober(dist, imp)
            ok = info.present and info.feature_ok
            if ok:
                status = Status.OK
                detail = f"{dist} {info.version or '?'}"
                if info.note:
                    detail += f" ({info.note})"
                    dkey = "detail.dep_ok_note"
                    dargs = {"dist": dist, "version": info.version or "?", "note": info.note}
                else:
                    dkey = "detail.dep_ok"
                    dargs = {"dist": dist, "version": info.version or "?"}
            else:
                status = Status.FAIL if feat.required else Status.WARN
                detail = info.note or f"{dist} not installed"
                dkey = "detail.dep_note" if info.note else "detail.dep_missing"
                dargs = {"note": info.note} if info.note else {"dist": dist}
            hint = None
            fix_dists: tuple[str, ...] = ()
            if not ok:
                # fix_dists is independent of whether an extra exists: a missing required
                # core dep (numpy/scipy, extra=None) must still be installable by --fix.
                fix_dists = (dist,)
                hint = (project.extra_install_hint(feat.extra) if feat.extra
                        else f"pip install {dist}")
            checks.append(Check(
                name=f"dep:{feat.name}:{dist}", category="dependencies", status=status,
                detail=detail, hint=hint, feature=feat.name, extra=feat.extra,
                fix_dists=fix_dists, detail_key=dkey, detail_args=dargs))
    return checks


def _installed_dists(prober=probe_dep) -> set[str]:
    present = set()
    for feat in FEATURES:
        for dist, imp in feat.dists:
            if prober(dist, imp).present:
                present.add(dist)
    return present


# --------------------------------------------------------------------------- #
# System checks.                                                              #
# --------------------------------------------------------------------------- #

def check_python_version(version_info=None) -> Check:
    v = tuple((version_info or sys.version_info)[:3])
    ok = v[:2] >= MIN_PYTHON
    return Check(
        name="python_version", category="system",
        status=Status.OK if ok else Status.FAIL,
        detail=f"Python {v[0]}.{v[1]}.{v[2]}",
        hint=None if ok else f"{project.NAME} needs Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}",
        detail_key="detail.python_version",
        detail_args={"ver": f"{v[0]}.{v[1]}.{v[2]}"},
        hint_key=None if ok else "hint.need_python",
        hint_args={"ver": f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}", "project": project.NAME})


def check_interpreter_wheels(py=None, prober=probe_dep, ceilings=WHEEL_PY_CEILING) -> list[Check]:
    """Warn when a wanted heavy dep has no wheel for the *running* interpreter, so the
    fix hint isn't a pip command that can never resolve."""
    py = tuple((py or sys.version_info)[:2])
    checks: list[Check] = []
    for dist, ceiling in ceilings.items():
        imp = dist  # both import names match their dist here
        if prober(dist, imp).present:
            continue  # already installed -> no wheel-availability concern
        if py > ceiling:
            checks.append(Check(
                name=f"wheels:{dist}", category="system", status=Status.WARN,
                detail=f"{dist} has no wheel for Python {py[0]}.{py[1]}",
                hint=f"use Python {ceiling[0]}.{ceiling[1]} for the "
                     f"{'acquire+autolabel' if dist == 'mediapipe' else 'train'} stack "
                     f"(pip cannot resolve {dist} on {py[0]}.{py[1]})",
                detail_key="detail.wheels_missing",
                detail_args={"dist": dist, "py": f"{py[0]}.{py[1]}"},
                hint_key="hint.wheels",
                hint_args={"ceiling": f"{ceiling[0]}.{ceiling[1]}",
                           "stack": "acquire+autolabel" if dist == "mediapipe" else "train",
                           "dist": dist, "py": f"{py[0]}.{py[1]}"}))
    return checks


def check_environment(env=None) -> Check:
    """Report the active Python environment (conda / venv / system) so the user knows where
    installs land. A *shared* environment (conda base, OS system Python, pyenv version) is a
    WARN: a ``pip install`` there affects other projects, so a dedicated env is safer."""
    from .envtype import detect_environment
    e = env or detect_environment()
    detail = f"{e.manager} [{e.kind}] '{e.name}' at {e.prefix}"
    dargs = {"manager": e.manager, "kind": e.kind, "name": e.name, "prefix": e.prefix}
    if e.is_shared:
        return Check("environment", "system", Status.WARN, detail,
                     hint="a pip install here affects other projects; a dedicated venv or "
                          "conda env is safer",
                     detail_key="detail.environment", detail_args=dargs,
                     hint_key="hint.shared_env")
    return Check("environment", "system", Status.OK, detail,
                 detail_key="detail.environment", detail_args=dargs)


def _probe_env_python(python_path):
    """Run a tiny probe in another interpreter: its (major.minor) + whether mediapipe is
    importable there (find_spec, so mediapipe is not actually imported/initialized). Returns a
    dict or None if the interpreter is missing/broken."""
    import subprocess
    try:
        out = subprocess.run(
            winproc.python_c(
                python_path,
                "import importlib.util,sys;"
                "print('%d.%d|%s' % (sys.version_info[0], sys.version_info[1], "
                "importlib.util.find_spec('mediapipe') is not None))"),
            capture_output=True, text=True, timeout=30, **winproc.no_window_kwargs())
    except Exception:
        return None
    if out.returncode != 0:
        return None
    try:
        pyver, mp = out.stdout.strip().split("|")
    except ValueError:
        return None
    return {"py": pyver, "mediapipe": mp == "True"}


def _autolabel_candidates(root, conda_exe, env_name, venv_dir, environ):
    """(label, python_path) pairs to probe for a dedicated autolabel env. Covers conda AND
    micromamba env roots (whose envs live under MAMBA_ROOT_PREFIX, not the binary dir) and the
    venv both at the project root and the process CWD (the venv remedy creates it CWD-relative)."""
    home = os.path.expanduser("~")

    def _cpy(prefix):
        return (os.path.join(prefix, "python.exe") if os.name == "nt"
                else os.path.join(prefix, "bin", "python"))

    def _vpy(prefix):
        return (os.path.join(prefix, "Scripts", "python.exe") if os.name == "nt"
                else os.path.join(prefix, "bin", "python"))

    env_roots = []
    if conda_exe:                                     # conda/mamba: <install>/envs
        env_roots.append(os.path.join(os.path.dirname(os.path.dirname(conda_exe)), "envs"))
    if environ.get("MAMBA_ROOT_PREFIX"):              # micromamba's configured root
        env_roots.append(os.path.join(environ["MAMBA_ROOT_PREFIX"], "envs"))
    env_roots.append(os.path.join(home, "micromamba", "envs"))   # micromamba default
    env_roots.append(os.path.join(home, ".conda", "envs"))       # per-user conda envs

    candidates = [(f"conda env {env_name}", _cpy(os.path.join(er, env_name))) for er in env_roots]
    for base in (str(root), os.getcwd()):             # venv: project root AND process CWD
        candidates.append((venv_dir, _vpy(os.path.join(base, venv_dir))))

    seen, uniq = set(), []                            # de-dup identical python paths
    for label, py in candidates:
        if py not in seen:
            seen.add(py)
            uniq.append((label, py))
    return uniq


def check_autolabel_env(root=None, conda_exe=None, env_name=project.AUTOLABEL_CONDA_ENV,
                        venv_dir=project.AUTOLABEL_VENV_DIR, prober=None, isfile=None,
                        environ=None) -> Check | None:
    """Detect a dedicated 3.12 autolabel environment (created by the doctor's conda/venv remedy)
    and report whether it is ready. This is what makes a successful 'create env' visible: the
    running interpreter is unchanged, so ``wheels:mediapipe`` stays WARN, but a ready autolabel
    env shows up here as OK. Scans ALL candidate locations and prefers a ready one over an
    existing-but-incomplete one. Returns None when no such env exists (no row before creation)."""
    from .envtype import find_conda
    root = root if root is not None else find_project_root()
    conda_exe = conda_exe if conda_exe is not None else find_conda()
    isfile = isfile or os.path.isfile
    prober = prober or _probe_env_python
    environ = os.environ if environ is None else environ

    warn = None                                       # first existing-but-not-ready env, if any
    for label, py in _autolabel_candidates(root, conda_exe, env_name, venv_dir, environ):
        if not isfile(py):
            continue
        info = prober(py)
        if info is None:
            warn = warn or Check("autolabel_env", "system", Status.WARN,
                                 f"autolabel env '{label}' exists but could not be probed",
                                 hint="re-run the autolabel env setup",
                                 detail_key="detail.autolabel_unprobed",
                                 detail_args={"label": label},
                                 hint_key="hint.autolabel_setup")
        elif info["mediapipe"]:                       # ready -> the visible success signal
            return Check("autolabel_env", "system", Status.OK,
                         f"autolabel env ready: {label} (Python {info['py']}, mediapipe installed)",
                         hint=f"target it with  --python {py}",
                         extra=py,                     # the env python (autolabel self-test target)
                         detail_key="detail.autolabel_ready",
                         detail_args={"label": label, "py": info["py"]},
                         hint_key="hint.target_python", hint_args={"py": py})
        else:
            warn = warn or Check("autolabel_env", "system", Status.WARN,
                                 f"autolabel env '{label}' exists (Python {info['py']}) but "
                                 "mediapipe is not installed",
                                 hint="re-run the autolabel env setup to install the stack",
                                 detail_key="detail.autolabel_no_mediapipe",
                                 detail_args={"label": label, "py": info["py"]},
                                 hint_key="hint.autolabel_setup_stack")
    return warn


_NON_ACCEL_EPS = ("CPUExecutionProvider", "AzureExecutionProvider")


def _probe_onnx_providers(python_exe):
    """Probe onnxruntime in another interpreter. Returns (state, data): ("ok", [providers]);
    ("missing", None) ONLY when it is definitely not installed (ModuleNotFoundError); ("broken",
    "<err>") when it IS installed but its Python import raises; ("unknown", "<why>") when the
    probe gives no verdict (timeout, native/C-level abort, non-zero exit) - installed-but-broken
    is far likelier than absent there, so neither "broken" nor "unknown" is treated as missing."""
    import subprocess
    # A broken install raises ModuleNotFoundError for a SUBMODULE (e.g. the native
    # onnxruntime.capi.onnxruntime_pybind11_state when its .pyd/.so is missing), so classify
    # 'missing' ONLY when the absent module is top-level onnxruntime; a submodule/dep MNFE is
    # a broken install (reinstall), not an absent one.
    script = (
        "try:\n"
        "    import onnxruntime as ort\n"
        "except ModuleNotFoundError as e:\n"
        "    print('KLORT_MISSING' if e.name == 'onnxruntime' else "
        "'KLORT_ERR:ModuleNotFoundError: ' + str(e))\n"
        "except Exception as e:\n"
        "    print('KLORT_ERR:' + type(e).__name__ + ': ' + str(e))\n"
        "else:\n"
        "    print('KLORT_OK:' + ','.join(ort.get_available_providers()))\n")
    try:
        out = subprocess.run(winproc.python_c(python_exe, script), capture_output=True, text=True, timeout=30,
                             **winproc.no_window_kwargs())
    except Exception as e:
        return ("unknown", f"{type(e).__name__}: {e}")
    for line in out.stdout.splitlines():
        if line.startswith("KLORT_MISSING"):
            return ("missing", None)
        if line.startswith("KLORT_ERR:"):
            return ("broken", line[len("KLORT_ERR:"):])
        if line.startswith("KLORT_OK:"):
            return ("ok", [p for p in line[len("KLORT_OK:"):].split(",") if p])
    return ("unknown", "the onnxruntime probe printed no result")


def check_accelerators(python_exe=None, prober=None) -> Check:
    """Detect GPU/NPU compute accelerators via ONNX Runtime execution providers - vendor-agnostic
    (DirectML=any DX12 GPU/NPU, OpenVINO=Intel, QNN=Qualcomm, CUDA=NVIDIA). onnxruntime is
    optional; when absent this is an INFO with an install hint (the GUI offers the install)."""
    py = python_exe or sys.executable
    prober = prober or _probe_onnx_providers
    state, data = prober(py)
    if state == "missing":
        return Check("accelerators", "gpu/torch", Status.INFO,
                     "onnxruntime not installed - install it to detect/test GPU/NPU accelerators",
                     hint="pip install onnxruntime-directml (Windows) enables DirectML GPU/NPU",
                     detail_key="detail.accel_missing", hint_key="hint.onnx_install")
    if state in ("broken", "unknown"):                # present but unusable / unprobeable
        detail = (f"onnxruntime is installed but fails to import: {data}" if state == "broken"
                  else f"onnxruntime could not be probed (installed but the probe "
                       f"failed/timed out): {data}")
        return Check("accelerators", "gpu/torch", Status.WARN, detail,
                     hint="reinstall onnxruntime (its native runtime may be missing), e.g. "
                          "pip install --force-reinstall onnxruntime-directml",
                     detail_key="detail.accel_broken" if state == "broken" else "detail.accel_unknown",
                     detail_args={"data": data}, hint_key="hint.onnx_reinstall")
    accel = [p for p in data if p not in _NON_ACCEL_EPS]
    if accel:
        return Check("accelerators", "gpu/torch", Status.OK,
                     "ONNX Runtime accelerators: " + ", ".join(accel),
                     detail_key="detail.accel_ok", detail_args={"accel": ", ".join(accel)})
    return Check("accelerators", "gpu/torch", Status.INFO,
                 "ONNX Runtime present but only the CPU provider (no GPU/NPU accelerator EP)",
                 hint="install onnxruntime-directml / -openvino / -qnn for your accelerator",
                 detail_key="detail.accel_cpu_only", hint_key="hint.onnx_accel")


def check_stdout_encoding(encoding=None) -> Check:
    enc = (encoding or detected_encoding() or "unknown").lower()
    legacy = enc not in ("utf-8", "utf8", "cp65001")
    return Check(
        name="stdout_encoding", category="system",
        status=Status.INFO,
        detail=f"stdout encoding: {enc}"
               + (" (legacy codepage; output reconfigured to utf-8)" if legacy else ""),
        detail_key="detail.stdout_encoding_legacy" if legacy else "detail.stdout_encoding",
        detail_args={"enc": enc})


# --------------------------------------------------------------------------- #
# Cross-dependency checks.                                                    #
# --------------------------------------------------------------------------- #

def _try_import(name: str) -> tuple[bool, str]:
    try:
        importlib.import_module(name)
        return True, ""
    except Exception as e:  # ABI mismatch surfaces here at import time
        return False, str(e)


_ABI_SIGNATURE = re.compile(r"numpy|api version|_array_api|is not available", re.I)


def check_numpy_abi(numpy_major=None, present=None, importer=_try_import) -> Check:
    """FAIL when an installed numpy-linked dep (scipy/torch/mediapipe) actually breaks
    against numpy 2.x; WARN when such a dep fails to import for another reason - so a
    broken import is never hidden behind a green 'imports cleanly'. numpy 1.x = no risk."""
    if numpy_major is None:
        try:
            import numpy
            numpy_major = int(numpy.__version__.split(".")[0])
        except Exception:
            return Check("numpy_abi", "dependencies", Status.INFO,
                         "numpy not importable - skipped",
                         detail_key="detail.abi_no_numpy")
    deps = ("scipy", "torch", "mediapipe")
    if present is None:
        installed = _installed_dists()
        present = {d: d in installed for d in deps}
    if numpy_major < 2:
        return Check("numpy_abi", "dependencies", Status.OK,
                     f"numpy {numpy_major}.x - no cross-package ABI risk",
                     detail_key="detail.abi_numpy1", detail_args={"major": numpy_major})
    abi_broken: list[str] = []
    other_broken: list[str] = []
    tested: list[str] = []
    for dep in deps:
        if present.get(dep):
            tested.append(dep)
            ok, msg = importer(dep)
            if not ok:
                first = msg.splitlines()[0][:90] if msg else "import failed"
                (abi_broken if _ABI_SIGNATURE.search(msg or "") else other_broken).append(
                    f"{dep} ({first})")
    if abi_broken:
        return Check(
            "numpy_abi", "dependencies", Status.FAIL,
            f"numpy {numpy_major}.x is incompatible with: {', '.join(abi_broken)}",
            hint="pin numpy<2 (pip install 'numpy<2') or upgrade the offending package",
            detail_key="detail.abi_incompatible",
            detail_args={"major": numpy_major, "deps": ", ".join(abi_broken)},
            hint_key="hint.numpy_pin")
    if other_broken:
        return Check(
            "numpy_abi", "dependencies", Status.WARN,
            f"installed dep fails to import (not a numpy-ABI error): {', '.join(other_broken)}",
            hint="reinstall the package or run --verify to see the full import error",
            detail_key="detail.abi_other_broken", detail_args={"deps": ", ".join(other_broken)},
            hint_key="hint.reinstall_verify")
    if tested:
        return Check("numpy_abi", "dependencies", Status.OK,
                     f"numpy {numpy_major}.x - {', '.join(tested)} import cleanly",
                     detail_key="detail.abi_clean",
                     detail_args={"major": numpy_major, "deps": ", ".join(tested)})
    return Check("numpy_abi", "dependencies", Status.OK,
                 f"numpy {numpy_major}.x - no ABI-linked dependency installed to check",
                 detail_key="detail.abi_none", detail_args={"major": numpy_major})


def check_opencv_gui(prober=probe_dep, dist_lister=None) -> Check:
    """WARN if the active cv2 is headless or both opencv distributions are installed
    (the winning import is then nondeterministic)."""
    info = prober("opencv-python", "cv2")
    if not info.present:
        return Check("opencv_gui", "dependencies", Status.INFO, "opencv not installed",
                     detail_key="detail.opencv_absent")
    lister = dist_lister or _distribution_names
    names = lister()
    dual = "opencv-python" in names and "opencv-python-headless" in names
    headless = "no cv2.imshow" in info.note or "headless" in info.note
    if dual:
        return Check("opencv_gui", "dependencies", Status.WARN,
                     "both opencv-python and opencv-python-headless installed",
                     hint="pip uninstall opencv-python-headless (keep the GUI build for --live)",
                     detail_key="detail.opencv_dual", hint_key="hint.opencv_uninstall_headless")
    if headless:
        return Check("opencv_gui", "dependencies", Status.WARN,
                     "active cv2 is a headless build (no imshow)",
                     hint="pip install opencv-python (live view needs the GUI build)",
                     detail_key="detail.opencv_headless", hint_key="hint.opencv_install_gui")
    return Check("opencv_gui", "dependencies", Status.OK, "cv2 GUI build (imshow present)",
                 detail_key="detail.opencv_gui_ok")


def _distribution_names() -> set[str]:
    try:
        return {d.metadata["Name"].lower() for d in ilmd.distributions()
                if d.metadata["Name"]}
    except Exception:
        return set()


# --------------------------------------------------------------------------- #
# Device checks (passive by default; active under --probe).                   #
# --------------------------------------------------------------------------- #

def check_webcam(active=False, camera=0, prober=probe_dep, opener=None) -> Check:
    info = prober("opencv-python", "cv2")
    if not info.present:
        return Check("webcam", "devices", Status.WARN, "opencv not installed",
                     hint=project.extra_install_hint("acq"), extra="acq",
                     fix_dists=("opencv-python",), detail_key="detail.opencv_absent")
    if not active:
        return Check("webcam", "devices", Status.INFO,
                     "opencv available - pass --probe to open the camera",
                     detail_key="detail.webcam_passive")
    open_cam = opener or _open_webcam
    try:
        res = open_cam(camera)
    except Exception as e:
        return Check("webcam", "devices", Status.WARN,
                     f"probe error on camera {camera}: {e}",
                     detail_key="detail.webcam_probe_error",
                     detail_args={"camera": camera, "err": str(e)})
    kind, msg = res
    status = Status.OK if kind == "ok" else Status.WARN
    hint = None
    hint_key = None
    if kind == "black":
        hint = ("camera opened but frames are black - check Windows camera privacy or "
                "close the app using it")
        hint_key = "hint.cam_black"
    elif kind == "absent":
        hint = "no camera at that index - try a different --camera N"
        hint_key = "hint.cam_absent"
    return Check("webcam", "devices", status, f"camera {camera}: {msg}", hint=hint,
                 detail_key="detail.webcam_result", detail_args={"camera": camera, "msg": msg},
                 hint_key=hint_key)


def _open_webcam(index):  # pragma: no cover - real hardware path
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(index)
    try:
        if not cap.isOpened():
            return ("absent", "could not open")
        frame = None
        for _ in range(5):  # warm up; first MSMF frame is often garbage
            _ok, frame = cap.read()
        if frame is None:
            return ("absent", "opened but no frame")
        if not np.asarray(frame).any():
            return ("black", "opened but all-black frame")
        h, w = frame.shape[:2]
        return ("ok", f"{w}x{h} frame captured")
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


def check_serial(active=False, port=None, baud=115200, channels=8,
                 prober=probe_dep, lister=None, opener=None) -> list[Check]:
    info = prober("pyserial", "serial")
    if not (info.present and info.feature_ok):
        return [Check("serial", "devices", Status.WARN,
                      "pyserial not installed - cannot enumerate ports",
                      hint=project.extra_install_hint("acq"), extra="acq",
                      fix_dists=("pyserial",), detail_key="detail.serial_absent")]
    checks: list[Check] = []
    list_ports = lister or _list_serial_ports
    enumerated = True
    try:
        ports = list_ports()
    except Exception as e:
        checks.append(Check("serial_ports", "devices", Status.WARN,
                            f"could not enumerate serial ports: {e}",
                            detail_key="detail.serial_enum_error", detail_args={"err": str(e)}))
        ports, enumerated = [], False
    if ports:
        checks.append(Check("serial_ports", "devices", Status.INFO,
                            "candidate ports: " + "; ".join(ports)
                            + " (a port is not necessarily the EMG sensor)",
                            detail_key="detail.serial_candidates",
                            detail_args={"ports": "; ".join(ports)}))
    elif enumerated:
        checks.append(Check("serial_ports", "devices", Status.INFO, "no serial ports found",
                            detail_key="detail.serial_none"))

    if not active:
        return checks
    if not port:
        checks.append(Check("serial_probe", "devices", Status.WARN,
                            "pass --port COMx to open-probe (never auto-picked; "
                            "opening a port may reset an MCU sensor)",
                            detail_key="detail.serial_no_port"))
        return checks
    open_port = opener or _open_serial
    try:
        kind, msg = open_port(port, baud, channels)
    except Exception as e:
        checks.append(Check("serial_probe", "devices", Status.WARN,
                            f"probe error on {port}: {e}",
                            detail_key="detail.serial_probe_error",
                            detail_args={"port": port, "err": str(e)}))
        return checks
    status = Status.OK if kind == "ok" else Status.WARN
    hint = {"busy": f"{port} is held by another program - close it and retry",
            "absent": f"no such port {port}",
            "silent": f"{port} opens but no valid samples - check --baud/--channels/--sep "
                      "and that the sensor is powered"}.get(kind)
    hint_key = {"busy": "hint.serial_busy", "absent": "hint.serial_absent",
                "silent": "hint.serial_silent"}.get(kind)
    checks.append(Check("serial_probe", "devices", status, f"{port}: {msg}", hint=hint,
                        detail_key="detail.serial_probe_result",
                        detail_args={"port": port, "msg": msg},
                        hint_key=hint_key, hint_args={"port": port}))
    return checks


def _list_serial_ports():  # pragma: no cover - depends on host
    from serial.tools import list_ports
    out = []
    for p in list_ports.comports():
        label = p.device
        if getattr(p, "description", None):
            label += f" ({p.description})"
        if getattr(p, "vid", None) is not None:
            label += f" [{p.vid:04x}:{p.pid or 0:04x}]"
        out.append(label)
    return out


def _open_serial(port, baud, channels):  # pragma: no cover - real hardware path
    import time

    import serial
    try:
        ser = serial.Serial(port, baud, timeout=0)
    except serial.SerialException as e:
        m = str(e).lower()
        if "access is denied" in m or "permission" in m:
            return ("busy", str(e))
        return ("absent", str(e))
    try:
        deadline = time.perf_counter() + 0.5
        parsed = 0
        while time.perf_counter() < deadline:
            if ser.in_waiting:
                raw = ser.readline().decode("ascii", "ignore").strip()
                if raw and len(raw.split()) == channels:
                    parsed += 1
            time.sleep(0.005)
        if parsed:
            return ("ok", f"streaming ~{parsed} valid samples in 0.5s")
        return ("silent", "opened but 0 valid samples")
    finally:
        ser.close()


def check_videowriter(prober=probe_dep, writer=None) -> Check:
    """Hardware-free: confirm the opencv build can actually encode the mp4v video.mp4
    that acquire writes. A minimal/headless build opens the writer, silently no-ops
    write(), and leaves a 0-byte file - so a green camera probe alone is misleading."""
    info = prober("opencv-python", "cv2")
    if not info.present:
        return Check("videowriter", "devices", Status.INFO, "opencv not installed",
                     detail_key="detail.opencv_absent")
    write = writer or _probe_videowriter
    try:
        ok, msg = write()
    except Exception as e:
        return Check("videowriter", "devices", Status.WARN, f"mp4v probe error: {e}",
                     detail_key="detail.vw_probe_error", detail_args={"err": str(e)})
    return Check("videowriter", "devices", Status.OK if ok else Status.WARN, msg,
                 hint=None if ok else "this opencv build cannot encode mp4v - a recorded "
                      "video.mp4 would be empty; reinstall opencv-python (not headless)",
                 detail_key="detail.vw_ok" if ok else "detail.vw_result",
                 detail_args={} if ok else {"msg": msg},
                 hint_key=None if ok else "hint.vw_cannot_encode")


def _probe_videowriter():  # pragma: no cover - depends on the opencv/ffmpeg build
    import cv2
    import numpy as np
    path = os.path.join(tempfile.gettempdir(),
                        f"setup_ready_vwprobe_{os.getpid()}.mp4")
    try:
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 64))
        opened = bool(vw.isOpened())
        if opened:
            vw.write(np.zeros((64, 64, 3), np.uint8))
        vw.release()
        size = os.path.getsize(path) if os.path.exists(path) else 0
        if opened and size > 0:
            return True, "mp4v encoder OK (temp write succeeded)"
        return False, f"mp4v writer failed (opened={opened}, {size} bytes written)"
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def check_windows_camera_privacy(reader=None) -> Check | None:
    """Windows only: passively read the desktop-app camera consent (no device open)."""
    if platform.system() != "Windows":
        return None
    read = reader or _read_camera_consent
    try:
        value = read()
    except Exception as e:
        return Check("camera_privacy", "devices", Status.INFO,
                     f"could not read camera privacy setting: {e}",
                     detail_key="detail.cam_priv_error", detail_args={"err": str(e)})
    if value == "Deny":
        return Check("camera_privacy", "devices", Status.WARN,
                     "Windows desktop-app camera access is OFF",
                     hint="Settings > Privacy & security > Camera > "
                          "'Let desktop apps access your camera' -> On",
                     detail_key="detail.cam_priv_off", hint_key="hint.cam_settings")
    return Check("camera_privacy", "devices", Status.OK,
                 f"Windows camera access: {value or 'Allow'}",
                 detail_key="detail.cam_priv_ok", detail_args={"value": value or "Allow"})


def _read_camera_consent():  # pragma: no cover - Windows registry
    if sys.platform != "win32":
        return None
    import winreg
    path = (r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager"
            r"\ConsentStore\webcam")
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, path) as k:
                val, _ = winreg.QueryValueEx(k, "Value")
                return val
        except OSError:
            continue
    return None


# --------------------------------------------------------------------------- #
# Workspace checks.                                                           #
# --------------------------------------------------------------------------- #

def check_config_file(root=".") -> Check:
    p = Path(root) / project.CONFIG_FILE
    if p.exists():
        return Check("config_file", "workspace", Status.OK, f"found {p}",
                     detail_key="detail.config_found", detail_args={"path": str(p)})
    return Check("config_file", "workspace", Status.INFO,
                 f"no {p} (defaults are used; config is optional)",
                 detail_key="detail.config_none", detail_args={"path": str(p)})


def check_out_writable(root=".", out_root=project.OUTPUT_DIR) -> Check:
    """Can the output folder be written? A folder that does not exist yet is judged by its nearest
    existing ancestor, so the scan itself never creates it (a health check makes no changes)."""
    path = Path(out_root)
    if not path.is_absolute():
        path = (Path(root) / out_root).resolve()
    probe_dir = next((p for p in (path, *path.parents) if p.is_dir()), None)
    try:
        if path.exists() and not path.is_dir():
            raise NotADirectoryError(f"{path} is a file, not a folder")
        if probe_dir is None:
            raise FileNotFoundError(f"no existing parent folder for {path}")
        with tempfile.NamedTemporaryFile(dir=probe_dir, delete=True):
            pass
    except Exception as e:
        return Check("out_writable", "workspace", Status.WARN,
                     f"cannot write to {path}: {e}",
                     hint="choose a writable --record/out directory",
                     detail_key="detail.out_not_writable",
                     detail_args={"path": str(path), "err": str(e)},
                     hint_key="hint.choose_writable")
    if probe_dir == path:
        return Check("out_writable", "workspace", Status.OK, f"writable: {path}",
                     detail_key="detail.out_writable", detail_args={"path": str(path)})
    return Check("out_writable", "workspace", Status.OK,
                 f"writable (created on first run): {path}",
                 detail_key="detail.out_creatable", detail_args={"path": str(path)})


def check_disk_headroom(root=".", out_root=project.OUTPUT_DIR, min_gb=LOW_DISK_GB, usage=None) -> Check:
    path = Path(out_root)
    if not path.is_absolute():
        path = (Path(root) / out_root).resolve()
    probe = path if path.exists() else path.parent
    try:
        _total, _used, free = usage or shutil.disk_usage(probe)
    except Exception as e:
        return Check("disk_headroom", "workspace", Status.INFO,
                     f"could not read free disk: {e}",
                     detail_key="detail.disk_error", detail_args={"err": str(e)})
    free_gb = free / (1024 ** 3)
    status = Status.WARN if free_gb < min_gb else Status.OK
    hint = ("free up space - a webcam session buffers frames in RAM then writes an mp4"
            if status is Status.WARN else None)
    return Check("disk_headroom", "workspace", status,
                 f"{free_gb:.1f} GB free on {probe}", hint=hint,
                 detail_key="detail.disk_free",
                 detail_args={"gb": f"{free_gb:.1f}", "probe": str(probe)},
                 hint_key="hint.free_space" if status is Status.WARN else None)


def check_real_dataset(root=".", data_root="data", scanner=None) -> Check:
    path = Path(data_root)
    if not path.is_absolute():
        path = (Path(root) / data_root).resolve()
    scan = scanner or _scan_ninapro
    try:
        loadable, unreadable = scan(path)
    except Exception as e:
        return Check("real_dataset", "workspace", Status.INFO,
                     f"could not scan {path}: {e}",
                     detail_key="detail.dataset_scan_error",
                     detail_args={"path": str(path), "err": str(e)})
    if loadable:
        detail = f"{loadable} Ninapro .mat file(s) with 'emg' under {path}"
        if unreadable:
            detail += f"; {unreadable} unreadable (v7.3/HDF5 needs h5py)"
            dkey = "detail.dataset_found_unreadable"
            dargs = {"n": loadable, "path": str(path), "u": unreadable}
        else:
            dkey = "detail.dataset_found"
            dargs = {"n": loadable, "path": str(path)}
        return Check("real_dataset", "workspace", Status.OK, detail,
                     detail_key=dkey, detail_args=dargs)
    msg = "no loadable Ninapro .mat under data_root - real-data experiments unavailable, " \
          "synthetic only"
    if unreadable:
        msg = f"{unreadable} .mat present but unreadable (v7.3/HDF5 needs h5py); " + msg
        return Check("real_dataset", "workspace", Status.INFO, msg,
                     detail_key="detail.dataset_none_unreadable", detail_args={"u": unreadable})
    return Check("real_dataset", "workspace", Status.INFO, msg,
                 detail_key="detail.dataset_none")


def _scan_ninapro(path: Path):  # pragma: no cover - filesystem + scipy
    if not path.exists():
        return 0, 0
    try:
        from scipy.io import whosmat
    except Exception as e:
        # do not masquerade "scipy absent" (e.g. in the standalone binary) as "no dataset"
        raise RuntimeError("scipy is required to scan .mat datasets") from e
    loadable = unreadable = 0
    for mat in path.rglob("*.mat"):
        try:
            names = [n for (n, _shape, _cls) in whosmat(str(mat))]
            if "emg" in names:
                loadable += 1
        except Exception:
            unreadable += 1
    return loadable, unreadable


# --------------------------------------------------------------------------- #
# Orchestration.                                                              #
# --------------------------------------------------------------------------- #

def find_project_root(start=".") -> str:
    """Nearest ancestor holding pyproject.toml / configs/default.yaml, so workspace
    checks resolve to the project - not wherever the console script was invoked."""
    p = Path(start).resolve()
    for cand in (p, *p.parents):
        if (cand / "pyproject.toml").exists() or (cand / project.CONFIG_FILE).exists():
            return str(cand)
    return str(p)


def run_health(root=None, active_probe=False, camera=0, port=None,
               only: set[str] | None = None, prober=probe_dep, dep_prober=None,
               python_version=None, abi_check=True, opencv_dist_lister=None,
               include_environment=False) -> HealthReport:
    """Assemble every non-torch check into a report. ``doctor`` adds the gpu/torch
    section on top. ``only`` filters by category. ``root=None`` auto-detects the
    project root.

    Delegation (frozen binary / ``--python``): ``dep_prober`` sources the dependency +
    system checks from an *external* interpreter (defaults to ``prober``), and
    ``python_version`` is that interpreter's version. Device and workspace checks always
    run natively (bundled libraries / real hardware). ``abi_check`` runs the live
    numpy-ABI import check; disable it when delegating (the target's torch import, probed
    remotely, already surfaces an ABI break)."""
    if root is None:
        root = find_project_root()
    dep_prober = dep_prober or prober
    report = HealthReport()

    def want(cat):
        return only is None or cat in only

    if want("system"):
        report.add(check_python_version(python_version))
        # The environment check describes the RUNNING interpreter, so it is only valid when the
        # running interpreter is the install target (local path). It is opt-in so the delegated
        # (--python / frozen) report - whose system section is about the EXTERNAL target - does
        # not gain a spurious WARN describing the host/bundle.
        if include_environment:
            report.add(check_environment())
        report.extend(check_interpreter_wheels(py=python_version, prober=dep_prober))
        if include_environment:                  # a ready autolabel env (local only)
            aenv = check_autolabel_env(root=root)
            if aenv is not None:
                report.add(aenv)
        report.add(check_stdout_encoding())
    if want("dependencies"):
        report.extend(check_dependencies(prober=dep_prober))
        if abi_check:
            report.add(check_numpy_abi())
        # opencv_dist_lister keeps the dual-build check off the HOST's metadata when
        # delegating (the dual detection would otherwise describe the wrong interpreter).
        report.add(check_opencv_gui(prober=dep_prober, dist_lister=opencv_dist_lister))
    if want("devices"):
        report.add(check_webcam(active=active_probe, camera=camera, prober=prober))
        report.extend(check_serial(active=active_probe, port=port, prober=prober))
        report.add(check_videowriter(prober=prober))
        priv = check_windows_camera_privacy()
        if priv is not None:
            report.add(priv)
    if want("workspace"):
        report.add(check_config_file(root))
        report.add(check_out_writable(root))
        report.add(check_disk_headroom(root))
        report.add(check_real_dataset(root))
    _demote_handled_mediapipe(report)
    return report


def _demote_handled_mediapipe(report):
    """When a dedicated autolabel env (Python 3.12 + mediapipe) is ready, the RUNNING interpreter's
    missing mediapipe is expected and already handled: demote wheels:mediapipe / dep:label:mediapipe
    from WARN to INFO so a resolved situation does not drag the overall verdict down. The env-create
    and pip remedies are gated on the env NOT being ready / the check being WARN, so this is
    consistent - once demoted, neither remedy is offered."""
    if any(c.name == "autolabel_env" and c.status is Status.OK for c in report.checks):
        for c in report.checks:
            if c.name in ("wheels:mediapipe", "dep:label:mediapipe") and c.status is Status.WARN:
                c.status = Status.INFO
                c.hint = "handled by the ready autolabel environment (Python 3.12)"
                c.hint_key = "hint.mediapipe_handled"
    return report


CATEGORIES = ("system", "dependencies", "gpu/torch", "devices", "workspace")


def _report_pyver(report: HealthReport):
    """The TARGET interpreter's (major, minor) as recorded in the report's python_version check,
    or None. Lets wheel-blocking be judged against the interpreter the report DESCRIBES (a picked
    env / delegated --python target) rather than whatever interpreter is running this code - which
    for the GUI or a frozen binary is a different, often newer Python."""
    for c in report.checks:
        if c.name == "python_version":
            m = re.match(r"Python (\d+)\.(\d+)", c.detail)
            if m:
                return (int(m.group(1)), int(m.group(2)))
    return None


def missing_fix_dists(report: HealthReport, py=None,
                      ceilings=WHEEL_PY_CEILING) -> tuple[list[str], list[str]]:
    """Return (installable_dists, blocked_notes) for ``--fix``. A dist whose wheel does not exist
    for the TARGET interpreter is *blocked*, not installable. The target version is taken from an
    explicit ``py``, else the report's own python_version row, else the running interpreter - so a
    3.12 target correctly shows mediapipe as installable even when the GUI/app runs on 3.13."""
    py = tuple((py or _report_pyver(report) or sys.version_info)[:2])
    installable: list[str] = []
    blocked: list[str] = []
    seen = set()
    for c in report.checks:
        if c.status not in (Status.WARN, Status.FAIL):
            continue
        for dist in c.fix_dists:
            if dist in seen:
                continue
            seen.add(dist)
            ceiling = ceilings.get(dist)
            if ceiling and py > ceiling:
                blocked.append(f"{dist} (no wheel for Python {py[0]}.{py[1]})")
            else:
                installable.append(dist)
    return installable, blocked


def pip_fix_plan(report: HealthReport, py=None) -> tuple[list[str], list[str], bool]:
    """(pip_installable, blocked_notes, torch_wanted) for a generic "install what is missing"
    fix. torch is never part of it: the right wheel depends on the GPU, so it is routed to the
    torch provisioner (``--install`` / the torch remedy). Shared by the CLI --fix and the GUI."""
    installable, blocked = missing_fix_dists(report, py=py)
    return [d for d in installable if d != "torch"], blocked, "torch" in installable


# --------------------------------------------------------------------------- #
# Rendering (strictly ASCII).                                                 #
# --------------------------------------------------------------------------- #

def render_report(report: HealthReport) -> str:
    L: list[str] = []
    L.append("=" * 68)
    L.append("setup-ready - system health")
    L.append("=" * 68)

    by_cat: dict[str, list[Check]] = {}
    for c in report.checks:
        by_cat.setdefault(c.category, []).append(c)
    for cat in CATEGORIES:
        items = by_cat.get(cat)
        if not items:
            continue
        L.append(f"[{cat}]")
        for c in items:
            L.append(f"  {_TAG[c.status]:>4}  {c.name:<22} {c.detail}")
            if c.hint:
                L.append(f"        -> {c.hint}")
        L.append("-" * 68)

    rollup = report.feature_rollup()
    if rollup:
        L.append("feature readiness")
        for feat, status, _members in rollup:
            word = "READY" if status is Status.OK else _TAG[status]
            L.append(f"  {feat:<10} {word}")
        L.append("-" * 68)

    counts = report.counts()
    L.append(f"summary: {counts[Status.OK]} pass, {counts[Status.WARN]} warn, "
             f"{counts[Status.FAIL]} fail, {counts[Status.INFO]} info")
    verdict = report.worst()
    L.append("verdict: " + {
        Status.OK: "all good", Status.INFO: "all good (informational notes above)",
        Status.WARN: "usable, with warnings", Status.FAIL: "not ready - fix the FAILs above",
    }[verdict])
    L.append("=" * 68)
    return "\n".join(L)


def _json_args(args: dict) -> dict:
    """i18n format args as JSON-safe scalars (a Path or other object becomes its str)."""
    return {k: v if isinstance(v, (str, int, float, bool, type(None))) else str(v)
            for k, v in args.items()}


def to_dict(report: HealthReport) -> dict:
    def one(c: Check):
        return {"name": c.name, "category": c.category, "status": c.status.value,
                "detail": c.detail, "hint": c.hint, "feature": c.feature, "extra": c.extra,
                "fix_dists": list(c.fix_dists),
                "detail_key": c.detail_key, "detail_args": _json_args(c.detail_args),
                "hint_key": c.hint_key, "hint_args": _json_args(c.hint_args)}
    return {
        "checks": [one(c) for c in report.checks],
        "features": {f: s.value for f, s, _ in report.feature_rollup()},
        "counts": {s.value: n for s, n in report.counts().items()},
        "verdict": report.worst().value,
    }


def report_from_dict(d: dict) -> HealthReport:
    """Inverse of :func:`to_dict` for the checks (features/counts/verdict are derived). Lets a
    caller run the scan in a child process and rebuild the same report from its --json output."""
    report = HealthReport()
    for c in d.get("checks", []):
        report.add(Check(
            name=c["name"], category=c["category"], status=Status(c["status"]),
            detail=c.get("detail") or "", hint=c.get("hint"), feature=c.get("feature"),
            extra=c.get("extra"), fix_dists=tuple(c.get("fix_dists") or ()),
            detail_key=c.get("detail_key"), detail_args=dict(c.get("detail_args") or {}),
            hint_key=c.get("hint_key"), hint_args=dict(c.get("hint_args") or {})))
    return report
