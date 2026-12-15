"""Full-system health check for a Python ML workstation (the ``doctor``'s default action).

Answers one question: *can this machine run the ML project I care about right now - and if
not, what is wrong and how do I fix it?* The project is a :mod:`setup_ready.profiles` preset
(PyTorch, Hugging Face, YOLO, ComfyUI, Whisper, llama.cpp, OpenCV/MediaPipe) or the
requirements file of any folder.

The torch/CUDA provisioning lives in :mod:`setup_ready.doctor`; this module owns every
other check and the report model. It needs only the stdlib and ``packaging`` (the checked
libraries are imported lazily and guarded) so the doctor runs in a bare environment
*before* the project's dependencies are installed.

Design notes (from an adversarial review that ran on the real dev box):

  * ``sys.stdout`` is a legacy codepage (cp949) when redirected/piped, so a non-ASCII
    glyph - or a non-ASCII path/GPU name - crashes the report with UnicodeEncodeError.
    :func:`ensure_utf8_stdout` reconfigures the streams and the renderer stays ASCII.
  * A dependency that imports in isolation can still be broken: numpy 2.x beside a
    torch/mediapipe built for numpy<2 imports fine alone then hard-crashes together
    (:func:`check_numpy_abi`), and ``opencv-python-headless`` imports but has no
    ``imshow`` (:func:`check_opencv_gui`).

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

from packaging.version import InvalidVersion, Version

from . import profiles, winproc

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
    """One diagnostic result. ``feature`` (a profile id) drives the readiness rollup and
    ``fix_dists`` the ``--fix`` install.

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
    feature: str | None = None          # the profile id a dependency row belongs to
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
# Limits.                                                                     #
# --------------------------------------------------------------------------- #

MIN_PYTHON = (3, 10)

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


def _local_version(dist: str) -> str | None:
    try:
        return ilmd.version(dist)
    except Exception:
        return None


def spec_name(spec: str) -> str:
    """The distribution name of a pip argument such as ``numpy>=1.25`` or ``av[extra]``."""
    return re.split(r"[\s<>=!~\[;@]", spec, maxsplit=1)[0]


def _version_ok(version: str | None, minimum: str | None) -> bool:
    if not minimum or not version:
        return True
    try:
        return Version(version) >= Version(minimum)
    except InvalidVersion:
        return True                      # an odd local version string: presence is all we know


def _dep_state(pkg, prober, cache):
    info = cache.get(pkg.dist)
    if info is None:
        info = cache[pkg.dist] = prober(pkg.dist, pkg.import_name)
    present = info.present and info.feature_ok
    return info, present, present and _version_ok(info.version, pkg.min_version)


def _pip_arg(pkg) -> str:
    return f"{pkg.dist}>={pkg.min_version}" if pkg.min_version else pkg.dist


def check_dependencies(profile=None, prober=probe_dep, tool_dirs=()) -> list[Check]:
    """One row per package of a preset; the overview gets one readiness row per preset instead,
    so a bare machine is not a wall of 'not installed'. Each distribution is probed once."""
    profile = profile or profiles.ALL
    cache: dict[str, DepInfo] = {}
    if profile.id == profiles.ALL.id:
        return [_preset_row(p, prober, cache, tool_dirs) for p in profiles.PRESETS]
    return [_dep_row(profile, pkg, prober, cache) for pkg in profile.packages]


def _dep_row(profile, pkg, prober, cache) -> Check:
    info, present, ok = _dep_state(pkg, prober, cache)
    dist, ver = pkg.dist, info.version or "?"
    bad = Status.FAIL if pkg.required else Status.WARN
    hint_key, hint_args = None, {}
    fix: tuple[str, ...] = ()
    if ok:
        status = Status.OK
        if info.note:
            detail, dkey = f"{dist} {ver} ({info.note})", "detail.dep_ok_note"
            dargs = {"dist": dist, "version": ver, "note": info.note}
        else:
            detail, dkey, dargs = f"{dist} {ver}", "detail.dep_ok", {"dist": dist, "version": ver}
        hint = None
    elif present:                        # installed but older than the project supports
        status, fix = bad, (_pip_arg(pkg),)
        detail = f"{dist} {ver} (needs >= {pkg.min_version})"
        dkey, dargs = "detail.dep_old", {"dist": dist, "version": ver, "min": pkg.min_version}
        hint = winproc.cmd_text(["pip", "install", "--upgrade", _pip_arg(pkg)])
    else:
        status, fix = bad, (_pip_arg(pkg),)
        detail = info.note or f"{dist} not installed"
        dkey = "detail.dep_note" if info.note else "detail.dep_missing"
        dargs = {"note": info.note} if info.note else {"dist": dist}
        hint = winproc.cmd_text(["pip", "install", _pip_arg(pkg)])
    if fix and dist in profiles.TORCH_FAMILY:   # a plain PyPI wheel can be CPU-only
        hint = f"setup-ready --install --packages {dist}"
        hint_key, hint_args = "hint.torch_family", {"dist": dist}
    return Check(name=f"dep:{profile.id}:{dist}", category="dependencies", status=status,
                 detail=detail, hint=hint, feature=profile.id, fix_dists=fix,
                 detail_key=dkey, detail_args=dargs, hint_key=hint_key, hint_args=hint_args)


def _preset_row(preset, prober, cache, tool_dirs) -> Check:
    required = [pkg for pkg in preset.packages if pkg.required]
    missing = [pkg for pkg in required if not _dep_state(pkg, prober, cache)[2]]
    tools = [t for t in preset.tools if not find_tool(t, tool_dirs)]
    total, have = len(required), len(required) - len(missing)
    names = ", ".join([pkg.dist for pkg in missing] + [f"{t} (command)" for t in tools])
    if not names:
        return Check(f"profile:{preset.id}", "dependencies", Status.OK,
                     f"ready ({total}/{total} packages)", feature=preset.id,
                     detail_key="detail.profile_ready", detail_args={"n": total})
    # INFO, not WARN: an unused preset is not a problem with this machine. The missing packages
    # ride along as fix_dists for the row's 'set up' action; fix-all ignores INFO rows.
    return Check(f"profile:{preset.id}", "dependencies", Status.INFO,
                 f"{have}/{total} packages - missing: {names}",
                 hint=f"setup-ready --profile {preset.id} --fix", feature=preset.id,
                 fix_dists=tuple(_pip_arg(pkg) for pkg in missing),
                 detail_key="detail.profile_missing",
                 detail_args={"have": have, "total": total, "missing": names},
                 hint_key="hint.profile_setup", hint_args={"id": preset.id})


# Install commands for the command-line tools a preset needs (from each project's README).
_TOOL_HINTS = {
    "ffmpeg": {"Windows": "choco install ffmpeg  (or: scoop install ffmpeg)",
               "Darwin": "brew install ffmpeg", "Linux": "sudo apt install ffmpeg"},
}


def find_tool(name: str, extra_dirs=(), which=shutil.which) -> str | None:
    """``name`` on PATH, or in ``extra_dirs`` (the target environment's own bin folders: a conda
    env's ffmpeg lives there and is not on the host PATH)."""
    return which(name) or (which(name, path=os.pathsep.join(extra_dirs)) if extra_dirs else None)


def check_tools(profile, tool_dirs=(), which=shutil.which, system=None) -> list[Check]:
    out = []
    for tool in profile.tools:
        path = find_tool(tool, tool_dirs, which)
        if path:
            out.append(Check(f"tool:{tool}", "dependencies", Status.OK, f"{tool} found: {path}",
                             detail_key="detail.tool_ok", detail_args={"tool": tool, "path": path}))
            continue
        hint = _TOOL_HINTS.get(tool, {}).get(system or platform.system(),
                                             f"install {tool} and put it on PATH")
        out.append(Check(f"tool:{tool}", "dependencies", Status.FAIL, f"{tool} not found on PATH",
                         hint=hint, detail_key="detail.tool_missing", detail_args={"tool": tool}))
    return out


def tool_dirs_for(python_exe: str | None) -> tuple[str, ...]:
    """Folders of an environment that may hold its own executables (venv/conda, any OS)."""
    if not python_exe:
        return ()
    base = os.path.dirname(python_exe)
    return (base, os.path.join(base, "Scripts"), os.path.join(base, "Library", "bin"),
            os.path.join(base, "bin"))


def check_python_floor(profile, python_version=None) -> Check | None:
    """WARN when the target Python is older than what the profile's project supports."""
    floor = profile.min_python
    v = tuple((python_version or sys.version_info)[:2])
    if floor is None or v >= floor:
        return None
    want, cur = f"{floor[0]}.{floor[1]}", f"{v[0]}.{v[1]}"
    return Check("python_floor", "system", Status.WARN,
                 f"this project needs Python >= {want} (target is {cur})",
                 hint=f"create an environment with Python {want} or newer",
                 detail_key="detail.python_floor", detail_args={"ver": want, "cur": cur},
                 hint_key="hint.python_floor", hint_args={"ver": want})


def check_requirements(path, version_of=_local_version, marker_env=None) -> list[Check]:
    """A summary row plus one row per requirement of the project at ``path`` that applies to
    the target (markers evaluated against ``marker_env``)."""
    from . import requirements as reqmod
    try:
        loaded = reqmod.load(path)
    except reqmod.RequirementsError as e:
        return [Check("requirements", "dependencies", Status.FAIL, str(e),
                      hint="choose a folder with requirements.txt or pyproject.toml",
                      detail_key="detail.req_error", detail_args={"msg": str(e)},
                      hint_key="hint.req_error")]
    results = reqmod.evaluate(loaded, version_of, marker_env)
    detail = f"{len(results)} requirements from {loaded.source}"
    if loaded.skipped:
        detail += f"; {len(loaded.skipped)} not checked (editable / URL / path)"
    # A project that sets its own package index or hashes is installed only as a whole: a
    # per-package install from the default index could fetch a same-named public package
    # (dependency confusion) or drop the hash pins. No one-click fix for its rows, then.
    file_cmd = loaded.whole_cmd
    whole = file_cmd is not None
    rows = [Check("requirements", "dependencies", Status.INFO, detail,
                  hint=f"the project sets its own package index, constraints or hashes - "
                       f"install it whole: {file_cmd}"
                  if whole else None,
                  detail_key="detail.req_summary_skipped" if loaded.skipped
                  else "detail.req_summary",
                  detail_args={"n": len(results), "src": loaded.source,
                               "skipped": len(loaded.skipped)},
                  hint_key="hint.req_whole_file" if whole else None,
                  hint_args={"cmd": file_cmd} if whole else {})]
    for r in results:
        name, spec = r.requirement.name, reqmod.pip_spec(r.requirement)
        if r.ok:
            rows.append(Check(f"req:{name}", "dependencies", Status.OK, f"{name} {r.installed}",
                              feature=profiles.PROJECT.id, detail_key="detail.dep_ok",
                              detail_args={"dist": name, "version": r.installed}))
            continue
        if r.installed:
            detail, dkey = f"{name} {r.installed} (needs {r.requirement.specifier})", "detail.req_mismatch"
            dargs = {"dist": name, "version": r.installed, "spec": str(r.requirement.specifier)}
        else:
            detail, dkey, dargs = f"{name} not installed", "detail.dep_missing", {"dist": name}
        rows.append(Check(f"req:{name}", "dependencies", Status.FAIL, detail,
                          hint=file_cmd or winproc.cmd_text(["pip", "install", spec]),
                          feature=profiles.PROJECT.id,
                          fix_dists=() if whole else (spec,), detail_key=dkey, detail_args=dargs))
    return rows

# --------------------------------------------------------------------------- #
# System checks.                                                              #
# --------------------------------------------------------------------------- #

def check_pip(version_of=None) -> Check:
    """pip in the install target: every install runs ``python -m pip``, and a venv made by uv
    (or with ``--without-pip``) has none. The stdlib ``ensurepip`` adds it."""
    v = (version_of or _local_version)("pip")
    if v:
        return Check("pip", "system", Status.OK, f"pip {v}",
                     detail_key="detail.pip_ok", detail_args={"ver": v})
    return Check("pip", "system", Status.WARN, "pip is not installed in this environment",
                 hint="python -m ensurepip --upgrade",
                 detail_key="detail.pip_missing", hint_key="hint.pip_missing")


def check_python_version(version_info=None) -> Check:
    v = tuple((version_info or sys.version_info)[:3])
    ok = v[:2] >= MIN_PYTHON
    return Check(
        name="python_version", category="system",
        status=Status.OK if ok else Status.FAIL,
        detail=f"Python {v[0]}.{v[1]}.{v[2]}",
        hint=None if ok else f"Python >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]} is required",
        detail_key="detail.python_version",
        detail_args={"ver": f"{v[0]}.{v[1]}.{v[2]}"},
        hint_key=None if ok else "hint.need_python",
        hint_args={"ver": f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}"})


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
        "    print('SRORT_MISSING' if e.name == 'onnxruntime' else "
        "'SRORT_ERR:ModuleNotFoundError: ' + str(e))\n"
        "except Exception as e:\n"
        "    print('SRORT_ERR:' + type(e).__name__ + ': ' + str(e))\n"
        "else:\n"
        "    print('SRORT_OK:' + ','.join(ort.get_available_providers()))\n")
    try:
        out = subprocess.run(winproc.python_c(python_exe, script), capture_output=True, text=True, timeout=30,
                             env=winproc.child_env(), **winproc.no_window_kwargs())
    except Exception as e:
        return ("unknown", f"{type(e).__name__}: {e}")
    for line in out.stdout.splitlines():
        if line.startswith("SRORT_MISSING"):
            return ("missing", None)
        if line.startswith("SRORT_ERR:"):
            return ("broken", line[len("SRORT_ERR:"):])
        if line.startswith("SRORT_OK:"):
            return ("ok", [p for p in line[len("SRORT_OK:"):].split(",") if p])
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
        present = {d: probe_dep(d, d).present for d in deps}   # dist == import name here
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
                     hint="pip install opencv-python",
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


def check_serial(active=False, port=None, baud=115200,
                 prober=probe_dep, lister=None, opener=None) -> list[Check]:
    info = prober("pyserial", "serial")
    if not (info.present and info.feature_ok):
        return [Check("serial", "devices", Status.WARN,
                      "pyserial not installed - cannot enumerate ports",
                      hint="pip install pyserial",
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
                            "candidate ports: " + "; ".join(ports),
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
                            "opening a port may reset a microcontroller board)",
                            detail_key="detail.serial_no_port"))
        return checks
    open_port = opener or _open_serial
    try:
        kind, msg = open_port(port, baud)
    except Exception as e:
        checks.append(Check("serial_probe", "devices", Status.WARN,
                            f"probe error on {port}: {e}",
                            detail_key="detail.serial_probe_error",
                            detail_args={"port": port, "err": str(e)}))
        return checks
    status = Status.OK if kind == "ok" else Status.WARN
    hint = {"busy": f"{port} is held by another program - close it and retry",
            "absent": f"no such port {port}",
            "silent": f"{port} opens but sends no data - check the baud rate and that the "
                      "device is powered"}.get(kind)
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


def _open_serial(port, baud):  # pragma: no cover - real hardware path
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
        lines = 0
        while time.perf_counter() < deadline:
            if ser.in_waiting and ser.readline().decode("ascii", "ignore").strip():
                lines += 1
            time.sleep(0.005)
        if lines:
            return ("ok", f"streaming ~{lines} lines in 0.5s")
        return ("silent", "opened but no data in 0.5s")
    finally:
        ser.close()


def check_videowriter(prober=probe_dep, writer=None) -> Check:
    """Hardware-free: confirm the opencv build can actually encode the mp4v video a
    recording writes. A minimal/headless build opens the writer, silently no-ops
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
        vw = cv2.VideoWriter(path, cv2.VideoWriter.fourcc(*"mp4v"), 30.0, (64, 64))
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

def check_out_writable(root=".", out_root=".") -> Check:
    """Can the workspace (by default the project folder itself) be written? A folder that does not
    exist yet is judged by its nearest existing ancestor, so the scan itself never creates it (a
    health check makes no changes)."""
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
                     hint="run from a project folder you can write to",
                     detail_key="detail.out_not_writable",
                     detail_args={"path": str(path), "err": str(e)},
                     hint_key="hint.choose_writable")
    if probe_dir == path:
        return Check("out_writable", "workspace", Status.OK, f"writable: {path}",
                     detail_key="detail.out_writable", detail_args={"path": str(path)})
    return Check("out_writable", "workspace", Status.OK,
                 f"writable (created on first run): {path}",
                 detail_key="detail.out_creatable", detail_args={"path": str(path)})


def check_disk_headroom(root=".", out_root=".", min_gb=LOW_DISK_GB, usage=None) -> Check:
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


# --------------------------------------------------------------------------- #
# Orchestration.                                                              #
# --------------------------------------------------------------------------- #

def find_project_root(start=".") -> str:
    """Nearest ancestor holding a pyproject.toml, so workspace checks resolve to the project -
    not wherever the console script was invoked."""
    p = Path(start).resolve()
    for cand in (p, *p.parents):
        if (cand / "pyproject.toml").exists():
            return str(cand)
    return str(p)


def run_health(root=None, active_probe=False, camera=0, port=None,
               only: set[str] | None = None, prober=probe_dep, dep_prober=None,
               python_version=None, abi_check=True, opencv_dist_lister=None,
               include_environment=False, profile=None, requirements=None,
               version_of=None, marker_env=None, tool_dirs=()) -> HealthReport:
    """Assemble every non-torch check for ``profile`` (default: the overview) into a report.
    ``doctor`` adds the gpu/torch section on top. Categories are the profile's, narrowed by
    ``only``. ``requirements`` (a path) checks that project's declared requirements instead of
    the profile's packages. ``root=None`` auto-detects the project root.

    Delegation (frozen binary / ``--python``): ``dep_prober`` / ``version_of`` / ``marker_env``
    source the dependency checks from an *external* interpreter, ``python_version`` is its
    version and ``tool_dirs`` its own bin folders. Device and workspace checks always run
    natively (bundled libraries / real hardware). ``abi_check`` runs the live numpy-ABI import
    check; disable it when delegating (the remote probe already surfaces an ABI break)."""
    if root is None:
        root = find_project_root()
    profile = profile or profiles.ALL
    dep_prober = dep_prober or prober
    report = HealthReport()

    def want(cat):
        return cat in profile.categories and (only is None or cat in only)

    if want("system"):
        report.add(check_python_version(python_version))
        report.add(check_pip(version_of))
        # The environment check describes the RUNNING interpreter, so it is only valid when the
        # running interpreter is the install target (local path). It is opt-in so the delegated
        # (--python / frozen) report - whose system section is about the EXTERNAL target - does
        # not gain a spurious WARN describing the host/bundle.
        if include_environment:
            report.add(check_environment())
        floor = check_python_floor(profile, python_version)
        if floor is not None:
            report.add(floor)
        report.add(check_stdout_encoding())
    if want("dependencies"):
        if requirements:
            report.extend(check_requirements(requirements, version_of or _local_version,
                                             marker_env))
        else:
            report.extend(check_dependencies(profile, dep_prober, tool_dirs))
            if profile.id != profiles.ALL.id:    # the overview folds tools into its rows
                report.extend(check_tools(profile, tool_dirs))
        if abi_check:
            report.add(check_numpy_abi())
        if profile.id == profiles.ALL.id or any(p.dist == "opencv-python"
                                                for p in profile.packages):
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
        report.add(check_out_writable(root))
        report.add(check_disk_headroom(root))
    return report


CATEGORIES = profiles.CATEGORIES


def missing_fix_dists(report: HealthReport) -> list[str]:
    """The pip arguments ``--fix`` would install: every fix_dists entry of a WARN/FAIL check,
    de-duplicated in order. INFO rows (an unused preset in the overview) are never included."""
    out: list[str] = []
    for c in report.checks:
        if c.status in (Status.WARN, Status.FAIL):
            out += [d for d in c.fix_dists if d not in out]
    return out


def pip_fix_plan(report: HealthReport) -> tuple[list[str], list[str]]:
    """(pip_installable, torch_family) for a generic "install what is missing" fix. torch and its
    sibling wheels are never part of a plain pip install: the right wheel depends on the GPU, so
    they go to the torch provisioner (``--install`` / the torch remedy). Shared by the CLI --fix
    and the GUI."""
    wanted = missing_fix_dists(report)
    torch = [d for d in wanted if spec_name(d) in profiles.TORCH_FAMILY]
    return [d for d in wanted if d not in torch], torch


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
                "detail": c.detail, "hint": c.hint, "feature": c.feature,
                "fix_dists": list(c.fix_dists),
                "detail_key": c.detail_key, "detail_args": _json_args(c.detail_args),
                "hint_key": c.hint_key, "hint_args": _json_args(c.hint_args)}
    return {
        "checks": [one(c) for c in report.checks],
        "profiles": {f: s.value for f, s, _ in report.feature_rollup()},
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
            fix_dists=tuple(c.get("fix_dists") or ()),
            detail_key=c.get("detail_key"), detail_args=dict(c.get("detail_args") or {}),
            hint_key=c.get("hint_key"), hint_args=dict(c.get("hint_args") or {})))
    return report
