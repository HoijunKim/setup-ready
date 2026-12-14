"""Probe an *external* Python interpreter for ML-workload readiness.

A PyInstaller-frozen ``setup-ready`` embeds its own Python and libraries, so its
local imports describe the *bundle*, not the machine. The dependency / torch checks are
really about the interpreter that would run the user's ML code, which is external to the
binary. This module finds such an interpreter and probes it in a
subprocess, returning data shaped for :mod:`setup_ready.health` and
:func:`setup_ready.doctor.torch_checks` so those checks work unchanged against the target.

Host / device checks (OS, GPU driver, webcam, serial, disk) stay native in the binary and
do not use this module.

Everything here is injectable (``runner`` / ``which`` / ``prober``) so it is unit-tested
with canned output and no real subprocess or interpreter.
"""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys

from . import profiles, winproc
from .health import DepInfo

# Extract an interpreter path (which may contain spaces, e.g. "C:\Program Files\...") from
# a `py -0p` launcher line - splitting on whitespace corrupts such paths.
_PYPATH_RE = re.compile(r'([A-Za-z]:\\[^\r\n]*?python(?:w)?\.exe|\\\\[^\r\n]*?python(?:w)?\.exe)',
                        re.IGNORECASE)

MIN_PYTHON = (3, 10)


def probe_dists(extra=()) -> list[tuple[str, str | None]]:
    """(distribution, import name) for every preset package, then ``extra`` distribution names
    (a project's requirements: no import name, judged by installed metadata only). The child
    probe script is generated from this, so the two cannot drift."""
    dists: list[tuple[str, str | None]] = list(profiles.probe_packages())
    known = {d for d, _ in dists}
    dists += [(d, None) for d in extra if d not in known]
    return dists


_MARKER = "SETUP_READY_PROBE:"

# Self-contained script run INSIDE the target interpreter (which does not have setup-ready
# installed). Mirrors health.probe_dep + doctor.detect_torch, emitting one JSON line.
_PROBE_TEMPLATE = r'''
import importlib, importlib.util, json, sys
try:
    import importlib.metadata as _md
except Exception:
    _md = None

DISTS = __DISTS__

def ver(dist):
    try:
        return _md.version(dist) if _md else None
    except Exception:
        return None

def dep(dist, imp):
    if imp is None:                    # a requirement: installed metadata is the whole answer
        v = ver(dist)
        return {"present": v is not None, "version": v, "feature_ok": True, "note": ""}
    try:
        present = importlib.util.find_spec(imp) is not None
    except Exception:
        present = False
    feature_ok, note = True, ""
    if present and imp in ("serial", "cv2"):
        try:
            mod = importlib.import_module(imp)
        except Exception as e:
            return {"present": False, "version": ver(dist), "feature_ok": False,
                    "note": "import failed: %s" % e}
        if imp == "serial":
            try:
                hp = importlib.util.find_spec("serial.tools.list_ports") is not None
            except Exception:
                hp = False
            feature_ok = bool(hasattr(mod, "Serial") and hp)
            if not feature_ok:
                note = "module 'serial' is not pyserial"
        elif imp == "cv2" and "imshow" not in dir(mod):
            note = "headless build - no cv2.imshow"
    return {"present": present, "version": ver(dist), "feature_ok": feature_ok, "note": note}

def torch_state():
    try:
        present = importlib.util.find_spec("torch") is not None
    except Exception:
        present = False
    if not present:
        return {"installed": False}
    try:
        import torch
    except Exception as e:
        return {"installed": True, "import_error": str(e)}
    o = {"installed": True, "version": getattr(torch, "__version__", None),
         "version_cuda": getattr(getattr(torch, "version", None), "cuda", None),
         "cuda_available": False, "device_name": None, "mps_available": False}
    try:
        o["cuda_available"] = bool(torch.cuda.is_available())
        if o["cuda_available"]:
            o["device_name"] = torch.cuda.get_device_name(0)
    except Exception as e:
        o["cuda_error"] = str(e)
    try:
        o["mps_available"] = bool(torch.backends.mps.is_available())
    except Exception:
        pass
    return o

def numpy_abi():
    try:
        import numpy
        major = int(str(numpy.__version__).split(".")[0])
    except Exception:
        return {"numpy_major": None, "broken": [], "tested": []}
    broken, tested = [], []
    if major >= 2:
        for name in ("scipy", "mediapipe"):  # numpy-linked; torch is covered by torch_state
            try:
                if importlib.util.find_spec(name) is not None:
                    tested.append(name)
                    importlib.import_module(name)
            except Exception as e:
                broken.append(name + ": " + (str(e).splitlines() or [""])[0][:80])
    return {"numpy_major": major, "broken": broken, "tested": tested}

def markers():
    # PEP 508 environment of THIS interpreter (what packaging.markers.default_environment builds)
    try:
        import os, platform
        impl = sys.implementation
        iv = "%d.%d.%d" % impl.version[:3]
        return {"implementation_name": impl.name, "implementation_version": iv,
                "os_name": os.name, "platform_machine": platform.machine(),
                "platform_release": platform.release(), "platform_system": platform.system(),
                "platform_version": platform.version(),
                "python_full_version": platform.python_version(),
                "platform_python_implementation": platform.python_implementation(),
                "python_version": ".".join(platform.python_version_tuple()[:2]),
                "sys_platform": sys.platform}
    except Exception:
        return {}

r = {"ok": True, "version": list(sys.version_info[:3]), "executable": sys.executable,
     "dists": {d: dep(d, i) for d, i in DISTS}, "torch": torch_state(),
     "numpy_abi": numpy_abi(), "markers": markers()}
# leading newline so a target that printed a partial (non-newline-terminated) line at
# startup cannot fuse onto the marker line
sys.stdout.write("\nSETUP_READY_PROBE:" + json.dumps(r) + "\n")
'''


def probe_src(extra=()) -> str:
    """The child probe script for the preset packages plus ``extra`` distribution names."""
    return _PROBE_TEMPLATE.replace("__DISTS__", repr(probe_dists(extra)))


PROBE_SRC = probe_src()


def child_env() -> dict:
    """Environment for a spawned interpreter / pip. A PyInstaller onefile binary prepends
    its extraction dir (_MEIPASS, full of bundled .so/.dylib) to LD_LIBRARY_PATH /
    DYLD_LIBRARY_PATH and saves the original as ``*_ORIG``. A child that inherits the
    polluted path can dlopen the bundle's mismatched libs (libssl/libstdc++/...) and die at
    import, so restore the originals (or drop the var if it was bundle-only)."""
    env = dict(os.environ)
    if getattr(sys, "frozen", False):
        # PyInstaller only sets/backs up the per-platform loader-path var; it never touches
        # LD_PRELOAD / DYLD_INSERT_LIBRARIES, so those are always user-set - leave them.
        for var in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
            orig = env.get(var + "_ORIG")
            if orig is not None:
                env[var] = orig                 # restore what PyInstaller saved
            elif var in env:
                env.pop(var, None)              # bundle-only (no _ORIG) -> unset it
    return env


def _default_runner(cmd: list[str], timeout: int) -> tuple[int, str, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           env=child_env(), **winproc.no_window_kwargs())
        return p.returncode, p.stdout or "", p.stderr or ""
    except (OSError, subprocess.SubprocessError):
        return 127, "", "runner error"


def _self_frozen_exe() -> str | None:
    return sys.executable if getattr(sys, "frozen", False) else None


def find_target_pythons(runner=_default_runner, which=shutil.which, system=None,
                        self_exe="__auto__") -> list[str]:
    """Candidate external interpreters, best first, excluding the frozen binary itself."""
    system = system or platform.system()
    if self_exe == "__auto__":
        self_exe = _self_frozen_exe()
    cands: list[str] = []
    if system == "Windows":
        try:
            rc, out, _ = runner(["py", "-0p"], 10)   # Python launcher: list install paths
            if rc == 0:
                for line in out.splitlines():
                    m = _PYPATH_RE.search(line)     # path may contain spaces
                    if m:
                        cands.append(m.group(1).rstrip())
        except Exception:
            pass
        for name in ("python", "python3"):
            p = which(name)
            if p:
                cands.append(p)
    else:
        for name in ("python3", "python"):
            p = which(name)
            if p:
                cands.append(p)

    seen, out_list = set(), []
    self_rp = _realpath(self_exe) if self_exe else None
    for c in cands:
        rp = _realpath(c)
        if rp in seen or (self_rp and rp == self_rp):
            continue
        seen.add(rp)
        out_list.append(c)
    return out_list


def _realpath(p: str) -> str:
    try:
        return os.path.realpath(p)
    except Exception:
        return p


def probe_python(exe: str, runner=_default_runner, timeout: int = 20, extra=()) -> dict | None:
    """Run the probe script in ``exe`` (preset packages + ``extra`` distribution names) and
    return the parsed report, or None on any failure."""
    try:
        rc, out, _ = runner(winproc.python_c(exe, probe_src(extra) if extra else PROBE_SRC),
                            timeout)
    except Exception:
        return None
    if rc != 0:
        return None
    for line in (out or "").splitlines():
        if _MARKER in line:                 # tolerate a preamble fused onto the marker line
            try:
                return json.loads(line[line.index(_MARKER) + len(_MARKER):])
            except Exception:
                return None
    return None


def resolve_target_python(explicit: str | None = None, runner=_default_runner,
                          which=shutil.which, system=None, self_exe="__auto__",
                          prober=probe_python, extra=()) -> tuple[str | None, dict | None]:
    """Pick the interpreter the Python-env checks target.

    Explicit ``--python`` wins (returned with its probe, even if old/unprobeable so the
    version check can report it). Otherwise the first auto-detected interpreter that probes
    cleanly and is >= 3.10. ``extra`` adds distribution names to the probe (a project's
    requirements). Returns (exe, probe) or (None, None)."""
    def run(exe):
        return prober(exe, extra=extra) if extra else prober(exe)

    if explicit:
        return explicit, run(explicit)
    for exe in find_target_pythons(runner=runner, which=which, system=system, self_exe=self_exe):
        probe = run(exe)
        if probe and probe.get("ok") and tuple(probe.get("version", [0, 0])[:2]) >= MIN_PYTHON:
            return exe, probe
    return None, None


def prober_from(probe: dict | None):
    """A health-compatible ``prober(dist, import_name)`` sourced from a probe result."""
    dists = (probe or {}).get("dists", {})

    def prober(dist, import_name):
        d = dists.get(dist, {})
        return DepInfo(dist, import_name, present=bool(d.get("present")),
                       version=d.get("version"), feature_ok=bool(d.get("feature_ok", True)),
                       note=d.get("note", ""))
    return prober


def version_of_from(probe: dict | None):
    """A ``version_of(dist)`` for requirement checks, sourced from a probe result."""
    dists = (probe or {}).get("dists", {})

    def version_of(dist):
        d = dists.get(dist) or {}
        return d.get("version") if d.get("present") else None
    return version_of


def markers_from(probe: dict | None) -> dict:
    """The target interpreter's PEP 508 marker environment (empty for an old probe)."""
    return dict((probe or {}).get("markers") or {})


def torch_state_from(probe: dict | None) -> dict:
    """A detect_torch-shaped dict for doctor.torch_checks, from a probe result."""
    return (probe or {}).get("torch", {"installed": False})


def target_version_tuple(probe: dict | None) -> tuple | None:
    v = (probe or {}).get("version")
    return tuple(v) if v else None
