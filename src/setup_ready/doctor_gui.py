"""Desktop GUI (PySide6) for ``setup-ready`` - a view + remediation shell over the engine.

The health checks are not reimplemented: ``doctor.build_local_report()`` returns the same
``HealthReport`` the CLI renders. This module turns it into a multi-pane Qt window, offers
per-check remediation actions (from :mod:`setup_ready.remedies`), and speaks Korean or English
(from :mod:`setup_ready.i18n`).

The pure view-model helpers (STATUS_COLOR / report_rows / feature_badges / verdict_key / ...)
do NOT import PySide6, so they are unit-testable without a display; the Qt classes are defined
only when PySide6 is installed, and ``main()`` degrades cleanly with an install hint otherwise.
"""
from __future__ import annotations

import json
import os
import sys

from . import profiles, winproc
from .health import Status

# --------------------------------------------------------------------------- #
# Pure view-model (no PySide6).                                               #
# --------------------------------------------------------------------------- #

STATUS_COLOR = {
    Status.OK: "#2e7d32",     # green
    Status.WARN: "#f9a825",   # amber
    Status.FAIL: "#c62828",   # red
    Status.INFO: "#607d8b",   # blue-grey
}
STATUS_TAG = {Status.OK: "PASS", Status.WARN: "WARN", Status.FAIL: "FAIL", Status.INFO: "INFO"}
STATUS_SEV = {Status.OK: "pass", Status.WARN: "warn", Status.FAIL: "fail", Status.INFO: "info"}
CATEGORIES = ("system", "dependencies", "gpu/torch", "devices", "workspace")
_VERDICT_KEY = {Status.OK: "verdict.ok", Status.INFO: "verdict.info",
                Status.WARN: "verdict.warn", Status.FAIL: "verdict.fail"}


def report_rows(report):
    """Flat, render-ready rows for the report's checks."""
    return [{"category": c.category, "name": c.name, "status": c.status, "feature": c.feature,
             "detail": c.detail, "hint": c.hint,
             "detail_key": c.detail_key, "detail_args": c.detail_args,
             "hint_key": c.hint_key, "hint_args": c.hint_args}
            for c in report.checks]


def row_detail(row, lang):
    """Localized detail text for a report row: translate via the check's detail_key when present,
    else fall back to the English detail verbatim. Keeps the CLI/JSON detail authoritative while
    a Korean user reads translated status in the GUI rows."""
    key = row.get("detail_key")
    if key:
        return i18n.tr(key, lang, **(row.get("detail_args") or {}))
    return row["detail"]


def row_hint(row, lang):
    """Localized hint text for a report row: translate via the check's hint_key when present, else
    the English hint verbatim (same additive contract as row_detail)."""
    key = row.get("hint_key")
    if key:
        return i18n.tr(key, lang, **(row.get("hint_args") or {}))
    return row["hint"]


def rows_by_category(report):
    """Rows grouped in display order: {category: [row, ...]}."""
    grouped = {}
    for row in report_rows(report):
        grouped.setdefault(row["category"], []).append(row)
    return {cat: grouped[cat] for cat in CATEGORIES if cat in grouped}


def feature_badges(report):
    """[(feature, Status)] for the readiness row."""
    return [(f, s) for f, s, _ in report.feature_rollup()]


def summary_line(report):
    c = report.counts()
    return (f"{c[Status.OK]} pass, {c[Status.WARN]} warn, {c[Status.FAIL]} fail, "
            f"{c[Status.INFO]} info")


def summary_counts(report):
    """{ok,warn,fail,info} counts for the i18n 'summary' template."""
    c = report.counts()
    return {"ok": c[Status.OK], "warn": c[Status.WARN],
            "fail": c[Status.FAIL], "info": c[Status.INFO]}


def verdict_text(report):
    return {
        Status.OK: "all good", Status.INFO: "all good (informational notes)",
        Status.WARN: "usable, with warnings", Status.FAIL: "not ready - fix the FAILs",
    }[report.worst()]


def verdict_key(report):
    """i18n key for the overall verdict, driven by the worst status."""
    return _VERDICT_KEY[report.worst()]


def missing_dist_names(report):
    """Concrete distributions the Fix button would install (torch is left to CLI --install)."""
    from . import health
    installable, _ = health.missing_fix_dists(report)
    return [d for d in installable if d != "torch"]


def fix_plan(report):
    """(dists_to_install, note). ``dists`` is what the Fix worker will pip-install; ``note``
    is a non-empty message to show INSTEAD when nothing is installable - surfacing deps that
    are blocked (no wheel for this interpreter) or torch (routed to the CLI --install),
    matching the CLI's --fix messaging instead of a bare 'nothing to install'."""
    from . import health
    installable, blocked = health.missing_fix_dists(report)
    dists = [d for d in installable if d != "torch"]
    if dists:
        return dists, ""
    parts = ["Nothing to pip-install here."]
    if blocked:
        parts.append("Blocked (no wheel for this Python):\n  " + "\n  ".join(blocked))
    if "torch" in installable:
        parts.append("torch: use the CLI  python -m setup_ready.doctor --install")
    return [], "\n\n".join(parts)


def _is_micromamba(exe):
    """micromamba's `run` streams natively and rejects conda's --no-capture-output flag."""
    return "micromamba" in os.path.basename(exe or "").lower()


def _terminate_tree(proc):
    """Kill a subprocess AND its descendants. A conda-run wrapper spawns pip as a child; a plain
    terminate() (TerminateProcess on Windows) kills only the wrapper and orphans pip, which then
    keeps mutating the env after the window closes. taskkill /T (Windows) and killpg (POSIX,
    needs start_new_session) take down the whole tree; fall back to terminate() if that fails."""
    import subprocess
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                           **winproc.no_window_kwargs())
        else:
            import signal
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        return
    except Exception:
        pass
    try:
        proc.terminate()
    except Exception:
        pass


def _find_py312():
    """Locate a Python 3.12 interpreter (for the autolabel venv). Returns an argv PREFIX
    (e.g. ``['py','-3.12']`` or ``['/usr/bin/python3.12']``) or None. Pure/no-Qt."""
    import shutil
    import subprocess
    candidates = []
    if os.name == "nt":
        candidates.append(["py", "-3.12"])
    for exe in ("python3.12", "python3.12.exe"):
        found = shutil.which(exe)
        if found:
            candidates.append([found])
    for cand in candidates:
        try:
            out = subprocess.run(
                [*cand, "-c", "import sys;print('%d.%d' % sys.version_info[:2])"],
                capture_output=True, text=True, timeout=15, **winproc.no_window_kwargs())
        except Exception:
            continue
        if out.returncode == 0 and out.stdout.strip() == "3.12":
            return cand
    return None


def _atomic_write_text(path, text):
    """Write text to path atomically: temp file in the SAME dir, fsync, then os.replace (atomic on
    the same filesystem). A crash/full-disk mid-write never truncates a pre-existing env file.
    newline="" keeps ``\\n`` as LF (no Windows CRLF translation), so the only content change vs
    ``text`` is a possible trailing newline."""
    import tempfile
    d = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text if text.endswith("\n") else text + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)                 # on Windows this can raise if target is open
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _rmtree_venv(target):
    """shutil.rmtree(target) with a Windows-safe read-only handler (chmod +w then retry). Collects
    per-path failures instead of raising. Returns (ok, detail). NEVER call on a conda prefix."""
    import shutil
    import stat
    failures = []

    def onerror(func, path, excinfo):
        exc = excinfo[1]
        if isinstance(exc, PermissionError):
            try:
                os.chmod(path, stat.S_IWRITE)
                func(path)
                return
            except Exception as e2:          # a locked python.exe (active shell) lands here
                failures.append((path, e2))
                return
        failures.append((path, exc))

    shutil.rmtree(target, onerror=onerror)
    if failures:
        return (False, "; ".join("{}: {}".format(p, e) for p, e in failures[:5]))
    return (True, "")


# --------------------------------------------------------------------------- #
# Qt (defined only when PySide6 is available).                                #
# --------------------------------------------------------------------------- #

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    _HAVE_QT = True
except ImportError:  # pragma: no cover - exercised only where PySide6 is absent
    _HAVE_QT = False


if _HAVE_QT:

    from . import envtype, i18n, packages, remedies

    ROLE_TARGET = QtCore.Qt.UserRole + 1   # parallel role: structured TargetEnv (default role stays the py string)

    class CheckWorker(QtCore.QThread):
        """Run the (slow: nvidia-smi + device probes) health checks off the UI thread."""
        done = QtCore.Signal(object)     # HealthReport
        failed = QtCore.Signal(str)

        def __init__(self, probe=False, target_python=None):
            super().__init__()
            self.probe = probe
            self.target_python = target_python     # the interpreter to scan (None -> auto/local)

        def run(self):
            try:
                from . import doctor
                # build_report (NOT build_local_report): when the GUI ships as a frozen binary,
                # sys.executable IS the app, so probing it delegates to an external interpreter
                # instead of exec-ing itself - otherwise check_accelerators/torch relaunch the GUI
                # in an infinite window loop. `target_python` is the top-bar env pick, so the frozen
                # app scans the interpreter the user chose (its .venv, a conda env, ...) rather than
                # an arbitrary auto-resolved one.
                self.done.emit(doctor.build_report(probe=self.probe, python=self.target_python))
            except Exception as e:       # never let a worker error crash the app
                self.failed.emit(f"{type(e).__name__}: {e}")

    class _SubprocessWorker(QtCore.QThread):
        """Shared streaming-subprocess machinery for the remedy and self-test workers: stream a
        command's output line-by-line, cancel the whole process tree on window close, and keep a
        captured copy of the output. A ``runner`` may be injected for tests (it receives the argv
        and a per-line callback and returns an exit code) so the path needs no real process."""
        line = QtCore.Signal(str)

        def __init__(self, runner=None):
            super().__init__()
            self._runner = runner
            self._proc = None
            self._cancelled = False
            self._captured = []          # every streamed line, for result parsing

        def cancel(self):
            """Stop the current subprocess (and its children) so run() returns promptly. Used on
            window close - a plain terminate() would leave a `conda run` wrapper's pip grandchild
            orphaned, still mutating the env after the app exits."""
            self._cancelled = True
            p = self._proc
            if p is not None:
                _terminate_tree(p)

        def _emit(self, s):
            self._captured.append(s)
            self.line.emit(s)

        def _stream(self, cmd):
            if self._runner is not None:                 # test seam
                return self._runner(cmd, self._emit)
            import subprocess
            self._emit("$ " + " ".join(cmd))
            rc = 1
            # start a new process group/session so cancel() can kill the whole tree (a
            # conda-run wrapper spawns pip as a child that must die with it).
            popen_kw = {}
            if os.name == "nt":
                # new process group (tree-kill on cancel) + no console window (no flash from the
                # windowed GUI when pip/conda runs).
                popen_kw["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP
                                             | winproc.CREATE_NO_WINDOW)
            else:
                popen_kw["start_new_session"] = True
            try:
                # utf-8/replace: installer output on a legacy codepage (cp949) must not raise a
                # decode error mid-stream (which would drop output + falsely report failure).
                self._proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace", **popen_kw)
                for ln in self._proc.stdout:
                    if self._cancelled:
                        break
                    self._emit(ln.rstrip())
                rc = self._proc.wait()
            except Exception as e:
                self._emit(f"error: {e}")
                if self._proc is not None:
                    try:
                        rc = self._proc.wait()           # always reap the child, even on error
                    except Exception:
                        pass
            finally:
                self._proc = None
            return rc

    class RemedyWorker(_SubprocessWorker):
        """Run a subprocess-based remedy (pip / torch / winget / venv / conda), streaming output."""
        finished_rc = QtCore.Signal(int)

        def __init__(self, remedy, runner=None, lang="en"):
            super().__init__(runner)
            self.remedy = remedy
            self.lang = lang         # snapshot: lang actions are disabled while a remedy runs, so it
                                     # cannot change mid-op; i18n.tr is pure, safe to call off-thread

        def _run_venv_label(self):
            py312 = _find_py312()
            if not py312:
                self.line.emit(i18n.tr("remedy.no_py312_action", self.lang))
                return 1
            if self._cancelled:
                return 1
            rc = self._stream([*py312, "-m", "venv", remedies.LABEL_VENV_DIR])
            if rc != 0 or self._cancelled:
                return rc or 1
            vpy = os.path.join(remedies.LABEL_VENV_DIR,
                               "Scripts" if os.name == "nt" else "bin",
                               "python.exe" if os.name == "nt" else "python")
            rc = self._stream([vpy, "-m", "pip", "install", "--upgrade", *remedies.LABEL_STACK])
            if rc == 0:
                self.line.emit(i18n.tr("remedy.venv_ready", self.lang,
                                       dir=remedies.LABEL_VENV_DIR, py=vpy))
            return rc

        def _run_conda_label(self):
            env_name = remedies.LABEL_CONDA_ENV
            conda = self.remedy.conda_exe or "conda"     # full path when conda is off-PATH
            # Include pip explicitly: on conda-forge/Miniforge the python package has no pip
            # dependency, so a bare `python=3.12` env would have no pip. The create is
            # best-effort - an already-existing env makes it fail harmlessly and the install
            # below still runs into that env, so the remedy is safely re-runnable. Success is
            # judged by the install rc, and `python -m pip` targets the new env's own pip.
            self._stream([conda, "create", "-y", "-n", env_name, "python=3.12", "pip"])
            if self._cancelled:
                return 1
            # conda/mamba `run` captures output (so pass --no-capture-output to stream it), but
            # micromamba's `run` streams natively and REJECTS that flag - omit it there.
            run = [conda, "run"]
            if not _is_micromamba(conda):
                run.append("--no-capture-output")
            run += ["-n", env_name, "python", "-m", "pip", "install", "--upgrade",
                    *remedies.LABEL_STACK]
            rc = self._stream(run)
            if rc == 0:
                self.line.emit(i18n.tr("remedy.conda_ready", self.lang, env=env_name))
            return rc

        def run(self):
            rc = 1
            try:
                if self.remedy.kind == remedies.VENV_LABEL:
                    rc = self._run_venv_label()
                elif self.remedy.kind == remedies.CONDA_ENV:
                    rc = self._run_conda_label()
                elif self.remedy.kind == remedies.TORCH:
                    rc = self._run_torch()
                else:
                    rc = self._stream(list(self.remedy.argv or []))
            except Exception as e:                       # never crash the app from a worker
                self.line.emit(f"error: {e}")
            self.finished_rc.emit(rc)

        def _run_torch(self):
            """Install torch into the target interpreter with the GPU-appropriate wheel index. The
            provisioner logic (doctor.detect -> recommended wheel) runs HERE, where setup-ready is
            available, and pip installs into the target - so the target env does NOT need setup-ready."""
            from . import doctor
            cmd = list(self.remedy.argv or [])           # [target_py, -m, pip, install, --upgrade, torch]
            if not cmd:
                return 1
            state = doctor.detect()                      # host GPU/driver -> recommended wheel index
            url = (state.get("recommended") or {}).get("index_url")
            if url and "--index-url" not in cmd:
                cmd += ["--index-url", url]              # e.g. the CUDA 12.x wheel channel
            return self._stream(cmd)

    class TestWorker(_SubprocessWorker):
        """Run a functional self-test (real GPU/CPU/camera/autolabel workload) and report the
        parsed pass/fail result. The workload prints a KLTEST marker that selftest.parse_result
        turns into (ok, detail)."""
        result = QtCore.Signal(object)                   # (test_id, ok_or_none, detail)

        def __init__(self, test, runner=None):
            super().__init__(runner)
            self.test = test

        def run(self):
            from . import selftest
            try:
                self._stream(list(self.test.argv))
                ok, detail = selftest.parse_result("\n".join(self._captured))
            except Exception as e:                       # never crash the app from a worker
                ok, detail = False, f"{type(e).__name__}: {e}"
            self.result.emit((self.test.id, ok, detail))

    class PkgWorker(_SubprocessWorker):
        """Run a pip operation (list / install / uninstall), streaming output; emit
        (kind, rc, captured_text)."""
        done = QtCore.Signal(object)

        def __init__(self, kind, argv, runner=None):
            super().__init__(runner)
            self.kind = kind
            self.argv = argv

        def run(self):
            self._captured = []
            rc = 1
            try:
                rc = self._stream(list(self.argv))
            except Exception as e:                       # never crash the app from a worker
                self.line.emit(f"error: {e}")
            self.done.emit((self.kind, rc, "\n".join(self._captured)))

    class FetchWorker(QtCore.QThread):
        """GET a URL off the UI thread (the PyPI JSON API); emit (ok, text). The fetcher seam lets
        tests supply the body without a network call."""
        done = QtCore.Signal(object)

        def __init__(self, url, fetcher=None):
            super().__init__()
            self.url = url
            self._fetcher = fetcher

        def run(self):
            ok, text = False, ""
            try:
                if self._fetcher is not None:
                    text = self._fetcher(self.url)
                else:
                    import urllib.request
                    with urllib.request.urlopen(self.url, timeout=8) as r:   # noqa: S310 (https)
                        text = r.read().decode("utf-8", "replace")
                ok = True
            except Exception as e:                       # network/parse errors -> reported, no crash
                text = str(e)
            self.done.emit((ok, text))

    class _FsWorker(QtCore.QThread):
        """Off-thread venv delete (shutil.rmtree). Modeled on FetchWorker: a bare QThread (NOT
        _SubprocessWorker) with a done signal and no _stream. UNCANCELLABLE by design (rmtree cannot
        be safely interrupted) so it has NO cancel() - closeEvent's `if hasattr(w,'cancel')` skips
        cancel and just wait()s. Only ever handed a target that passed can_delete_venv."""
        done = QtCore.Signal(object)         # (ok, detail)

        def __init__(self, target, deleter=None):
            super().__init__()
            self.target = target
            self._deleter = deleter          # test seam: (target) -> (ok, detail)

        def run(self):
            try:
                ok, detail = (self._deleter(self.target) if self._deleter is not None
                              else _rmtree_venv(self.target))
            except Exception as e:           # a QThread that raises can qFatal the process
                ok, detail = False, "{}: {}".format(type(e).__name__, e)
            self.done.emit((ok, detail))

    class _EnvScanWorker(QtCore.QThread):
        """Off-thread `conda env list --json` enumeration. list_registered_conda_envs runs a
        subprocess that can block ~5s on a slow/mounted conda, which would freeze the dialog if
        done on __init__ / every reopen. A bare QThread modeled on _FsWorker (no cancel; a QThread
        that raises can qFatal the process, so it swallows and emits [])."""
        result = QtCore.Signal(list)         # list[str] of conda env prefixes

        def __init__(self, lister):
            super().__init__()
            self._lister = lister            # 0-arg callable -> iterable of prefixes

        def run(self):
            try:
                prefixes = list(self._lister())
            except Exception:
                prefixes = []
            self.result.emit(prefixes)

    class _WorkerDialogMixin:
        """Shared worker/lock plumbing for the dialogs that drive a PkgWorker (PackagesDialog and
        EnvironmentsDialog). Holds the load-bearing pieces so single-flight and the cross-window
        lock CANNOT drift between the two dialogs: _t/_tr/retranslate, _default_env_lister,
        _populate_envs, _chan_list, the _lock_blocked() single-flight + cross-window hook, _start,
        _set_busy, set_external_busy, _on_cancel, _log, reject, closeEvent. Each dialog supplies its
        own __init__ (state), _build (widgets), _enable_controls (widget set), _run (op-specific
        status) and _on_done (op routing). Mixed in BEFORE QDialog so its methods win in the MRO; it
        defines no __init__, so super().__init__(parent) in each dialog still reaches QDialog."""

        def _t(self, key, **fmt):
            return i18n.tr(key, self.lang, **fmt)

        def _tr(self, setter, key, suffix=""):
            """Register a widget's text setter for live retranslation, and apply it now."""
            def apply():
                setter(self._t(key) + suffix)
            self._i18n.append(apply)
            apply()

        def retranslate(self, lang):
            self.lang = lang
            for apply in self._i18n:
                apply()

        def select_python(self, py):
            """Select the combo item whose target python matches `py` (the DEFAULT-role contract), so
            the main window's env picker can drive this dialog's target. No-op if not present."""
            if py:
                # remember it: an async conda-env scan may merge the wanted env in AFTER this runs,
                # so _on_env_scan re-applies _wanted_py once the full list is present.
                self._wanted_py = py
            if not py:
                return
            for i in range(self.env_combo.count()):
                if self.env_combo.itemData(i) == py:
                    self.env_combo.setCurrentIndex(i)
                    return

        def _default_env_lister(self):
            return envtype.list_registered_conda_envs(self._conda_exe, runner=self._env_runner)

        def _populate_envs(self):
            # re-enumerable: called on __init__ AND on every reopen, so an env created after first
            # open (e.g. by the doctor's own conda/venv remedy) shows up. Preserve the current
            # selection across the rebuild so a reopen doesn't silently switch the install target.
            #
            # The fixed-root interpreter scan (list_target_pythons) is filesystem-only and fast, so
            # it fills the combo synchronously. Merging REGISTERED conda envs needs `conda env list`,
            # a subprocess that can block ~5s - so in production (the real default lister) that runs
            # off-thread and merges when it returns, keeping the dialog from freezing on open/reopen.
            # An injected (test) lister is cheap, so it enumerates inline: behavior stays synchronous
            # and deterministic, identical to the pre-async single-pass fill.
            prev = self.env_combo.currentData() if self.env_combo.count() else None
            pys = list(envtype.list_target_pythons())
            # NB: distinguish the real default lister from an injected one via an explicit flag, NOT
            # `self._env_lister is self._default_env_lister` - a bound method is a fresh object on
            # every attribute access, so that identity test is ALWAYS False (would never go async).
            if getattr(self, "_async_env_scan", False):
                self._fill_env_combo(pys, prev)          # show fixed-root pythons immediately
                self._start_env_scan(prev)               # merge conda envs off-thread
            else:
                self._fill_env_combo(self._with_conda_prefixes(pys, self._env_lister()), prev)

        def _with_conda_prefixes(self, pys, prefixes):
            """Append registered conda envs (arbitrary -p prefixes) that fixed-root scanning missed."""
            pys = list(pys)
            seen = {envtype._norm(py) for _lbl, py in pys}
            for prefix in prefixes:
                py = envtype._env_python(prefix)
                if envtype._norm(py) not in seen and os.path.isfile(py):
                    pys.append(("conda: " + os.path.basename(prefix), py))
                    seen.add(envtype._norm(py))
            return pys

        def _fill_env_combo(self, pys, prev):
            """Rebuild the env combo from a (label, py) list, restoring the `prev` selection."""
            keep = 0
            self.env_combo.blockSignals(True)
            self.env_combo.clear()
            for i, (label, py) in enumerate(pys):
                self.env_combo.addItem(f"{label}  ({py})", py)               # DEFAULT role == py
                t = envtype.classify_target(label, py, conda_exe=self._conda_exe)
                self.env_combo.setItemData(i, t, ROLE_TARGET)                # structured identity
                if py == prev:
                    keep = i
            self.env_combo.setCurrentIndex(keep)
            self.env_combo.blockSignals(False)

        def _start_env_scan(self, prev):
            """Spawn the off-thread conda-env enumeration; _on_env_scan merges the result."""
            self._workers = [w for w in self._workers if w.isRunning()]      # drop finished ones
            w = _EnvScanWorker(self._env_lister)
            self._workers.append(w)                      # retain so the finishing QThread is not GC'd
            w.result.connect(lambda prefixes, prev=prev: self._on_env_scan(prefixes, prev))
            w.start()

        def _on_env_scan(self, prefixes, prev):
            if self._closing:                            # dialog tore down while the scan ran
                return
            # honor an env picked (or requested via select_python) while the scan was in flight, so
            # a conda target merged in only now still gets selected rather than silently reset to 0.
            want = (getattr(self, "_wanted_py", None)
                    or (self.env_combo.currentData() if self.env_combo.count() else prev))
            pys = self._with_conda_prefixes(list(envtype.list_target_pythons()), prefixes)
            self._fill_env_combo(pys, want)

        def _chan_list(self):
            chans = tuple(c.strip() for c in self.channels_edit.text().split(",") if c.strip())
            return chans if chans else ("conda-forge",)

        def _lock_blocked(self):
            """Single-flight + cross-window lock, shared by both dialogs' _run (and the venv-delete
            _start_delete). Returns True (blocked) if this dialog is already busy, the parent doctor
            is busy, or a SIBLING dialog is busy; logs pkg.doctor_busy in the cross-window cases
            (self-busy returns silently, matching the pre-mixin PackagesDialog behavior)."""
            if self._busy:
                return True
            parent = self.parent()               # the doctor may be pip-installing into this env
            if parent is not None and getattr(parent, "_busy", False):
                self._log(self._t("pkg.doctor_busy"))
                return True
            if (parent is not None and hasattr(parent, "_other_dialog_busy")
                    and parent._other_dialog_busy(self)):
                self._log(self._t("pkg.doctor_busy"))
                return True
            return False

        def _start(self, kind, argv):
            # Never spawn a child against the frozen app itself: sys.executable is the .exe, not a
            # Python, so [<app>.exe, "-m", "pip", ...] makes the PyInstaller bootloader ignore the
            # args and relaunch the GUI. Only reachable when no real interpreter is available/picked
            # (frozen build, empty env combo) - refuse and tell the user to pick/create one. This is
            # the single choke point for every pip op in both dialogs (each _run routes through it).
            if getattr(sys, "frozen", False) and argv and argv[0] == sys.executable:
                self._log(self._t("pkg.no_target_frozen"))
                self._set_busy(False)
                return
            # the worker's _stream emits the "$ <cmd>" header itself; don't log it twice
            self._workers = [w for w in self._workers if w.isRunning()]  # drop finished ones:
            self._worker = PkgWorker(kind, argv, runner=self._runner)    # this dialog is reused
            self._workers.append(self._worker)   # keep a ref: _on_done reassigns _worker mid-finish
            self._worker.line.connect(self._log)
            self._worker.done.connect(self._on_done)
            self._worker.start()

        def set_external_busy(self, busy):
            """Disable the dialog's controls while the main window runs a (pip) op, so the two do
            not install into the same interpreter at once."""
            if not busy and self._busy:
                return                           # a dialog op is in flight - keep it disabled
            self._enable_controls(not busy)

        def _set_busy(self, busy):
            self._busy = busy
            self._enable_controls(not busy)
            if not busy:
                self.status.setText("")
            p = self.parent()                    # disable the doctor's actions while we run
            if p is not None and hasattr(p, "_set_actions_for_dialog"):
                p._set_actions_for_dialog(busy)

        def _on_cancel(self):
            self._cancelled = True
            if getattr(self, "_worker", None) is not None:
                self._worker.cancel()                     # existing tree-kill
            self._log(self._t("pkg.cancelled"))

        def _log(self, text):
            self.log.appendPlainText(text)

        def reject(self):
            # Escape/reject goes hide()->done() and does NOT post a QCloseEvent, so route it
            # through close() to guarantee our cancel/wait/lock-release teardown runs.
            self.close()

        def closeEvent(self, event):
            self._closing = True
            for w in self._workers:              # wait every retained worker still running
                if w is not None and w.isRunning():
                    if hasattr(w, "cancel"):     # PkgWorker/FetchWorker cancel; _FsWorker just waits
                        w.cancel()
                    w.wait()
            if self._busy:                       # release the cross-window lock we were holding
                self._busy = False
                p = self.parent()
                if p is not None and hasattr(p, "_set_actions_for_dialog"):
                    p._set_actions_for_dialog(False)
            super().closeEvent(event)

    def _log_copy(widget):
        QtWidgets.QApplication.clipboard().setText(widget.toPlainText())

    def _log_clear(widget):
        widget.clear()

    def _log_save(owner, widget, default_name):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(owner, owner._t("log.save"), default_name)
        if path:
            _atomic_write_text(path, widget.toPlainText())    # temp-then-replace: never truncate
        return path

    def _log_action_bar(owner, widget, default_name):
        """A right-aligned Copy / Save / Clear row for a log pane. Reused by the main window and both
        dialogs. Buttons retranslate via the owner's mechanism (_tr for dialogs, a tracked list for
        the main window)."""
        bar = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(bar)
        h.setContentsMargins(0, 4, 0, 0)
        h.setSpacing(6)
        h.addStretch(1)
        specs = (("log.copy", lambda: _log_copy(widget)),
                 ("log.save", lambda: _log_save(owner, widget, default_name)),
                 ("log.clear", lambda: _log_clear(widget)))
        reg = getattr(owner, "_tr", None)
        for key, slot in specs:
            b = QtWidgets.QPushButton(owner._t(key))
            b.setProperty("flat", "true")
            b.clicked.connect(slot)
            h.addWidget(b)
            if callable(reg):
                reg(b.setText, key)                            # dialog retranslate
            else:
                owner.__dict__.setdefault("_log_action_btns", []).append((b, key))
        return bar

    def _badge(text, sev, tip=""):
        """A semantic status chip. `sev` in {pass,warn,fail,info}; the theme's QLabel[badge=...] rule
        colors it, so badges stay consistent with the stat tiles + verdict card across light/dark."""
        lab = QtWidgets.QLabel(text)
        lab.setProperty("badge", sev)
        if tip:
            lab.setToolTip(tip)
        return lab

    class _BusyOverlay(QtWidgets.QWidget):
        """A translucent 'scanning...' overlay with an animated spinner, drawn over the report pane so
        a scan in progress is obvious in the content area - not only a line in the status bar. It
        covers (and dims) the report and swallows clicks on it, but the window stays responsive."""

        def __init__(self, parent):
            super().__init__(parent)
            self._angle = 0
            self._text = ""
            self._timer = QtCore.QTimer(self)
            self._timer.timeout.connect(self._tick)
            parent.installEventFilter(self)          # track the parent's size so we always cover it
            self.hide()

        def eventFilter(self, obj, event):
            if obj is self.parent() and event.type() == QtCore.QEvent.Type.Resize and self.isVisible():
                self.setGeometry(self.parent().rect())
            return False

        def _tick(self):
            self._angle = (self._angle + 15) % 360
            self.update()

        def start(self, text):
            self._text = text
            self.setGeometry(self.parent().rect())
            self.show()
            self.raise_()
            if not self._timer.isActive():
                self._timer.start(45)

        def stop(self):
            self._timer.stop()
            self.hide()

        def paintEvent(self, _event):
            from . import theme
            mode = _theme_mode(QtWidgets.QApplication.instance())
            p = QtGui.QPainter(self)
            p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            backdrop = QtGui.QColor(theme.token("bg", mode))
            backdrop.setAlpha(205)                   # dim the stale report behind the spinner
            p.fillRect(self.rect(), backdrop)
            cx, cy = self.width() // 2, self.height() // 2 - 12
            pen = QtGui.QPen(QtGui.QColor(theme.status_color("ready", mode)), 4)
            pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.save()
            p.translate(cx, cy)
            p.rotate(self._angle)
            p.drawArc(-16, -16, 32, 32, 0, 270 * 16)  # a 3/4 arc that rotates = the spinner
            p.restore()
            p.setPen(QtGui.QColor(theme.token("text_muted", mode)))
            p.drawText(QtCore.QRect(0, cy + 30, self.width(), 24),
                       QtCore.Qt.AlignmentFlag.AlignHCenter, self._text)

    class _StatTile(QtWidgets.QFrame):
        """A dashboard KPI card: a soft-fill status icon chip + a big count + a caption. Severity is
        carried by the 'chip' property (icon + count color); an optional on_click makes it actionable
        (the FAIL tile filters to problems)."""
        def __init__(self, sev, caption, on_click=None):
            super().__init__()
            self.setObjectName("statTile")
            self.setProperty("chip", sev)                 # drives the left severity bar (qss)
            self._sev = sev
            self._on_click = on_click
            if on_click is not None:
                self.setCursor(QtCore.Qt.PointingHandCursor)
            lay = QtWidgets.QVBoxLayout(self)
            lay.setContentsMargins(14, 10, 14, 10)
            lay.setSpacing(2)
            top = QtWidgets.QHBoxLayout()
            top.setContentsMargins(0, 0, 0, 0)
            self.caption = QtWidgets.QLabel(caption)
            self.caption.setObjectName("statCaption")
            self.icon = QtWidgets.QLabel()
            self.icon.setObjectName("statIcon")
            self.icon.setFixedSize(16, 16)
            top.addWidget(self.caption)
            top.addStretch(1)
            top.addWidget(self.icon)
            lay.addLayout(top)
            self.count_label = QtWidgets.QLabel("0")
            self.count_label.setObjectName("statCount")
            self.count_label.setProperty("chip", sev)
            lay.addWidget(self.count_label)

        def set_count(self, n):
            self.count_label.setText(str(n))

        def mousePressEvent(self, ev):
            if self._on_click is not None:
                self._on_click()
            super().mousePressEvent(ev)

    class DoctorWindow(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.report = None
            self._worker = None
            self._remedy = None
            self._test = None
            self._closing = False
            self._busy = False
            self._scan_state = "idle"       # idle | scanning | working (drives lbl_scan)
            self._scan_failed = False       # last scan raised -> keep a failure banner
            self._last_scan_t = None
            self._sev_filter = None         # a stat-tile filters rows to one Status; None = show all
            self._remedy_btns = []          # remedy + test buttons, disabled while busy
            self._test_results = {}         # test id -> (ok_or_none, detail), persist across scans
            self._test_queue = []           # pending self-tests (Run all runs them serially)
            self._pkg_dialog = None         # the general package-manager dialog (kept referenced)
            self._env_dialog = None         # the environment-lifecycle dialog (kept referenced)
            self._retain = []               # keep finished workers referenced (no mid-finish GC)
            self._settings = QtCore.QSettings("setup-ready", "setup-ready")
            self.lang = self._settings.value("lang", "ko")
            if self.lang not in i18n.LANGS:
                self.lang = "ko"
            self._env = envtype.detect_environment()   # where installs land (conda/venv/system)
            self._conda_exe = envtype.find_conda()     # conda path (may be off-PATH), or None
            self._profile = profiles.get(              # use-case lens over the scan + tests
                QtCore.QSettings("setup-ready", "setup-ready").value("ui/profile", profiles.DEFAULT))
            self.resize(1040, 680)
            self.setMinimumSize(900, 600)              # keep both panes usable, never crushed

            self._build_actions()
            self._build_menu()
            self._build_toolbar()
            self._build_central()
            self._build_statusbar()
            self._retranslate()
            self._apply_action_icons()
            self._connect_os_theme()

        _ACTION_ICONS = (("act_rescan", "rescan"), ("act_probe", "probe"), ("act_fixall", "fix"),
                         ("act_packages", "packages"), ("act_environments", "environments"),
                         ("act_export", "export"), ("act_problems", "problems"), ("act_about", "about"),
                         ("act_theme_auto", "auto"), ("act_theme_light", "sun"),
                         ("act_theme_dark", "moon"))

        def _apply_action_icons(self):
            """(Re)color the toolbar action icons with the current mode's text color. Called at build
            and on an OS light/dark switch so the vector icons stay legible in both themes."""
            from . import icons, theme
            app = QtWidgets.QApplication.instance()
            col = theme.token("text", _theme_mode(app) if app is not None else "light")
            for attr, name in self._ACTION_ICONS:
                getattr(self, attr).setIcon(_svg_icon(name, col))
            self._lang_btn.setIcon(_svg_icon("language", col))
            # the theme button shows the CURRENT mode (sun=light, moon=dark); recolored on every switch
            self._theme_btn.setIcon(_svg_icon("moon" if _theme_mode(app) == "dark" else "sun", col))
            self._env_pick_icon.setPixmap(_render_svg(icons.svg("environments", col), 16))

        def _connect_os_theme(self):
            # re-apply the theme when the OS flips light/dark. Uses the styleHints signal (OS-level),
            # not changeEvent, so our own setPalette does not re-trigger it into a loop.
            app = QtWidgets.QApplication.instance()
            if app is None:
                return

            def _retheme(_s=None):
                _apply_theme(app)
                self._apply_action_icons()
                self._apply_status_icons()

            try:
                app.styleHints().colorSchemeChanged.connect(_retheme)
            except (AttributeError, RuntimeError):
                pass                                     # older Qt: no live switch, still themed once

        # --- construction ---
        def _t(self, key, **fmt):
            return i18n.tr(key, self.lang, **fmt)

        def _build_actions(self):
            mk = lambda: QtGui.QAction(self)
            self.act_rescan = mk()
            self.act_rescan.setShortcut(QtGui.QKeySequence("F5"))
            self.act_rescan.triggered.connect(self.rescan)
            self.act_probe = mk()
            self.act_probe.setCheckable(True)
            self.act_probe.toggled.connect(lambda _=False: self.rescan())
            self.act_fixall = mk()
            self.act_fixall.triggered.connect(self.on_fix_all)
            self.act_export = mk()
            self.act_export.triggered.connect(self.on_export)
            self.act_problems = mk()
            self.act_problems.setCheckable(True)
            self.act_problems.toggled.connect(self._on_problems_toggled)
            self.act_packages = mk()
            self.act_packages.triggered.connect(self._open_packages)
            self.act_environments = mk()
            self.act_environments.triggered.connect(self._open_environments)
            self.act_quit = mk()
            self.act_quit.triggered.connect(self.close)
            self.act_about = mk()
            self.act_about.triggered.connect(self.on_about)
            self.act_lang_en = mk()
            self.act_lang_en.setCheckable(True)
            self.act_lang_en.triggered.connect(lambda: self.set_lang("en"))
            self.act_lang_ko = mk()
            self.act_lang_ko.setCheckable(True)
            self.act_lang_ko.triggered.connect(lambda: self.set_lang("ko"))
            grp = QtGui.QActionGroup(self)
            grp.addAction(self.act_lang_en)
            grp.addAction(self.act_lang_ko)
            (self.act_lang_ko if self.lang == "ko" else self.act_lang_en).setChecked(True)

            # Theme override (auto / light / dark), persisted; 'auto' follows the OS color scheme.
            self.act_theme_auto = mk()
            self.act_theme_light = mk()
            self.act_theme_dark = mk()
            self._theme_acts = {"auto": self.act_theme_auto, "light": self.act_theme_light,
                                "dark": self.act_theme_dark}
            tgrp = QtGui.QActionGroup(self)
            for _k, _a in self._theme_acts.items():
                _a.setCheckable(True)
                tgrp.addAction(_a)
                _a.triggered.connect(lambda _=False, k=_k: self._set_theme(k))
            _cur = QtCore.QSettings("setup-ready", "setup-ready").value("ui/theme", "auto")
            self._theme_acts.get(_cur, self.act_theme_auto).setChecked(True)

        def _build_menu(self):
            mb = self.menuBar()
            self.menu_file = mb.addMenu("")
            self.menu_file.addAction(self.act_export)
            self.menu_file.addAction(self.act_packages)
            self.menu_file.addAction(self.act_environments)
            self.menu_file.addSeparator()
            self.menu_file.addAction(self.act_quit)
            self.menu_view = mb.addMenu("")
            self.menu_view.addAction(self.act_rescan)
            self.menu_view.addAction(self.act_probe)
            self.menu_view.addAction(self.act_problems)
            self.menu_view.addSeparator()
            self.menu_theme = self.menu_view.addMenu("")
            for _a in (self.act_theme_auto, self.act_theme_light, self.act_theme_dark):
                self.menu_theme.addAction(_a)
            self.menu_lang = mb.addMenu("")
            self.menu_lang.addAction(self.act_lang_en)
            self.menu_lang.addAction(self.act_lang_ko)
            self.menu_help = mb.addMenu("")
            self.menu_help.addAction(self.act_about)

        def _build_toolbar(self):
            tb = QtWidgets.QToolBar()
            tb.setMovable(False)
            tb.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly)   # icon toolbar (text -> tooltip); the
            tb.setIconSize(QtCore.QSize(20, 20))                  # verbose labels would crowd the picker
            self.addToolBar(tb)
            tb.addAction(self.act_rescan)
            tb.addAction(self.act_probe)
            tb.addSeparator()
            tb.addAction(self.act_fixall)
            tb.addAction(self.act_packages)
            tb.addAction(self.act_environments)
            tb.addAction(self.act_export)
            tb.addSeparator()
            tb.addAction(self.act_problems)
            self.profile_picker = QtWidgets.QComboBox()  # use-case lens: AI/training/labeling/...
            self.profile_picker.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
            self.profile_picker.setMaximumWidth(170)
            for _p in profiles.PROFILES:
                self.profile_picker.addItem(self._t(_p.label_key), _p.id)
            i = self.profile_picker.findData(self._profile.id)
            if i >= 0:
                self.profile_picker.setCurrentIndex(i)
            self.profile_picker.currentIndexChanged.connect(self._on_profile_picked)
            tb.addWidget(self.profile_picker)
            spacer = QtWidgets.QWidget()                 # push the env picker + language to the right
            spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
            tb.addWidget(spacer)
            self._env_pick_icon = QtWidgets.QLabel()     # signals the combo is an environment picker
            self._env_pick_icon.setFixedSize(18, 18)
            tb.addWidget(self._env_pick_icon)
            self.env_picker = QtWidgets.QComboBox()      # choose the target env from the top bar
            self.env_picker.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            self.env_picker.setMinimumContentsLength(14)
            self.env_picker.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
            self.env_picker.setMaximumWidth(230)         # never let it expand across the toolbar
            self.env_picker.currentIndexChanged.connect(self._on_env_picked)
            tb.addWidget(self.env_picker)
            tb.addSeparator()
            self._theme_btn = QtWidgets.QToolButton()    # the theme menu (auto/light/dark) on the top bar
            self._theme_btn.setMenu(self.menu_theme)     # the menubar is hidden, so surface it here
            self._theme_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
            self._theme_btn.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly)   # sun/moon by current mode
            tb.addWidget(self._theme_btn)
            self._lang_btn = QtWidgets.QToolButton()     # the language menu, on the single top bar
            self._lang_btn.setMenu(self.menu_lang)
            self._lang_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
            self._lang_btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
            tb.addWidget(self._lang_btn)
            tb.addAction(self.act_about)
            self._toolbar = tb
            # single top bar: the toolbar IS the header, so the separate menubar row is hidden (its
            # menus stay populated for retranslate + as the language button's dropdown).
            self.menuBar().setVisible(False)
            self._populate_env_picker()

        _TILE_SPECS = (("pass", "ok", "stat.pass", Status.OK),
                       ("warn", "warn", "stat.warn", Status.WARN),
                       ("fail", "fail", "stat.fail", Status.FAIL),
                       ("info", "info", "stat.info", Status.INFO))

        def _mode(self):
            app = QtWidgets.QApplication.instance()
            return _theme_mode(app) if app is not None else "light"

        def _set_theme(self, mode):
            """Apply a theme override (auto/light/dark), persist it, and repaint the whole view."""
            QtCore.QSettings("setup-ready", "setup-ready").setValue("ui/theme", mode)
            self._theme_acts.get(mode, self.act_theme_auto).setChecked(True)   # keep the menu in sync
            app = QtWidgets.QApplication.instance()
            if app is not None:
                _apply_theme(app)                        # app-wide palette + qss for the new mode
            self._apply_action_icons()                   # recolor the vector icons for the new mode
            self._apply_status_icons()
            self._retint()

        def _retint(self):
            """Redraw the mode-specific DRAWN pixmaps (stat-tile icons) and re-render the rows, so a
            theme switch fully repaints - not just the qss-styled chrome."""
            from . import theme
            m = self._mode()
            for _sev, _tile in getattr(self, "_tiles", {}).items():
                _tile.icon.setPixmap(_status_pixmap(_sev, theme.status_color(_sev, m), 16))
            self._rerender()

        def _populate_env_picker(self):
            """Fill the top-bar env picker with the available target envs, preserving the selection.
            The default role holds the python-exe (same contract as the dialog pickers)."""
            prev = self.env_picker.currentData() if self.env_picker.count() else None
            self.env_picker.blockSignals(True)
            self.env_picker.clear()
            for label, py in envtype.list_target_pythons():
                self.env_picker.addItem(label, py)
                self.env_picker.setItemData(self.env_picker.count() - 1, py, QtCore.Qt.ToolTipRole)
            if prev is not None:
                for i in range(self.env_picker.count()):
                    if self.env_picker.itemData(i) == prev:
                        self.env_picker.setCurrentIndex(i)
                        break
            self.env_picker.blockSignals(False)

        def _selected_python(self):
            return (self.env_picker.currentData() if self.env_picker.count() else None) or sys.executable

        def _scan_target(self):
            """The interpreter the health scan probes: the top-bar selection, or None to let
            doctor.build_report auto-resolve (frozen) / probe the running interpreter (source).
            Never returns the frozen app itself (build_report also coerces sys.executable to None)."""
            py = self.env_picker.currentData() if self.env_picker.count() else None
            return None if py == sys.executable else py

        def _install_target(self):
            """The interpreter pip remedies install INTO: the scanned/picked target, else the
            running interpreter - but NEVER the frozen app binary (not a Python; installing there
            would relaunch the app instead of installing). None -> remedies suppress pip actions."""
            return self._scan_target() or (None if getattr(sys, "frozen", False) else sys.executable)

        def _sync_env_picker(self, py=None):
            """Refresh the top-bar picker after the Environments dialog created/deleted an env, and
            mirror its current target. blockSignals so mirroring does not loop back into the dialogs."""
            self._populate_env_picker()
            if py:
                self.env_picker.blockSignals(True)
                for i in range(self.env_picker.count()):
                    if self.env_picker.itemData(i) == py:
                        self.env_picker.setCurrentIndex(i)
                        break
                self.env_picker.blockSignals(False)

        def _on_env_picked(self, _i):
            py = self._selected_python()
            for d in self._dialogs():                    # keep an open dialog's target in sync
                if d.isVisible():
                    d.select_python(py)
            self._update_target_label()
            self.rescan()                                # re-scan the newly chosen interpreter

        def _on_profile_picked(self, _i):
            pid = self.profile_picker.currentData() or profiles.DEFAULT
            self._profile = profiles.get(pid)
            QtCore.QSettings("setup-ready", "setup-ready").setValue("ui/profile", pid)
            self._rerender()                             # re-view: narrow rows + tests to the use case

        def _update_target_label(self):
            """Status-bar target reflects the interpreter the scan probes (the top-bar pick), not
            the frozen app's own sys.executable."""
            if hasattr(self, "lbl_target"):
                self.lbl_target.setText(
                    self._t("status.target", exe=self._scan_target() or sys.executable))

        def _build_dashboard(self, root):
            from . import theme
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(10)
            self._tiles = {}
            mode = self._mode()
            for sev, _ck, cap_key, status in self._TILE_SPECS:
                tile = _StatTile(sev, self._t(cap_key),
                                 lambda s=status: self._toggle_sev_filter(s))   # every tile filters
                tile.icon.setPixmap(_status_pixmap(sev, theme.status_color(sev, mode), 16))
                self._tiles[sev] = tile
                row.addWidget(tile)
            root.addLayout(row)

        def _on_problems_toggled(self, checked):
            if checked:
                self._sev_filter = None                  # 'problems only' clears a per-severity filter
            self._rerender()

        def _toggle_sev_filter(self, status):
            """Click a stat tile to show ONLY that severity's rows; click the active tile again to
            clear. Mutually exclusive with the 'problems only' toolbar toggle."""
            self._sev_filter = None if self._sev_filter == status else status
            if self._sev_filter is not None and self.act_problems.isChecked():
                self.act_problems.setChecked(False)      # fires toggled -> render; else render below
                return
            self._rerender()

        def _refresh_tile_active(self):
            for sev, _ck, _cap, status in self._TILE_SPECS:
                tile = self._tiles[sev]
                tile.setProperty("active", "true" if self._sev_filter == status else "false")
                tile.style().unpolish(tile)
                tile.style().polish(tile)

        def _apply_status_icons(self):
            from . import theme
            mode = self._mode()
            for sev, tile in getattr(self, "_tiles", {}).items():
                tile.icon.setPixmap(_status_pixmap(sev, theme.status_color(sev, mode), 16))

        def _set_verdict_sev(self, sev):
            self.verdict_card.setProperty("sev", sev)
            self.verdict_card.style().unpolish(self.verdict_card)
            self.verdict_card.style().polish(self.verdict_card)

        def _update_dashboard(self):
            if not getattr(self, "_tiles", None) or self.report is None:
                return
            c = summary_counts(self.report)
            for sev, ck, _cap, _st in self._TILE_SPECS:
                self._tiles[sev].set_count(c[ck])
            self._refresh_tile_active()

        def _build_central(self):
            central = QtWidgets.QWidget()
            self.setCentralWidget(central)
            root = QtWidgets.QVBoxLayout(central)

            self.verdict_card = QtWidgets.QFrame()
            self.verdict_card.setObjectName("verdictCard")
            vlay = QtWidgets.QHBoxLayout(self.verdict_card)
            vlay.setContentsMargins(14, 10, 14, 10)
            self.verdict = QtWidgets.QLabel("")
            self.verdict.setStyleSheet("font-size:15px; font-weight:bold; background:transparent;")
            self.verdict.setWordWrap(True)
            vlay.addWidget(self.verdict, 1)
            root.addWidget(self.verdict_card)
            self._set_verdict_sev("scanning")

            self._build_dashboard(root)

            feat_row = QtWidgets.QHBoxLayout()
            self.lbl_features = QtWidgets.QLabel("")
            feat_row.addWidget(self.lbl_features)
            self._feat_box = QtWidgets.QHBoxLayout()   # badges only; the label/stretch persist
            feat_row.addLayout(self._feat_box)
            feat_row.addStretch(1)                     # legend dropped: the stat tiles + row icons
            root.addLayout(feat_row)                   # already carry the pass/warn/fail/info meaning

            split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
            split.setChildrenCollapsible(False)        # neither pane can be dragged shut
            self.scroll = QtWidgets.QScrollArea()
            self.scroll.setWidgetResizable(True)
            self.scroll.setMinimumWidth(460)
            self._body = QtWidgets.QWidget()
            self._body_lay = QtWidgets.QVBoxLayout(self._body)
            self._body_lay.addStretch(1)
            self.scroll.setWidget(self._body)
            self._busy_overlay = _BusyOverlay(self.scroll)   # spinner over the report pane while scanning
            split.addWidget(self.scroll)

            self.activity_box = QtWidgets.QGroupBox("")
            self.activity_box.setMinimumWidth(320)
            act_lay = QtWidgets.QVBoxLayout(self.activity_box)
            self.log = QtWidgets.QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setStyleSheet("font-family:Consolas,Menlo,monospace; font-size:12px;")
            act_lay.addWidget(self.log)
            act_lay.addWidget(_log_action_bar(self, self.log, "setup-ready-log.txt"))
            split.addWidget(self.activity_box)
            split.setStretchFactor(0, 3)
            split.setStretchFactor(1, 2)
            split.setSizes([560, 360])
            root.addWidget(split, 1)

        def _build_statusbar(self):
            self.lbl_scan = QtWidgets.QLabel("")
            self.statusBar().addWidget(self.lbl_scan)
            self.lbl_env = QtWidgets.QLabel("")        # active environment (conda/venv/system)
            self.lbl_env.setToolTip(self._env.prefix)
            self.statusBar().addPermanentWidget(self.lbl_env)
            self.lbl_target = QtWidgets.QLabel(
                i18n.tr("status.target", self.lang, exe=self._scan_target() or sys.executable))
            self.statusBar().addPermanentWidget(self.lbl_target)
            self.lbl_credit = QtWidgets.QLabel(i18n.tr("app.credit", self.lang))
            self.lbl_credit.setStyleSheet("color:palette(mid); padding:0 6px;")
            self.statusBar().addPermanentWidget(self.lbl_credit)

        # --- i18n ---
        def set_lang(self, lang):
            if lang not in i18n.LANGS or lang == self.lang:
                return
            self.lang = lang
            self._settings.setValue("lang", lang)
            (self.act_lang_ko if lang == "ko" else self.act_lang_en).setChecked(True)
            self._retranslate()

        def _retranslate(self):
            self.setWindowTitle(self._t("app.title"))
            self.menu_file.setTitle(self._t("menu.file"))
            self.menu_view.setTitle(self._t("menu.view"))
            self.menu_lang.setTitle(self._t("menu.language"))
            self.menu_help.setTitle(self._t("menu.help"))
            self._lang_btn.setText(self._t("menu.language"))   # language button on the single top bar
            self._theme_btn.setToolTip(self._t("menu.theme"))  # icon-only theme button on the top bar
            self.env_picker.setToolTip(self._t("env.target_tip"))
            self._env_pick_icon.setToolTip(self._t("env.target_tip"))
            self.profile_picker.setToolTip(self._t("profile.tip"))
            for _i in range(self.profile_picker.count()):
                self.profile_picker.setItemText(
                    _i, self._t(profiles.get(self.profile_picker.itemData(_i)).label_key))
            for _sev, _ck, _cap, _st in self._TILE_SPECS:
                self._tiles[_sev].caption.setText(self._t(_cap))
            for _b, _key in getattr(self, "_log_action_btns", []):
                _b.setText(self._t(_key))
            self.act_rescan.setText(self._t("action.rescan"))
            self.act_probe.setText(self._t("action.probe"))
            self.act_fixall.setText(self._t("action.fixall"))
            self.act_export.setText(self._t("action.export"))
            self.act_problems.setText(self._t("action.problems"))
            self.act_quit.setText(self._t("action.quit"))
            self.act_about.setText(self._t("action.about"))
            self.act_packages.setText(self._t("action.packages"))
            self.act_environments.setText(self._t("action.environments"))
            self.act_lang_en.setText(self._t("lang.en"))
            self.act_lang_ko.setText(self._t("lang.ko"))
            self.menu_theme.setTitle(self._t("menu.theme"))
            self.act_theme_auto.setText(self._t("theme.auto"))
            self.act_theme_light.setText(self._t("theme.light"))
            self.act_theme_dark.setText(self._t("theme.dark"))
            self.lbl_features.setText(self._t("features.title") + ":")
            self.activity_box.setTitle(self._t("activity.title"))
            self.log.setPlaceholderText(self._t("log.placeholder"))
            self.lbl_env.setText(self._t(
                "status.env", name=f"{self._env.manager} ({self._env.kind})"))
            self.lbl_target.setText(self._t("status.target", exe=sys.executable))
            self.lbl_credit.setText(self._t("app.credit"))
            self._update_scan_label()
            for d in self._dialogs():
                if d.isVisible():
                    d.retranslate(self.lang)             # keep every open dialog in sync
            if self.report is not None:
                self.render()
            elif self._scan_failed:                      # first-scan failure has no report to render
                self.verdict.setText(self._t("verdict.scan_failed"))

        # --- scanning ---
        def rescan(self):
            # refuse while the Packages dialog is pip-mutating this interpreter: an in-process
            # scan (imports numpy/cv2, reads dist-info) racing pip could crash or misreport.
            if (self._worker is not None and self._worker.isRunning()) or self._dialog_busy():
                return
            self._scan_state = "scanning"
            self._set_busy(True)
            self._busy_overlay.start(self._t("status.scanning"))   # spinner over the report pane
            self._worker = CheckWorker(probe=self.act_probe.isChecked(),
                                       target_python=self._scan_target())
            self._retain_worker(self._worker)
            self._worker.done.connect(self._on_report)
            self._worker.failed.connect(self._on_fail)
            self._worker.start()

        def _on_report(self, report):
            if self._closing:
                return
            self._busy_overlay.stop()
            self.report = report
            self._last_scan_t = _now()
            self._scan_state = "idle"
            self._scan_failed = False
            self.render()
            self._set_busy(False)

        def _on_fail(self, msg):
            if self._closing:
                return
            self._busy_overlay.stop()
            self._log(f"scan error: {msg}")
            self._scan_state = "idle"
            self._scan_failed = True         # persisted so a re-render keeps the failure banner
            if self.report is not None:
                self.render()                # verdict + rows reflect the failure, translated
            else:
                self.verdict.setText(self._t("verdict.scan_failed"))
            self._set_busy(False)

        def _set_busy(self, busy):
            # a single persisted flag: render() re-applies it to freshly-built remedy buttons,
            # and the language actions are disabled too, so a language switch mid-scan cannot
            # re-enable a remedy button and let a RemedyWorker start next to the CheckWorker.
            self._busy = busy
            for a in (self.act_rescan, self.act_probe, self.act_fixall, self.act_export,
                      self.act_problems, self.act_lang_en, self.act_lang_ko, self.act_packages,
                      self.act_environments):
                a.setEnabled(not busy)
            # keep every open dialog's controls in lockstep, so a dialog pip/conda op cannot run
            # concurrently with a remedy pip install into the same interpreter (env corruption).
            for d in self._dialogs():
                if d.isVisible():
                    d.set_external_busy(busy)
            for b in self._remedy_btns:
                b.setEnabled(not busy)
            self._update_scan_label()

        def _update_scan_label(self):
            if self._scan_state == "scanning":
                self.lbl_scan.setText(self._t("status.scanning"))
            elif self._scan_state == "working":
                self.lbl_scan.setText(self._t("status.working"))
            elif self._scan_failed:
                self.lbl_scan.setText(self._t("verdict.scan_failed"))
            elif self._last_scan_t:
                self.lbl_scan.setText(self._t("status.lastscan", t=self._last_scan_t))
            else:
                self.lbl_scan.setText("")

        # --- rendering ---
        def _rerender(self):
            if self.report is not None:
                self.render()

        def render(self):
            problems_only = self.act_problems.isChecked()
            sev = self._sev_filter                       # a specific-severity tile filter, or None
            _clear_layout(self._feat_box)                # only the badges, never the label
            for feat, status in feature_badges(self.report):
                if not profiles.shows(self._profile, "dependencies", feat):
                    continue                             # only the current use case's feature badges
                tag = "READY" if status is Status.OK else STATUS_TAG[status]
                self._feat_box.addWidget(_badge(f"{feat} {tag}", STATUS_SEV[status]))
            _clear_layout(self._body_lay)
            self._remedy_btns = []
            if not problems_only and sev is None:        # functional self-tests, only in the full view
                vbox = self._verify_group()
                if vbox is not None:
                    self._body_lay.addWidget(vbox)
            shown_any = False
            for cat, rows in rows_by_category(self.report).items():
                rows = [r for r in rows                   # narrow to the current use-case profile
                        if profiles.shows(self._profile, cat, r.get("feature"))]
                if not rows:
                    continue
                if sev is not None:
                    shown = [r for r in rows if r["status"] == sev]
                else:
                    shown = [r for r in rows
                             if not (problems_only and r["status"] in (Status.OK, Status.INFO))]
                if not shown:
                    continue
                shown_any = True
                box = QtWidgets.QGroupBox(self._t("cat." + cat))
                box.setObjectName(cat)                   # raw category (order/tests, not display)
                lay = QtWidgets.QVBoxLayout(box)
                for r in shown:
                    lay.addWidget(self._row_widget(r))
                self._body_lay.addWidget(box)            # append in category order
            if not shown_any and not self._scan_failed:  # friendly empty state (problems-only)
                ok = QtWidgets.QLabel(self._t("empty.noproblems"))
                ok.setStyleSheet("color:#2e7d32; padding:12px; font-weight:bold;")
                self._body_lay.addWidget(ok)
            self._body_lay.addStretch(1)                 # trailing stretch -> boxes top-align
            self._update_dashboard()
            if self._scan_failed:                        # keep the failure banner across re-renders
                self.verdict.setText(self._t("verdict.scan_failed"))
                self._set_verdict_sev("fail")
            else:
                self.verdict.setText(self._t(verdict_key(self.report)))  # counts live in the tiles now
                self._set_verdict_sev(
                    {Status.OK: "ready", Status.INFO: "ready", Status.WARN: "warn",
                     Status.FAIL: "fail"}[self.report.worst()])

        def _verify_group(self):
            from . import selftest
            # run the self-tests in the PICKED interpreter, never the frozen app (which would just
            # relaunch the GUI instead of running the workload).
            tests = selftest.available_tests(self.report, python_exe=self._install_target())
            allowed = set(profiles.test_ids(self._profile))       # only this use case's tests
            tests = [t for t in tests if t.id in allowed]
            if not tests:
                return None
            box = QtWidgets.QGroupBox(self._t("verify.title"))
            box.setObjectName("_verify")
            lay = QtWidgets.QVBoxLayout(box)
            header = QtWidgets.QHBoxLayout()
            header.addStretch(1)
            run_all = QtWidgets.QPushButton(self._t("test.runall"))
            run_all.clicked.connect(lambda _=False, ts=list(tests): self.run_tests(ts))
            run_all.setEnabled(not self._busy)
            self._remedy_btns.append(run_all)
            header.addWidget(run_all)
            lay.addLayout(header)
            for t in tests:
                lay.addWidget(self._test_row(t))
            return box

        def _test_row(self, test):
            w = QtWidgets.QWidget()
            hb = QtWidgets.QHBoxLayout(w)
            hb.setContentsMargins(0, 0, 0, 0)
            name = QtWidgets.QLabel(f'<b>{_esc(self._t(test.label_key))}</b>')
            name.setTextFormat(QtCore.Qt.RichText)
            hb.addWidget(name)
            hb.addWidget(self._test_result_label(test.id), 1)
            btn = QtWidgets.QPushButton(self._t("test.run"))
            btn.setEnabled(not self._busy)
            btn.clicked.connect(lambda _=False, t=test: self.run_tests([t]))
            self._remedy_btns.append(btn)
            hb.addWidget(btn)
            return w

        def _test_result_label(self, test_id):
            res = self._test_results.get(test_id)
            if res is None:
                text, color = self._t("test.pending"), "#888"
            else:
                ok, detail = res
                color = "#2e7d32" if ok else ("#c62828" if ok is False else "#f9a825")
                tag = "PASS" if ok else ("FAIL" if ok is False else "?")
                text = f'<b style="color:{color};">{tag}</b> {_esc(detail)}'
            lab = QtWidgets.QLabel(text)
            lab.setTextFormat(QtCore.Qt.RichText)
            lab.setWordWrap(True)
            lab.setStyleSheet(f"color:{color};")
            return lab

        def _row_widget(self, row):
            from . import theme
            w = QtWidgets.QWidget()
            hb = QtWidgets.QHBoxLayout(w)
            hb.setContentsMargins(2, 4, 2, 4)
            hb.setSpacing(9)
            mode = self._mode()
            sev = STATUS_SEV[row["status"]]
            ic = QtWidgets.QLabel()                       # a real vector status icon, not a glyph dot
            ic.setPixmap(_status_pixmap(sev, theme.status_color(sev, mode), 16))
            ic.setFixedWidth(18)
            hb.addWidget(ic, 0, QtCore.Qt.AlignTop)
            muted = theme.token("text_muted", mode)
            line = f'<b>{_esc(row["name"])}</b> {_esc(row_detail(row, self.lang))}'
            if row["hint"]:
                line += (f'<br><span style="color:{muted};">'
                         f'{_esc(row_hint(row, self.lang))}</span>')
            lab = QtWidgets.QLabel(line)
            lab.setTextFormat(QtCore.Qt.RichText)
            lab.setWordWrap(True)
            hb.addWidget(lab, 1)
            for rem in self._remedies_for_row(row):
                hb.addWidget(self._remedy_button(rem))
            return w

        def _remedies_for_row(self, row):
            check = _check_by_name(self.report, row["name"])
            if check is None:
                return []
            return remedies.remedies_for(check, self.report, env=self._env,
                                         conda_exe=self._conda_exe,
                                         python_exe=self._install_target())

        def _remedy_button(self, rem):
            btn = QtWidgets.QPushButton(self._t(rem.label_key, **rem.fmt))
            btn.setEnabled(not self._busy)          # re-apply busy state to rebuilt buttons
            if rem.danger:
                btn.setStyleSheet("color:#8a5300;")
            tips = []
            if rem.note_key:
                tips.append(self._t(rem.note_key))
            cmd = _remedy_cmd_text(rem)
            if cmd:
                tips.append(cmd)
            if tips:
                btn.setToolTip("\n".join(tips))
            btn.clicked.connect(lambda _=False, r=rem: self.run_remedy(r))
            self._remedy_btns.append(btn)
            return btn

        # --- remediation ---
        def run_remedy(self, rem):
            if rem.kind == remedies.PYTHON_PICK:
                picked = self._pick_python_remedy()      # version dropdown -> a concrete remedy
                if picked is not None:
                    self.run_remedy(picked)              # run winget/brew (or copy the apt command)
                return
            if rem.kind in remedies.INSTANT_KINDS:
                self._run_instant(rem)
                return
            # refuse any subprocess remedy while a scan OR another remedy is in flight
            if self._busy or self._dialog_busy() or \
                    (self._remedy is not None and self._remedy.isRunning()):
                return
            cmd = _remedy_cmd_text(rem)
            if rem.danger:
                ok = QtWidgets.QMessageBox.question(
                    self, self._t(rem.label_key, **rem.fmt),
                    self._t("remedy.confirm", detail=cmd))
                if ok != QtWidgets.QMessageBox.Yes:
                    return
            self._scan_state = "working"
            self._set_busy(True)
            self._log(f"# {self._t(rem.label_key, **rem.fmt)}")
            self._remedy = RemedyWorker(rem, lang=self.lang)
            self._retain_worker(self._remedy)
            self._remedy.line.connect(self._log)
            self._remedy.finished_rc.connect(self._on_remedy_done)
            self._remedy.start()

        def _pick_python_remedy(self):
            """Ask which CPython version to install, then build the concrete OS remedy for it.
            Returns None if cancelled. mediapipe's 3.12 autolabel env is a separate, version-locked
            remedy - this is the general 'no Python / want a different version' install."""
            import platform
            ver, ok = QtWidgets.QInputDialog.getItem(
                self, self._t("python.pick_title"), self._t("python.pick_label"),
                list(remedies.PYTHON_VERSIONS), 0, False)
            if not ok or not ver:
                return None
            minor = int(ver.split(".")[1])
            kind, argv, copy = remedies.python_install_command(platform.system(), minor)
            if kind == remedies.COPY:
                return remedies.Remedy(f"py-install-{minor}", remedies.COPY,
                                       "remedy.install_python_ver", danger=True,
                                       note_key="remedy.note_manual", copy_text=copy,
                                       fmt={"ver": ver})
            return remedies.Remedy(f"py-install-{minor}", kind, "remedy.install_python_ver",
                                   danger=True, argv=argv, fmt={"ver": ver})

        def _run_instant(self, rem):
            try:
                if rem.kind == remedies.OPEN_URL and rem.url:
                    QtGui.QDesktopServices.openUrl(QtCore.QUrl(rem.url))
                    self._log(f"opened {rem.url}")
                elif rem.kind == remedies.OPEN_SETTINGS and rem.settings_uri:
                    QtGui.QDesktopServices.openUrl(QtCore.QUrl(rem.settings_uri))
                    self._log(f"opened {rem.settings_uri}")
                elif rem.kind == remedies.COPY and rem.copy_text:
                    QtWidgets.QApplication.clipboard().setText(rem.copy_text)
                    self._log(self._t("remedy.copied") + f": {rem.copy_text}")
            except Exception as e:                       # never let a slot raise
                self._log(f"error: {e}")

        def _on_remedy_done(self, rc):
            if self._closing:              # window closed mid-action: do NOT start a new scan
                return
            self._log(self._t("remedy.done") if rc == 0 else self._t("remedy.failed", rc=rc))
            self.rescan()                  # re-scan so the report reflects the new state

        # --- self-tests ---
        def run_tests(self, tests):
            # single-flight: refuse while a scan/remedy/test is in flight; run the list serially
            if self._busy or self._dialog_busy() or not tests:
                return
            self._test_queue = list(tests)
            self._start_next_test()

        def _start_next_test(self):
            if self._closing or not getattr(self, "_test_queue", None):
                if not self._closing:
                    self._set_busy(False)
                return
            test = self._test_queue.pop(0)
            self._scan_state = "working"
            self._set_busy(True)
            self._log(f"# {self._t(test.label_key)}")
            self._test = TestWorker(test)
            self._retain_worker(self._test)
            self._test.line.connect(self._log)
            self._test.result.connect(self._on_test_result)
            self._test.start()

        def _on_test_result(self, res):
            if self._closing:
                return
            test_id, ok, detail = res
            self._test_results[test_id] = (ok, detail)
            tag = "PASS" if ok else ("FAIL" if ok is False else "?")
            self._log(f"{test_id}: {tag} - {detail}")
            self.render()                  # refresh the result label (keeps other results)
            if self._test_queue:
                self._start_next_test()    # busy stays set across the queue
            else:
                self._scan_state = "idle"  # tests do not rescan -> clear the 'working' label
                self._set_busy(False)

        # --- toolbar actions ---
        def _label_env_remedy(self):
            """The first available 'create a Python 3.12 autolabel env' remedy (conda or venv), or
            None. This is the REAL fix for a dep with no wheel for this Python (e.g. mediapipe on 3.13),
            which fix_all_safe deliberately excludes (creating an env is not a silent auto-fix)."""
            for check in self.report.checks:
                for rem in remedies.remedies_for(check, self.report, env=self._env,
                                                 conda_exe=self._conda_exe,
                                                 python_exe=self._install_target()):
                    if rem.kind in (remedies.CONDA_ENV, remedies.VENV_LABEL):
                        return rem
            return None

        def _autolabel_env_ready(self):
            return any(c.name == "autolabel_env" and c.status is Status.OK
                       for c in self.report.checks)

        def on_fix_all(self):
            if self.report is None:
                return
            feats = None if self._profile.id == profiles.DEFAULT else self._profile.features
            plan = remedies.fix_all_safe(self.report, python_exe=self._install_target(), features=feats)
            if not plan:
                _, note = fix_plan(self.report)              # richer blocked/torch message
                env_rem = self._label_env_remedy()
                if env_rem is not None:                      # no 3.12 env yet - offer to create one
                    if QtWidgets.QMessageBox.question(
                            self, self._t("action.fixall"),
                            note + "\n\n" + self._t("fixall.offer_env")) == QtWidgets.QMessageBox.Yes:
                        self.run_remedy(env_rem)
                    return
                if self._autolabel_env_ready():              # env already made -> reassure, not "Blocked"
                    QtWidgets.QMessageBox.information(self, self._t("action.fixall"),
                                                      self._t("fixall.env_ready"))
                    return
                QtWidgets.QMessageBox.information(self, self._t("action.fixall"),
                                                  note or self._t("remedy.nothing"))
                return
            self.run_remedy(plan[0])

        def on_export(self):
            if self.report is None:
                return
            from . import health
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, self._t("action.export"), "doctor-report.json", "JSON (*.json)")
            if not path:
                return
            try:
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(health.to_dict(self.report), fh, indent=2, ensure_ascii=True)
                self._log(self._t("export.done", path=path))
            except OSError as e:                             # unwritable / locked / bad path
                self._log(f"export failed: {e}")
                QtWidgets.QMessageBox.warning(self, self._t("export.failed"), str(e))

        def _dialogs(self):
            return [d for d in (self._pkg_dialog, self._env_dialog) if d is not None]

        def _dialog_busy(self):
            return any(d.isVisible() and getattr(d, "_busy", False) for d in self._dialogs())

        def _other_dialog_busy(self, exclude):
            """True iff a dialog OTHER than `exclude` is open and running an op. Consumed by
            _WorkerDialogMixin._lock_blocked so the two dialogs never mutate the same interpreter
            at once (e.g. a Packages pip install while Environments clones a venv)."""
            return any(d is not exclude and d.isVisible() and getattr(d, "_busy", False)
                       for d in self._dialogs())

        def _packages_target_prefix(self):
            """The env currently selected as the install target in the Packages dialog (or None).
            EnvironmentsDialog reads this (via _active_target_prefix) and passes it as selected_prefix
            to the delete guards, so the env being installed into cannot be deleted (F-safety-3)."""
            d = self._pkg_dialog
            if d is None or not d.isVisible():
                return None
            try:
                return d._target().prefix
            except Exception:
                return None

        def _set_actions_for_dialog(self, busy):
            """Disable the doctor's own actions while a dialog runs an op (mutual exclusion + clear
            UI), without touching self._busy."""
            for a in (self.act_rescan, self.act_probe, self.act_fixall, self.act_export,
                      self.act_problems, self.act_lang_en, self.act_lang_ko,
                      self.act_environments):
                a.setEnabled(not busy)
            for b in self._remedy_btns:
                b.setEnabled(not busy)

        def _open_packages(self):
            d = self._pkg_dialog
            if d is not None:
                # reuse the single tracked dialog whether it is still visible OR was closed
                # (Escape/X only HIDES a parented QDialog); creating a fresh one each reopen would
                # leak the previous hidden dialog + its retained workers as permanent DoctorWindow
                # children. A second visible dialog would also be untracked -> its worker orphaned.
                # Reset unconditionally (isVisible() is unreliable on the offscreen platform): the
                # dialog is reused, not reconstructed, so closeEvent's _closing=True must be cleared
                # or the refresh's _on_done early-returns and freezes the UI. refresh_installed()
                # self-guards on _busy, so re-running it on an idle visible dialog is harmless.
                d._closing = False
                d.retranslate(self.lang)              # sync a language switched while it was closed
                d._populate_envs()                    # re-enumerate: pick up envs created since open
                d.select_python(self._selected_python())   # honor the top-bar env picker
                d.refresh_installed()                 # reflect the current env's packages on reopen
                d.show()
                d.raise_()
                d.activateWindow()
                return
            self._pkg_dialog = PackagesDialog(self.lang, self)   # modeless; keep a reference
            self._pkg_dialog.select_python(self._selected_python())
            self._pkg_dialog.show()

        def _open_environments(self):
            d = self._env_dialog
            if d is not None:                        # reuse the single tracked dialog (see _open_packages)
                d._closing = False
                d.retranslate(self.lang)
                d._populate_envs()                   # re-enumerate: pick up envs changed since open
                d.select_python(self._selected_python())   # honor the top-bar env picker
                d.show()
                d.raise_()
                d.activateWindow()
                self._populate_env_picker()          # env lifecycle may have changed the env list
                return
            self._env_dialog = EnvironmentsDialog(self.lang, self)   # modeless; keep a reference
            self._env_dialog.select_python(self._selected_python())
            self._env_dialog.show()

        def on_about(self):
            QtWidgets.QMessageBox.information(self, self._t("action.about"),
                                             self._t("about.text"))

        # --- lifecycle ---
        def closeEvent(self, event):
            # a QThread destroyed while still running qFatal()s the process; cancel the running
            # subprocess and wait for both workers before teardown. _closing stops a worker's
            # queued completion callback from starting a NEW worker during teardown.
            self._closing = True
            for d in self._dialogs():             # each dialog's own worker is not among ours; its
                d.close()                          # closeEvent cancels+waits its worker/_FsWorker
            for w in (self._test, self._remedy, self._worker):
                if w is not None and w.isRunning():
                    if hasattr(w, "cancel"):
                        w.cancel()
                    w.wait()
            super().closeEvent(event)

        def _log(self, text):
            self.log.appendPlainText(text)

        def _retain_worker(self, w):
            # keep a finished worker referenced (no mid-finish GC / qFatal), but prune ones that have
            # already stopped so the list can't grow without bound over a long session (many
            # rescans/remedies/tests). Mirrors PackagesDialog._start's prune.
            self._retain = [x for x in self._retain if x.isRunning()]
            self._retain.append(w)

    class PackagesDialog(_WorkerDialogMixin, QtWidgets.QDialog):
        """General package manager: pick a target env and install / list / upgrade / uninstall
        pip packages. Reuses the streaming PkgWorker (tree-kill cancel, utf-8)."""

        def __init__(self, lang="ko", parent=None, runner=None, auto_refresh=True, fetcher=None,
                     env_lister=None):
            super().__init__(parent)
            self.lang = lang
            self._busy = False
            self._worker = None
            self._closing = False
            self._runner = runner            # test seam for PkgWorker's subprocess
            self._fetcher = fetcher          # test seam for FetchWorker's HTTP GET
            self._workers = []               # retain workers so a finishing QThread is not GC'd
            self._pkg_btns = []
            self._curated = []
            self._i18n = []                  # (apply) callables for live retranslation
            self._conda_exe = envtype.find_conda()     # conda path (may be off-PATH), or None
            self._cancelled = False          # set by _on_cancel (b_cancel button)
            self._pending_argv = None        # REAL conda argv awaiting confirmation (dry-run preview)

            def _env_runner(argv):
                # one-shot subprocess seam for env discovery ONLY (list_registered_conda_envs).
                # Must NOT go through self._run/PkgWorker: those are single-flight and async, while
                # env discovery needs a synchronous (rc, stdout) result during _populate_envs.
                try:
                    import subprocess
                    p = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                                       errors="replace", timeout=5, **winproc.no_window_kwargs())
                    return (p.returncode, p.stdout or "")
                except Exception:
                    return (1, "")
            self._env_runner = _env_runner
            # test seam for env discovery (list_registered_conda_envs): avoids a real, blocking
            # subprocess call on __init__ / every dialog reopen unless the caller opts in.
            self._env_lister = env_lister if env_lister is not None else self._default_env_lister
            self._async_env_scan = env_lister is None    # only the real conda lister goes off-thread

            self.resize(680, 640)
            self._build()
            self._populate_envs()
            if auto_refresh:
                self.refresh_installed()

        def _build(self):
            from . import packages
            root = QtWidgets.QVBoxLayout(self)
            self._tr(self.setWindowTitle, "pkg.title")

            trow = QtWidgets.QHBoxLayout()
            tlab = QtWidgets.QLabel()
            self._tr(tlab.setText, "pkg.target", ":")
            trow.addWidget(tlab)
            self.env_combo = QtWidgets.QComboBox()
            self.env_combo.setSizeAdjustPolicy(                # do not demand the full python-path width
                QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            self.env_combo.setMinimumContentsLength(22)
            self.env_combo.currentIndexChanged.connect(lambda _=0: self.refresh_installed())
            trow.addWidget(self.env_combo, 1)
            b_browse = QtWidgets.QPushButton()
            self._tr(b_browse.setText, "pkg.browse")
            b_browse.clicked.connect(self.on_browse_python)
            self._pkg_btns.append(b_browse)
            trow.addWidget(b_browse)
            root.addLayout(trow)

            # --- backend toolbar: force-pip override, conda channels, dry-run preview, Cancel ---
            brow = QtWidgets.QHBoxLayout()
            self.force_pip = QtWidgets.QCheckBox()
            self._tr(self.force_pip.setText, "pkg.force_pip")
            chan_lab = QtWidgets.QLabel()
            self._tr(chan_lab.setText, "pkg.channels", ":")
            self.channels_edit = QtWidgets.QLineEdit("conda-forge")
            self.dry_run = QtWidgets.QCheckBox()
            self._tr(self.dry_run.setText, "pkg.dry_run")
            self.dry_run.setChecked(True)
            self.b_cancel = QtWidgets.QPushButton()
            self._tr(self.b_cancel.setText, "pkg.cancel")
            self.b_cancel.clicked.connect(self._on_cancel)
            self.b_cancel.setEnabled(False)               # live only while an op is in flight
            for w in (self.force_pip, chan_lab, self.channels_edit, self.dry_run, self.b_cancel):
                brow.addWidget(w)
            brow.addStretch(1)
            root.addLayout(brow)

            self.progress = QtWidgets.QProgressBar()
            self.progress.setRange(0, 0)                  # indeterminate (pip/conda give no %)
            self.progress.setVisible(False)
            self.status = QtWidgets.QLabel("")
            root.addWidget(self.progress)
            root.addWidget(self.status)

            # restore persisted prefs (same QSettings the doctor window uses for its language)
            st = QtCore.QSettings("setup-ready", "setup-ready")
            self.channels_edit.setText(st.value("pkg/channels", "conda-forge", str))
            self.force_pip.setChecked(st.value("pkg/force_pip", False, bool))
            self.dry_run.setChecked(st.value("pkg/dry_run", True, bool))
            self.channels_edit.editingFinished.connect(self._save_prefs)
            self.force_pip.toggled.connect(lambda _=False: self._save_prefs())
            self.dry_run.toggled.connect(lambda _=False: self._save_prefs())

            irow = QtWidgets.QHBoxLayout()
            ilab = QtWidgets.QLabel()
            self._tr(ilab.setText, "pkg.install_label", ":")
            irow.addWidget(ilab)
            self.spec_edit = QtWidgets.QLineEdit()
            self._tr(self.spec_edit.setPlaceholderText, "pkg.install_placeholder")
            self.spec_edit.returnPressed.connect(self.on_install_spec)
            irow.addWidget(self.spec_edit, 1)
            b_inst = QtWidgets.QPushButton()
            self._tr(b_inst.setText, "pkg.install_btn")
            b_inst.setIcon(_btn_icon("install"))
            b_inst.clicked.connect(self.on_install_spec)
            self._pkg_btns.append(b_inst)
            irow.addWidget(b_inst)
            root.addLayout(irow)

            # --- PyPI search (exact-name info + web fallback) ---
            srow = QtWidgets.QHBoxLayout()
            slab = QtWidgets.QLabel()
            self._tr(slab.setText, "pkg.search_label", ":")
            srow.addWidget(slab)
            self.search_edit = QtWidgets.QLineEdit()
            self._tr(self.search_edit.setPlaceholderText, "pkg.search_placeholder")
            self.search_edit.returnPressed.connect(self.on_search_pypi)
            srow.addWidget(self.search_edit, 1)
            b_search = QtWidgets.QPushButton()
            self._tr(b_search.setText, "pkg.search_btn")
            b_search.setIcon(_btn_icon("probe"))
            b_search.clicked.connect(self.on_search_pypi)
            self._pkg_btns.append(b_search)
            srow.addWidget(b_search)
            b_searchweb = QtWidgets.QPushButton()
            self._tr(b_searchweb.setText, "pkg.search_web")
            b_searchweb.clicked.connect(self.on_search_web)
            srow.addWidget(b_searchweb)                  # opens a browser - never blocked by _busy
            root.addLayout(srow)

            self.search_result = QtWidgets.QLabel("")
            self.search_result.setWordWrap(True)
            self.search_result.setStyleSheet("color:#555;")
            self.b_search_install = QtWidgets.QPushButton()
            self._tr(self.b_search_install.setText, "pkg.install_btn")
            self.b_search_install.setIcon(_btn_icon("install"))
            self.b_search_install.clicked.connect(self.on_install_search_hit)
            self.b_search_install.setEnabled(False)
            self._search_hit = None                      # the last parsed PyPI info dict
            rrow = QtWidgets.QHBoxLayout()
            rrow.addWidget(self.search_result, 1)
            rrow.addWidget(self.b_search_install)
            root.addLayout(rrow)

            # --- requirements + cache + conflict-check toolbar ---
            toolrow = QtWidgets.QHBoxLayout()
            for key, slot in (("pkg.export_req", self.on_export_requirements),
                              ("pkg.install_req", self.on_install_requirements),
                              ("pkg.check", self.on_check),
                              ("pkg.cache_info", self.on_cache_info),
                              ("pkg.cache_purge", self.on_cache_purge),
                              ("pkg.copy_cmd", self.on_copy_command)):
                b = QtWidgets.QPushButton()
                self._tr(b.setText, key)
                _ico = {"pkg.export_req": "export", "pkg.install_req": "import"}.get(key)
                if _ico:
                    b.setIcon(_btn_icon(_ico))
                b.clicked.connect(slot)
                if key != "pkg.copy_cmd":                # copy works even mid-op (reads last argv)
                    self._pkg_btns.append(b)
                toolrow.addWidget(b)
            toolrow.addStretch(1)
            root.addLayout(toolrow)
            self._last_argv = None                       # for "copy last command"

            split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
            cbox = QtWidgets.QGroupBox()
            self._tr(cbox.setTitle, "pkg.common")
            cl = QtWidgets.QVBoxLayout(cbox)
            scroll = QtWidgets.QScrollArea()
            scroll.setWidgetResizable(True)
            inner = QtWidgets.QWidget()
            il = QtWidgets.QVBoxLayout(inner)
            for cat_key, items in packages.CURATED_CATEGORIES:
                hdr = QtWidgets.QLabel()
                self._tr(hdr.setText, cat_key)
                hdr.setStyleSheet("font-weight:bold; color:#37474f; margin-top:6px;")
                il.addWidget(hdr)
                for name, desc in items:
                    r = QtWidgets.QHBoxLayout()
                    cb = QtWidgets.QCheckBox(name)
                    dlab = QtWidgets.QLabel(desc)
                    dlab.setStyleSheet("color:#888;")
                    vlab = QtWidgets.QLabel("")
                    vlab.setStyleSheet("color:#2e7d32;")
                    r.addWidget(cb)
                    r.addWidget(dlab, 1)
                    r.addWidget(vlab)
                    il.addLayout(r)
                    self._curated.append((name, cb, vlab))
            il.addStretch(1)
            scroll.setWidget(inner)
            cl.addWidget(scroll)
            b_sel = QtWidgets.QPushButton()
            self._tr(b_sel.setText, "pkg.install_selected")
            b_sel.clicked.connect(self.on_install_curated)
            self._pkg_btns.append(b_sel)
            cl.addWidget(b_sel)
            split.addWidget(cbox)

            ibox = QtWidgets.QGroupBox()
            self._tr(ibox.setTitle, "pkg.installed")
            ily = QtWidgets.QVBoxLayout(ibox)

            frow = QtWidgets.QHBoxLayout()
            self.filter_edit = QtWidgets.QLineEdit()
            self._tr(self.filter_edit.setPlaceholderText, "pkg.filter_placeholder")
            self.filter_edit.textChanged.connect(lambda _="": self._render_table())
            frow.addWidget(self.filter_edit, 1)
            b_all = QtWidgets.QPushButton()
            self._tr(b_all.setText, "pkg.select_all")
            b_all.clicked.connect(lambda: self.table.selectAll())
            frow.addWidget(b_all)
            ily.addLayout(frow)

            self.table = QtWidgets.QTableWidget(0, 3)
            self._table_headers = ["name", "version", "latest"]
            self.table.setHorizontalHeaderLabels(self._table_headers)
            self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.table.horizontalHeader().setStretchLastSection(True)
            ily.addWidget(self.table)

            ihr = QtWidgets.QHBoxLayout()
            b_ref = QtWidgets.QPushButton()
            self._tr(b_ref.setText, "pkg.refresh")
            b_ref.setIcon(_btn_icon("rescan"))
            b_ref.clicked.connect(self.refresh_installed)
            b_out = QtWidgets.QPushButton()
            self._tr(b_out.setText, "pkg.outdated")
            b_out.clicked.connect(self.on_show_outdated)
            b_upout = QtWidgets.QPushButton()
            self._tr(b_upout.setText, "pkg.upgrade_outdated")
            b_upout.setIcon(_btn_icon("upgrade"))
            b_upout.clicked.connect(self.on_upgrade_outdated)
            b_det = QtWidgets.QPushButton()
            self._tr(b_det.setText, "pkg.details")
            b_det.clicked.connect(self.on_details)
            b_up = QtWidgets.QPushButton()
            self._tr(b_up.setText, "pkg.upgrade")
            b_up.setIcon(_btn_icon("upgrade"))
            b_up.clicked.connect(self.on_upgrade)
            b_un = QtWidgets.QPushButton()
            self._tr(b_un.setText, "pkg.uninstall")
            b_un.setIcon(_btn_icon("trash"))
            b_un.clicked.connect(self.on_uninstall)
            for b in (b_ref, b_out, b_upout, b_det, b_up, b_un):
                self._pkg_btns.append(b)
            for b in (b_ref, b_out, b_upout, b_det):
                ihr.addWidget(b)
            ihr.addStretch(1)
            ihr.addWidget(b_up)
            ihr.addWidget(b_un)
            ily.addLayout(ihr)

            self.detail = QtWidgets.QPlainTextEdit()
            self.detail.setReadOnly(True)
            self.detail.setMaximumHeight(96)
            self.detail.setStyleSheet("font-family:Consolas,Menlo,monospace; font-size:11px;")
            ily.addWidget(self.detail)
            split.addWidget(ibox)

            self._rows = []                              # last pip-list rows (for filter re-render)
            self._outdated = {}                          # name.lower() -> latest version
            root.addWidget(split, 1)

            self.log = QtWidgets.QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setStyleSheet("font-family:Consolas,Menlo,monospace; font-size:12px;")
            self.log.setMaximumHeight(150)
            root.addWidget(self.log)
            root.addWidget(_log_action_bar(self, self.log, "setup-ready-packages-log.txt"))

        def _python(self):
            return self.env_combo.currentData() or sys.executable

        def _target(self):
            t = self.env_combo.currentData(ROLE_TARGET)
            return t or envtype.classify_target("current", self._python(), conda_exe=self._conda_exe)

        def _backend(self):
            t = self._target()
            if getattr(self, "force_pip", None) is not None and self.force_pip.isChecked():
                return "pip"
            if t.backend != "pip" and t.conda_exe is None:      # fix F5: conda kind, no exe -> pip fallback
                return "pip"
            return t.backend

        def _save_prefs(self):
            st = QtCore.QSettings("setup-ready", "setup-ready")
            st.setValue("pkg/channels", self.channels_edit.text())
            st.setValue("pkg/force_pip", self.force_pip.isChecked())
            st.setValue("pkg/dry_run", self.dry_run.isChecked())

        # --- operations ---
        def _guard_mutating(self):
            """Hard-refuse a mutation against a base/shared env (conda base, system Python): a pip
            or conda install/uninstall/update there can break the environment itself, not just the
            packages in it. Returns False (and warns) when the CURRENT target must be refused."""
            t = self._target()
            if t.is_base or t.is_shared:
                QtWidgets.QMessageBox.warning(self, self._t("pkg.title"), self._t("pkg.warn_base"))
                return False
            return True

        def _confirm_pip_into_conda(self):
            """Ask before pip-installing into a conda-kind target (force-pip, or a conda env with
            no resolved conda/mamba exe): pip does not know about conda's package DB, so it can
            clobber conda-managed files and confuse the solver. Non-conda targets need no confirm."""
            t = self._target()
            if not t.kind.startswith("conda"):
                return True
            return QtWidgets.QMessageBox.question(
                self, self._t("pkg.title"),
                self._t("pkg.warn_pip_in_conda")) == QtWidgets.QMessageBox.Yes

        def _conda_mutate(self, kind, real_argv):
            """Dispatch a conda mutation (install/remove/update). If the dry-run preview toggle is
            on, run a "--dry-run --json" preview first and stash the REAL argv for a later
            confirm-then-apply; else apply directly. Regardless of the semantic op, the DISPATCH
            always goes out under one of two fixed kind names so ``_on_done`` can key off them:
            "conda-preview" for the preview run, and "conda-apply" for the real mutation (whether
            reached directly here or after the user confirms a rendered preview)."""
            self._pending_argv = real_argv
            if self.dry_run.isChecked():
                preview_argv = list(real_argv)
                if "--dry-run" not in preview_argv:
                    preview_argv.append("--dry-run")
                self._run("conda-preview", preview_argv)
            else:
                self._run("conda-apply", real_argv)

        def on_install_spec(self):
            from . import packages
            t, b = self._target(), self._backend()
            spec = self.spec_edit.text().strip()
            if not self._guard_mutating():
                return
            if b == "pip":
                if not packages.valid_spec(spec):
                    QtWidgets.QMessageBox.warning(self, self._t("pkg.title"),
                                                  self._t("pkg.invalid_spec"))
                    return
                if t.kind.startswith("conda") and not self._confirm_pip_into_conda():
                    return
                self._run("install", packages.pip_install_argv(self._python(), [spec], upgrade=True))
            else:
                if not packages.valid_conda_spec(spec):
                    QtWidgets.QMessageBox.warning(self, self._t("pkg.title"),
                                                  self._t("pkg.invalid_spec"))
                    return
                self._conda_mutate("install", packages.conda_install_argv(
                    t.conda_exe, [spec], name=t.name, prefix=t.prefix,
                    channels=self._chan_list()))

        def on_install_curated(self):
            from . import packages
            t, b = self._target(), self._backend()
            names = [n for (n, cb, _v) in self._curated if cb.isChecked()]
            if not self._require(names):
                return
            if not self._guard_mutating():
                return
            if b == "pip":
                if t.kind.startswith("conda") and not self._confirm_pip_into_conda():
                    return
                self._run("install", packages.pip_install_argv(self._python(), names, upgrade=True))
            else:
                self._conda_mutate("install", packages.conda_install_argv(
                    t.conda_exe, names, name=t.name, prefix=t.prefix,
                    channels=self._chan_list()))

        def on_upgrade(self):
            from . import packages
            t, b = self._target(), self._backend()
            names = self._selected_names()
            if not self._require(names):
                return
            if not self._guard_mutating():
                return
            if b == "pip":
                if t.kind.startswith("conda") and not self._confirm_pip_into_conda():
                    return
                self._run("install", packages.pip_install_argv(self._python(), names, upgrade=True))
            else:
                self._conda_mutate("update", packages.conda_update_argv(
                    t.conda_exe, names, name=t.name, prefix=t.prefix,
                    channels=self._chan_list()))

        def on_uninstall(self):
            from . import packages
            t, b = self._target(), self._backend()
            names = self._selected_names()
            if not self._require(names):
                return
            if not self._guard_mutating():
                return
            ok = QtWidgets.QMessageBox.question(
                self, self._t("pkg.uninstall"),
                self._t("pkg.confirm_uninstall", names=", ".join(names)))
            if ok != QtWidgets.QMessageBox.Yes:
                return
            if b == "pip":
                self._run("uninstall", packages.pip_uninstall_argv(self._python(), names))
            else:
                self._conda_mutate("uninstall", packages.conda_remove_argv(
                    t.conda_exe, names, name=t.name, prefix=t.prefix))

        def refresh_installed(self):
            from . import packages
            t, b = self._target(), self._backend()
            if b == "pip":
                self._run("list", packages.pip_list_argv(t.python_exe))
            else:
                self._run("conda-list", packages.conda_list_argv(
                    t.conda_exe, name=t.name, prefix=t.prefix))

        # --- env picker: browse for any interpreter ---
        def on_browse_python(self):
            import os
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, self._t("pkg.browse_python"))
            if not path:
                return
            base = os.path.basename(path).lower()
            if not (os.path.isfile(path) and base.startswith("python")):
                QtWidgets.QMessageBox.warning(self, self._t("pkg.title"),
                                              self._t("pkg.bad_python"))
                return
            for i in range(self.env_combo.count()):      # already listed -> just select it
                if self.env_combo.itemData(i) == path:
                    self.env_combo.setCurrentIndex(i)
                    return
            self.env_combo.addItem(f"custom: {path}  ({path})", path)
            self.env_combo.setCurrentIndex(self.env_combo.count() - 1)   # fires refresh_installed

        # --- PyPI search (exact-name info + web fallback) ---
        def on_search_pypi(self):
            from . import packages
            q = self.search_edit.text().strip()
            if not q or self._busy:
                return
            t, b = self._target(), self._backend()
            if b != "pip":
                self._search_hit = None
                self.b_search_install.setEnabled(False)
                self._run("conda-search", packages.conda_search_argv(
                    t.conda_exe, q, channels=self._chan_list()))
                return
            parent = self.parent()
            if parent is not None and getattr(parent, "_busy", False):
                self._log(self._t("pkg.doctor_busy"))
                return
            self._search_hit = None
            self.b_search_install.setEnabled(False)
            self._set_busy(True)
            self._log("$ GET " + packages.pypi_info_url(q))
            self._start_fetch(packages.pypi_info_url(q))

        def on_search_web(self):
            from . import packages
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl(packages.pypi_search_url(self.search_edit.text())))

        def on_install_search_hit(self):
            from . import packages
            if not self._search_hit:
                return
            self._run("install", packages.pip_install_argv(
                self._python(), [self._search_hit["name"]], upgrade=True))

        def _start_fetch(self, url):
            self._workers = [w for w in self._workers if w.isRunning()]
            w = FetchWorker(url, fetcher=self._fetcher)
            self._workers.append(w)
            w.done.connect(self._on_fetch_done)
            w.start()

        def _on_fetch_done(self, res):
            if self._closing:
                return
            from . import packages
            ok, text = res
            info = packages.parse_pypi_info(text) if ok else None
            if info and info["name"]:
                self._search_hit = info
                self.search_result.setText(self._t(
                    "pkg.search_hit", name=info["name"], version=info["version"],
                    summary=info["summary"]))
            else:
                self._search_hit = None
                self.search_result.setText(
                    self._t("pkg.search_miss", q=self.search_edit.text().strip()))
            self._set_busy(False)                        # re-enables Install iff there is a hit

        # --- requirements export / bulk install ---
        def on_export_requirements(self):
            from . import packages
            if self._busy:
                return
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, self._t("pkg.save_req"), "requirements.txt")
            if not path:
                return
            self._req_path = path
            self._run("freeze", packages.pip_freeze_argv(self._python()))

        def _write_requirements(self, text):
            path = getattr(self, "_req_path", None)
            if not path:
                return
            if not text.strip():
                self._log(self._t("pkg.req_empty"))
                return
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text if text.endswith("\n") else text + "\n")
                self._log(self._t("pkg.req_saved", path=path))
            except OSError as e:
                self._log(f"error: {e}")

        def on_install_requirements(self):
            import os
            from . import packages
            if self._busy:
                return
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, self._t("pkg.open_req"))
            if not path or not os.path.isfile(path):
                return
            self._run("install", packages.pip_install_req_argv(self._python(), path))

        # --- conflict check / cache / copy ---
        def on_check(self):
            from . import packages
            self._run("check", packages.pip_check_argv(self._python()))

        def on_cache_info(self):
            from . import packages
            t, b = self._target(), self._backend()
            if b == "pip":
                self._run("cache", packages.pip_cache_info_argv(self._python()))
            else:
                self._run("cache", packages.conda_clean_argv(t.conda_exe, dry_run=True))

        def on_cache_purge(self):
            from . import packages
            t, b = self._target(), self._backend()
            ok = QtWidgets.QMessageBox.question(self, self._t("pkg.cache_purge"),
                                                self._t("pkg.confirm_purge"))
            if ok != QtWidgets.QMessageBox.Yes:
                return
            if b == "pip":
                self._run("cache", packages.pip_cache_purge_argv(self._python()))
            else:
                self._run("cache", packages.conda_clean_argv(t.conda_exe))

        def on_copy_command(self):
            if not self._last_argv:
                return
            QtWidgets.QApplication.clipboard().setText(" ".join(self._last_argv))
            self._log(self._t("pkg.copied"))

        # --- outdated + details ---
        def on_show_outdated(self):
            from . import packages
            self._run("outdated", packages.pip_outdated_argv(self._python()))

        def on_upgrade_outdated(self):
            from . import packages
            t, b = self._target(), self._backend()
            if not self._outdated:
                self._log(self._t("pkg.no_outdated"))
                return
            names = sorted(self._outdated.keys())
            if not self._guard_mutating():
                return
            if b == "pip":
                if t.kind.startswith("conda") and not self._confirm_pip_into_conda():
                    return
                self._run("install", packages.pip_install_argv(self._python(), names, upgrade=True))
            else:
                self._conda_mutate("update", packages.conda_update_argv(
                    t.conda_exe, name=t.name, prefix=t.prefix,
                    channels=self._chan_list(), all=True))

        def on_details(self):
            from . import packages
            names = self._selected_names()
            if not names:
                return
            self._run("show", packages.pip_show_argv(self._python(), names[0]))

        def _show_details(self, text):
            from . import packages
            show = packages.parse_pip_show(text)
            if not show:
                self.detail.setPlainText((text or "").strip())
                return
            reqs = ", ".join(packages.show_requires(show)) or "-"
            lines = [
                f"{show.get('name', '')} {show.get('version', '')}".strip(),
                show.get("summary", ""),
                f"requires: {reqs}",
                f"required-by: {show.get('required-by', '') or '-'}",
                f"location: {show.get('location', '')}",
                f"home-page: {show.get('home-page', '')}",
            ]
            self.detail.setPlainText("\n".join(l for l in lines if l.strip()))

        def _require(self, names):
            if not names:
                QtWidgets.QMessageBox.information(self, self._t("pkg.title"),
                                                 self._t("pkg.none_selected"))
                return False
            return True

        def _selected_names(self):
            rows = sorted({i.row() for i in self.table.selectedIndexes()})
            return [self.table.item(r, 0).text() for r in rows if self.table.item(r, 0)]

        def _run(self, kind, argv):
            if self._lock_blocked():
                return
            self._cancelled = False              # each op starts fresh (Task 10 cancel handling)
            self._last_argv = argv               # remember for "copy last command"
            self.status.setText(self._t("pkg.solving") if str(kind).startswith("conda") else "")
            self._set_busy(True)
            self._start(kind, argv)

        def _on_done(self, res):
            if self._closing:
                return
            if self._cancelled:
                self._set_busy(False)
                return
            from . import packages
            kind, rc, text = res
            if kind == "list":
                self._populate_installed(text)
                self._set_busy(False)
            elif kind == "conda-list":
                rows = packages.parse_conda_list(text)
                self._rows = packages.conda_list_to_pip_rows(rows)
                inst = packages.installed_versions(self._rows)
                for name, _cb, vlab in self._curated:
                    vlab.setText(inst.get(name.lower(), ""))
                if packages.has_pip_packages(rows):
                    self._log(self._t("pkg.mixed_env"))
                self._render_table()
                self._set_busy(False)
            elif kind == "conda-preview":
                obj = packages.parse_conda_result(text)
                links, unlinks = packages.parse_conda_dry_run(obj)
                msg = "{}\n{}".format(
                    self._t("pkg.preview_install", items=", ".join(links) or "-"),
                    self._t("pkg.preview_remove", items=", ".join(unlinks) or "-"))
                if (QtWidgets.QMessageBox.question(self, self._t("pkg.preview_plan"), msg)
                        == QtWidgets.QMessageBox.Yes and self._pending_argv is not None):
                    argv = self._pending_argv
                    self._pending_argv = None
                    self._start("conda-apply", argv)      # keep _busy; apply for real
                else:
                    self._pending_argv = None
                    self._set_busy(False)
            elif kind == "conda-apply":
                ok = packages.conda_result_ok(packages.parse_conda_result(text))
                self._log(self._t("remedy.done") if ok else self._t("pkg.op_failed"))
                t = self._target()
                self._start("conda-list", packages.conda_list_argv(
                    t.conda_exe, name=t.name, prefix=t.prefix))
            elif kind == "conda-search":
                hits = packages.parse_conda_search(text)
                if hits:
                    name = next(iter(hits))
                    latest = hits[name][0]["version"] if hits[name] else "?"
                    self.search_result.setText("{} {} (conda)".format(name, latest))
                else:
                    self.search_result.setText(self._t("pkg.not_on_conda"))
                self._set_busy(False)
            elif kind == "outdated":
                out = packages.parse_pip_list(text)      # [{name,version(latest)}]
                self._outdated = {p["name"].lower(): p["version"] for p in out}
                if not self._outdated:
                    self._log(self._t("pkg.no_outdated"))
                self._render_table()
                self._set_busy(False)
            elif kind == "show":
                self._show_details(text)
                self._set_busy(False)
            elif kind in ("check", "cache"):
                self._log(text.strip() or f"(rc={rc})")
                self._set_busy(False)
            elif kind == "freeze":
                self._write_requirements(text)
                self._set_busy(False)
            else:                                        # install/uninstall -> refresh the list
                self._log(self._t("remedy.done") if rc == 0 else self._t("remedy.failed", rc=rc))
                self._start("list", packages.pip_list_argv(self._python()))

        def _populate_installed(self, text):
            from . import packages
            self._rows = packages.parse_pip_list(text)   # keep for filter re-render
            inst = packages.installed_versions(self._rows)
            for name, _cb, vlab in self._curated:
                vlab.setText(inst.get(name.lower(), ""))
            self._render_table()

        def _render_table(self):
            from . import packages
            rows = packages.filter_rows(self._rows, self.filter_edit.text())
            self.table.setRowCount(len(rows))
            for i, p in enumerate(rows):
                latest = self._outdated.get(p["name"].lower(), "")
                cells = [p["name"], p["version"], latest]
                for c, val in enumerate(cells):
                    it = QtWidgets.QTableWidgetItem(val)
                    if latest:                           # highlight outdated rows
                        it.setForeground(QtGui.QBrush(QtGui.QColor("#c62828")))
                    self.table.setItem(i, c, it)

        def _enable_controls(self, enabled):
            for w in (self.env_combo, self.spec_edit, self.search_edit, self.filter_edit,
                      self.force_pip, self.channels_edit, self.dry_run):
                w.setEnabled(enabled)
            for b in self._pkg_btns:
                b.setEnabled(enabled)
            for _n, cb, _v in self._curated:
                cb.setEnabled(enabled)
            # the search-hit Install button is only enabled when there is a hit AND we are idle
            self.b_search_install.setEnabled(enabled and self._search_hit is not None)
            self.b_cancel.setEnabled(not enabled)          # Cancel is live only while busy
            self.progress.setVisible(not enabled)

    _MIN_FREE_BYTES = 500 * 1024 * 1024      # 500 MB - a fresh env easily exceeds this

    class EnvironmentsDialog(_WorkerDialogMixin, QtWidgets.QDialog):
        """Environment lifecycle manager: create / clone / export / import / delete conda and venv
        environments. Inherits _WorkerDialogMixin (Task 12) for _t/_tr/retranslate/_populate_envs/
        _chan_list/_lock_blocked/_start/_set_busy/set_external_busy/_on_cancel/_log/reject/closeEvent
        - the SAME single-flight + cross-window lock as PackagesDialog, no copy-paste. This class
        adds only env-specific widgets, handlers, and the op-specific _run status. Venv delete runs
        off-thread via _FsWorker; _on_cancel/closeEvent are overridden to also drop the clone temp."""

        def __init__(self, lang="ko", parent=None, runner=None, env_lister=None,
                     auto_refresh=False, deleter=None):
            super().__init__(parent)
            self.lang = lang
            self._busy = False
            self._worker = None
            self._closing = False
            self._cancelled = False
            self._runner = runner            # PkgWorker subprocess seam
            self._deleter = deleter          # _FsWorker rmtree seam
            self._workers = []
            self._btns = []
            self._i18n = []                  # (apply) callables for live retranslation (mixin _tr)
            self._conda_exe = envtype.find_conda()
            self._last_argv = None
            self._clone_tmp = None           # temp requirements file for the venv-clone chain
            self._clone_base = None          # source interpreter for the venv-clone create step
            self._new_prefix = None          # prefix of the env being created (post-op validate)
            self._new_kind = None            # 'conda' | 'venv'
            self._delete_target = None
            self._export_path = None
            self._import_req = None

            def _env_runner(argv):
                try:
                    import subprocess
                    p = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                                       errors="replace", timeout=5, **winproc.no_window_kwargs())
                    return (p.returncode, p.stdout or "")
                except Exception:
                    return (1, "")
            self._env_runner = _env_runner
            # _default_env_lister comes from the mixin
            self._env_lister = env_lister if env_lister is not None else self._default_env_lister
            self._async_env_scan = env_lister is None    # only the real conda lister goes off-thread

            self.resize(620, 720)         # grouped sections stack vertically; give them room
            self._build()
            self._populate_envs()            # mixin

        def _build(self):
            root = QtWidgets.QVBoxLayout(self)
            self._tr(self.setWindowTitle, "pkg.envs")

            erow = QtWidgets.QHBoxLayout()
            elab = QtWidgets.QLabel()
            self._tr(elab.setText, "pkg.source_env", ":")
            erow.addWidget(elab)
            self.env_combo = QtWidgets.QComboBox()
            self.env_combo.setSizeAdjustPolicy(                # do not demand the full python-path width
                QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            self.env_combo.setMinimumContentsLength(22)
            erow.addWidget(self.env_combo, 1)
            root.addLayout(erow)

            # --- Create group: fields + venv/conda options + create buttons ---
            create_box = QtWidgets.QGroupBox()
            self._tr(create_box.setTitle, "pkg.group_create")
            cbl = QtWidgets.QVBoxLayout(create_box)
            form = QtWidgets.QGridLayout()
            form.setColumnStretch(1, 1)
            nlab = QtWidgets.QLabel()
            self._tr(nlab.setText, "pkg.env_name", ":")
            self.name_edit = QtWidgets.QLineEdit()
            plab = QtWidgets.QLabel()
            self._tr(plab.setText, "pkg.py_version", ":")
            self.pyver_edit = QtWidgets.QLineEdit("3.12")
            dlab = QtWidgets.QLabel()
            self._tr(dlab.setText, "pkg.target_dir", ":")
            self.dir_edit = QtWidgets.QLineEdit()
            b_dir = QtWidgets.QPushButton()
            self._tr(b_dir.setText, "pkg.browse")
            b_dir.clicked.connect(self._on_browse_dir)
            self._btns.append(b_dir)
            chan_lab = QtWidgets.QLabel()
            self._tr(chan_lab.setText, "pkg.channels", ":")
            self.channels_edit = QtWidgets.QLineEdit("conda-forge")
            form.addWidget(nlab, 0, 0)
            form.addWidget(self.name_edit, 0, 1, 1, 2)
            form.addWidget(plab, 1, 0)
            form.addWidget(self.pyver_edit, 1, 1, 1, 2)
            form.addWidget(dlab, 2, 0)
            form.addWidget(self.dir_edit, 2, 1)
            form.addWidget(b_dir, 2, 2)
            form.addWidget(chan_lab, 3, 0)
            form.addWidget(self.channels_edit, 3, 1, 1, 2)
            cbl.addLayout(form)
            self.system_site = QtWidgets.QCheckBox()
            self._tr(self.system_site.setText, "pkg.system_site")
            self.upgrade_deps = QtWidgets.QCheckBox()
            self._tr(self.upgrade_deps.setText, "pkg.upgrade_deps")
            self.without_pip = QtWidgets.QCheckBox()          # Task 14: venv --without-pip
            self._tr(self.without_pip.setText, "pkg.without_pip")
            copt = QtWidgets.QGridLayout()                    # 2-col grid so options wrap, not sprawl
            copt.addWidget(self.system_site, 0, 0)
            copt.addWidget(self.upgrade_deps, 0, 1)
            copt.addWidget(self.without_pip, 1, 0)
            copt.setColumnStretch(2, 1)
            cbl.addLayout(copt)
            cbtn = QtWidgets.QHBoxLayout()
            for key, slot in (("pkg.create_venv", self.on_create_venv),
                              ("pkg.create_conda", self.on_create_conda)):
                b = QtWidgets.QPushButton()
                self._tr(b.setText, key)
                b.setIcon(_btn_icon("create"))
                b.clicked.connect(slot)
                self._btns.append(b)
                cbtn.addWidget(b)
            cbtn.addStretch(1)
            cbl.addLayout(cbtn)
            root.addWidget(create_box)

            # --- Transfer group: clone / export / import + their options ---
            xfer_box = QtWidgets.QGroupBox()
            self._tr(xfer_box.setTitle, "pkg.group_transfer")
            xbl = QtWidgets.QVBoxLayout(xfer_box)
            xbtn = QtWidgets.QHBoxLayout()
            for key, slot in (("pkg.clone_env", self.on_clone),
                              ("pkg.export_env", self.on_export),
                              ("pkg.import_env", self.on_import)):
                b = QtWidgets.QPushButton()
                self._tr(b.setText, key)
                b.setIcon(_btn_icon({"pkg.clone_env": "clone", "pkg.export_env": "export",
                                     "pkg.import_env": "import"}[key]))
                b.clicked.connect(slot)
                self._btns.append(b)
                xbtn.addWidget(b)
            xbtn.addStretch(1)
            xbl.addLayout(xbtn)
            self.import_into = QtWidgets.QCheckBox()          # Task 19: pip install req into selected env
            self._tr(self.import_into.setText, "pkg.import_into_current")
            self.from_history = QtWidgets.QCheckBox()
            self._tr(self.from_history.setText, "pkg.from_history")
            self.no_builds = QtWidgets.QCheckBox()
            self._tr(self.no_builds.setText, "pkg.no_builds")
            self.no_builds.setChecked(True)
            self.prune = QtWidgets.QCheckBox()
            self._tr(self.prune.setText, "pkg.prune")
            xopt = QtWidgets.QGridLayout()
            xopt.addWidget(self.import_into, 0, 0)
            xopt.addWidget(self.from_history, 0, 1)
            xopt.addWidget(self.no_builds, 1, 0)
            xopt.addWidget(self.prune, 1, 1)
            xopt.setColumnStretch(2, 1)
            xbl.addLayout(xopt)
            root.addWidget(xfer_box)

            # --- Delete group (danger): typed-name confirm + delete ---
            del_box = QtWidgets.QGroupBox()
            self._tr(del_box.setTitle, "pkg.group_delete")
            dbl = QtWidgets.QVBoxLayout(del_box)
            clab = QtWidgets.QLabel()
            self._tr(clab.setText, "pkg.type_to_confirm", "")   # static reminder label
            clab.setWordWrap(True)
            dbl.addWidget(clab)
            drow = QtWidgets.QHBoxLayout()
            self.confirm_edit = QtWidgets.QLineEdit()
            self.b_delete = QtWidgets.QPushButton()
            self._tr(self.b_delete.setText, "pkg.delete_env")
            self.b_delete.setIcon(_btn_icon("trash"))
            self.b_delete.setProperty("danger", "true")         # theme-aware outlined-red danger button
            self.b_delete.clicked.connect(self.on_delete)
            self._btns.append(self.b_delete)
            drow.addWidget(self.confirm_edit, 1)
            drow.addWidget(self.b_delete)
            dbl.addLayout(drow)
            root.addWidget(del_box)

            self.b_cancel = QtWidgets.QPushButton()
            self._tr(self.b_cancel.setText, "pkg.cancel")
            self.b_cancel.clicked.connect(self._on_cancel)
            self.b_cancel.setEnabled(False)
            self.progress = QtWidgets.QProgressBar()
            self.progress.setRange(0, 0)
            self.progress.setVisible(False)
            self.status = QtWidgets.QLabel("")
            crow = QtWidgets.QHBoxLayout()
            crow.addWidget(self.b_cancel)
            crow.addWidget(self.progress, 1)
            root.addLayout(crow)
            root.addWidget(self.status)

            self.log = QtWidgets.QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setStyleSheet("font-family:Consolas,Menlo,monospace; font-size:12px;")
            self.log.setMaximumHeight(180)
            root.addWidget(self.log, 1)
            root.addWidget(_log_action_bar(self, self.log, "setup-ready-environments-log.txt"))

        # _populate_envs and _chan_list are inherited from _WorkerDialogMixin (Task 12).
        def _source_target(self):
            t = self.env_combo.currentData(ROLE_TARGET)
            if t is not None:
                return t
            py = self.env_combo.currentData()
            if not py:
                return None
            return envtype.classify_target("current", py, conda_exe=self._conda_exe)

        def _active_target_prefix(self):
            """Prefix of the env currently chosen as the install target in the SIBLING
            PackagesDialog (mediated by DoctorWindow._packages_target_prefix), or None when no
            packages dialog is open. Passed as selected_prefix to the delete guards so the env being
            installed into cannot be deleted out from under it (F-safety-3)."""
            p = self.parent()
            getter = getattr(p, "_packages_target_prefix", None)
            return getter() if callable(getter) else None

        def _default_venv_dir(self):
            """Default target folder for a new venv: $WORKON_HOME/<name>, else ~/.virtualenvs/<name>,
            else ./.venv. Prefills dir_edit when Create venv is clicked with a blank target."""
            name = self.name_edit.text().strip()
            workon = os.environ.get("WORKON_HOME")
            if workon and name:
                return os.path.join(workon, name)
            home = os.path.expanduser("~")
            if home and name:
                return os.path.join(home, ".virtualenvs", name)
            return os.path.join(os.getcwd(), ".venv")

        def _conda_root(self):
            if not self._conda_exe:
                return None
            return os.path.dirname(os.path.dirname(self._conda_exe))

        def _venv_roots(self):
            home = os.path.expanduser("~")
            roots = [os.path.join(home, ".virtualenvs"), os.path.join(home, "venvs"),
                     os.path.join(home, ".venvs")]
            if os.environ.get("WORKON_HOME"):
                roots.append(os.environ["WORKON_HOME"])
            return roots

        def _low_disk(self, path):
            import shutil as _sh
            p = os.path.abspath(path)
            while p and not os.path.isdir(p):            # walk up to the nearest existing ancestor
                parent = os.path.dirname(p)
                if parent == p:
                    break
                p = parent
            try:
                return _sh.disk_usage(p).free < _MIN_FREE_BYTES
            except OSError:
                return False

        def _confirm_low_disk(self, path):
            return QtWidgets.QMessageBox.question(
                self, self._t("pkg.envs"), self._t("pkg.low_disk")) == QtWidgets.QMessageBox.Yes

        def _on_browse_dir(self):
            d = QtWidgets.QFileDialog.getExistingDirectory(self, self._t("pkg.target_dir"))
            if d:
                self.dir_edit.setText(d)

        def _select_prefix(self, py):
            target = envtype._norm(os.path.realpath(py))
            for i in range(self.env_combo.count()):
                data = self.env_combo.itemData(i)
                if data and envtype._norm(os.path.realpath(data)) == target:
                    self.env_combo.setCurrentIndex(i)
                    return

        def _cleanup_clone_tmp(self):
            tmp = self._clone_tmp
            self._clone_tmp = None
            if tmp:
                try:
                    os.remove(tmp)
                except OSError:
                    pass

        # --- feature handlers are added by later tasks; stubs raise nothing here ---
        def on_create_venv(self):
            from . import packages
            base_t = self._source_target()
            if base_t is None:
                return
            base_py = base_t.python_exe
            if not base_py or not os.path.isfile(base_py):      # F-B.2: base interpreter must exist
                QtWidgets.QMessageBox.warning(self, self._t("pkg.create_venv"),
                                              self._t("pkg.no_python"))
                return
            target_dir = self.dir_edit.text().strip()
            if not target_dir:                                  # F-B.2: prefill a sane default
                target_dir = self._default_venv_dir()
                self.dir_edit.setText(target_dir)
            if not target_dir:
                QtWidgets.QMessageBox.warning(self, self._t("pkg.create_venv"),
                                              self._t("pkg.need_target_dir"))
                return
            ok, key = envtype.target_dir_ok_for_create(target_dir)
            if not ok:
                QtWidgets.QMessageBox.warning(self, self._t("pkg.create_venv"), self._t(key))
                return
            parent = os.path.dirname(os.path.abspath(target_dir)) or "."
            anc = parent                                        # F-B.2: nearest existing ancestor
            while anc and not os.path.isdir(anc):
                up = os.path.dirname(anc)
                if up == anc:
                    break
                anc = up
            if anc and not os.access(anc, os.W_OK):
                QtWidgets.QMessageBox.warning(self, self._t("pkg.create_venv"),
                                              self._t("pkg.dir_not_writable"))
                return
            if envtype._norm(envtype._venv_python(target_dir)) == envtype._norm(base_py):
                QtWidgets.QMessageBox.warning(self, self._t("pkg.create_venv"),
                                              self._t("pkg.same_as_base"))
                return
            if self._low_disk(target_dir) and not self._confirm_low_disk(target_dir):
                return
            self._new_prefix = target_dir
            self._new_kind = "venv"
            self._run("venv-create", packages.venv_create_argv(
                base_py, target_dir,
                system_site=self.system_site.isChecked(),
                upgrade_deps=self.upgrade_deps.isChecked(),
                with_pip=not self.without_pip.isChecked()))

        def on_create_conda(self):
            from . import packages
            src = self._source_target()
            conda_exe = (src.conda_exe if src and src.conda_exe else self._conda_exe)
            if not conda_exe:
                QtWidgets.QMessageBox.warning(self, self._t("pkg.create_conda"),
                                              self._t("pkg.no_conda"))
                return
            name = self.name_edit.text().strip()
            pyver = self.pyver_edit.text().strip()
            if not packages.valid_env_name(name):
                QtWidgets.QMessageBox.warning(self, self._t("pkg.create_conda"),
                                              self._t("pkg.bad_env_name"))
                return
            if not packages.valid_python_version(pyver):          # ALWAYS pin python (Task 16 fix)
                QtWidgets.QMessageBox.warning(self, self._t("pkg.create_conda"),
                                              self._t("pkg.bad_py_version"))
                return
            prefix = envtype.conda_prefix_for_name(conda_exe, name)
            existing = {os.path.basename(p).lower() for p in self._env_lister()}
            if name.lower() in existing or os.path.isdir(prefix):
                QtWidgets.QMessageBox.warning(self, self._t("pkg.create_conda"),
                                              self._t("pkg.env_exists"))
                return
            ok, key = envtype.target_dir_ok_for_create(prefix)   # F-safety-4: guard the -p path too
            if not ok:
                QtWidgets.QMessageBox.warning(self, self._t("pkg.create_conda"), self._t(key))
                return
            if self._low_disk(prefix) and not self._confirm_low_disk(prefix):
                return
            self._new_prefix = prefix
            self._new_kind = "conda"
            self._run("conda-create", packages.conda_create_argv(
                conda_exe, name=name, python=pyver, specs=["pip"],
                channels=self._chan_list()))

        def on_clone(self):
            import tempfile
            from . import packages
            src = self._source_target()
            if src is None:
                return
            if src.kind.startswith("conda"):
                conda_exe = src.conda_exe or self._conda_exe
                if not conda_exe:
                    QtWidgets.QMessageBox.warning(self, self._t("pkg.clone_env"),
                                                  self._t("pkg.no_conda"))
                    return
                dst = self.name_edit.text().strip()
                if not packages.valid_env_name(dst):
                    QtWidgets.QMessageBox.warning(self, self._t("pkg.clone_env"),
                                                  self._t("pkg.bad_env_name"))
                    return
                prefix = envtype.conda_prefix_for_name(conda_exe, dst)
                existing = {os.path.basename(p).lower() for p in self._env_lister()}
                if dst.lower() in existing or os.path.isdir(prefix):
                    QtWidgets.QMessageBox.warning(self, self._t("pkg.clone_env"),
                                                  self._t("pkg.env_exists"))
                    return
                if self._low_disk(prefix) and not self._confirm_low_disk(prefix):
                    return
                self._new_prefix = prefix
                self._new_kind = "conda"
                self._run("conda-clone", packages.conda_create_argv(
                    conda_exe, name=dst, clone=(src.name or src.prefix)))
            else:
                target_dir = self.dir_edit.text().strip()
                if not target_dir:
                    QtWidgets.QMessageBox.warning(self, self._t("pkg.clone_env"),
                                                  self._t("pkg.need_target_dir"))
                    return
                ok, key = envtype.target_dir_ok_for_create(target_dir)
                if not ok:
                    QtWidgets.QMessageBox.warning(self, self._t("pkg.clone_env"), self._t(key))
                    return
                if self._low_disk(target_dir) and not self._confirm_low_disk(target_dir):
                    return
                if self._lock_blocked():               # check BEFORE mkstemp so a refused op leaves
                    return                             # no orphaned temp requirements file
                fd, tmp = tempfile.mkstemp(suffix=".txt", prefix="kl-clone-")
                os.close(fd)
                self._clone_tmp = tmp
                self._clone_base = src.python_exe
                self._new_prefix = target_dir
                self._new_kind = "venv"
                self._run("venv-clone-freeze", packages.pip_freeze_argv(src.python_exe))

        def on_export(self):
            from . import packages
            if self._busy:
                return
            src = self._source_target()
            if src is None:
                return
            default = "environment.yml" if src.kind.startswith("conda") else "requirements.txt"
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, self._t("pkg.export_env"), default)
            if not path:
                return
            self._export_path = path
            if src.kind.startswith("conda"):
                if self.from_history.isChecked():
                    self._log(self._t("pkg.from_history_warn"))   # pkg.from_history drops pip
                self._run("conda-export", packages.conda_env_export_argv(
                    src.conda_exe, name=src.name, prefix=src.prefix,
                    from_history=self.from_history.isChecked(),
                    no_builds=self.no_builds.isChecked()), status="pkg.exporting")
            else:
                self._run("venv-export", packages.pip_freeze_argv(src.python_exe),
                          status="pkg.exporting")

        def on_import(self):
            from . import packages
            if self._busy:
                return
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, self._t("pkg.import_env"))
            if not path or not os.path.isfile(path):
                return
            is_yaml = path.lower().endswith((".yml", ".yaml"))
            if is_yaml:
                conda_exe = self._conda_exe
                if not conda_exe:
                    QtWidgets.QMessageBox.warning(self, self._t("pkg.import_env"),
                                                  self._t("pkg.no_conda"))
                    return
                name = self.name_edit.text().strip()
                existing = {os.path.basename(p).lower() for p in self._env_lister()}
                prefix = envtype.conda_prefix_for_name(conda_exe, name) if name else None
                if name and (name.lower() in existing
                             or (prefix and os.path.isdir(prefix))):
                    if self.prune.isChecked() and QtWidgets.QMessageBox.question(
                            self, self._t("pkg.import_env"),
                            self._t("pkg.prune_warn")) != QtWidgets.QMessageBox.Yes:
                        return
                    self._new_prefix = prefix
                    self._new_kind = "conda"
                    self._run("conda-import-update", packages.conda_env_update_argv(
                        conda_exe, path, name=name, prune=self.prune.isChecked()))
                else:
                    self._new_prefix = prefix       # may be None when YAML names the env
                    self._new_kind = "conda"
                    self._run("conda-import", packages.conda_env_create_file_argv(
                        conda_exe, path, name=(name or None)))
            else:
                src = self._source_target()
                if src is None:
                    return
                if self.import_into.isChecked():        # F-B.2: install req into the SELECTED env
                    if not src.python_exe or not os.path.isfile(src.python_exe):
                        QtWidgets.QMessageBox.warning(self, self._t("pkg.import_env"),
                                                      self._t("pkg.no_python"))
                        return
                    self._import_req = path
                    self._run("req-install",
                              packages.pip_install_req_argv(src.python_exe, path))
                    return
                target_dir = self.dir_edit.text().strip()
                if not target_dir:
                    QtWidgets.QMessageBox.warning(self, self._t("pkg.import_env"),
                                                  self._t("pkg.need_target_dir"))
                    return
                ok, key = envtype.target_dir_ok_for_create(target_dir)
                if not ok:
                    QtWidgets.QMessageBox.warning(self, self._t("pkg.import_env"), self._t(key))
                    return
                if self._low_disk(target_dir) and not self._confirm_low_disk(target_dir):
                    return
                self._import_req = path
                self._new_prefix = target_dir
                self._new_kind = "venv"
                self._run("venv-import-create", packages.venv_create_argv(
                    src.python_exe, target_dir))

        def on_delete(self):
            from . import packages
            t = self._source_target()
            if t is None:
                return
            if t.kind.startswith("conda"):
                if not t.conda_exe:                         # F-safety-2: never argv[0]=None on delete
                    QtWidgets.QMessageBox.warning(self, self._t("pkg.delete_env"),
                                                  self._t("pkg.no_conda"))
                    return
                ok, key = envtype.can_delete_conda(
                    t.prefix, t.name, conda_root=self._conda_root(),
                    running_prefix=sys.prefix, selected_prefix=self._active_target_prefix())
            else:
                ok, key = envtype.can_delete_venv(
                    t.prefix, running_prefix=sys.prefix, base_prefix=sys.base_prefix,
                    selected_prefix=self._active_target_prefix(), venv_roots=self._venv_roots(),
                    project_dir=os.getcwd())
            if not ok:
                QtWidgets.QMessageBox.warning(self, self._t("pkg.delete_env"), self._t(key))
                return
            basename = os.path.basename((t.prefix or "").rstrip("/\\"))
            typed = self.confirm_edit.text()
            if os.name == "nt":
                match = bool(typed) and envtype._norm(typed) == envtype._norm(basename)
            else:
                match = bool(typed) and typed == basename
            if not match:
                QtWidgets.QMessageBox.warning(self, self._t("pkg.delete_env"),
                                              self._t("pkg.type_to_confirm", name=basename))
                return
            if QtWidgets.QMessageBox.question(
                    self, self._t("pkg.delete_env"),
                    self._t("pkg.confirm_delete", name=basename)) != QtWidgets.QMessageBox.Yes:
                return
            if t.kind.startswith("conda"):
                self._run("conda-delete", packages.conda_env_remove_argv(
                    t.conda_exe, name=t.name, prefix=t.prefix), status="pkg.deleting")
            else:
                self._start_delete(t.prefix)

        # --- op dispatch; _start/_set_busy/set_external_busy/_log/reject come from the mixin ---
        def _run(self, kind, argv, status="pkg.creating"):
            # single-flight + cross-window lock live in the mixin (_lock_blocked); status is
            # op-specific (pkg.creating / pkg.exporting / pkg.deleting) so the label is honest.
            if self._lock_blocked():
                return
            self._cancelled = False
            self._last_argv = argv
            self.status.setText(self._t(status))
            self._set_busy(True)
            self._start(kind, argv)

        def _on_done(self, res):
            if self._closing:
                return
            if self._cancelled:
                self._cleanup_clone_tmp()
                self._set_busy(False)
                return
            from . import packages
            kind, rc, text = res
            if kind == "validate":
                new_py = envtype.resolve_new_python(self._new_prefix, self._new_kind)
                if rc == 0 and os.path.isfile(new_py):
                    self._log(self._t("pkg.create_done"))
                    self._populate_envs()
                    self._select_prefix(new_py)
                    self._sync_parent_picker()          # push the new env to the main-window picker
                    self._set_busy(False)
                else:
                    self._log(self._t("pkg.validate_failed"))
                    self._log(text)
                    self._set_busy(False)
                    self._offer_delete_partial()      # F-B.2: validation failed -> offer cleanup
            elif kind == "venv-create":
                if rc == 0:
                    self._start("validate", envtype.verify_python_argv(
                        envtype.resolve_new_python(self._new_prefix, self._new_kind)))
                else:
                    self._log(self._t("pkg.op_failed"))
                    self._set_busy(False)
                    self._offer_delete_partial()      # F-B.2: create-failure recovery
            elif kind in ("conda-create", "conda-clone"):
                ok = packages.conda_result_ok(packages.parse_conda_result(text))  # NOT rc
                if ok:
                    self._start("validate", envtype.verify_python_argv(
                        envtype.resolve_new_python(self._new_prefix, self._new_kind)))
                else:
                    self._log(self._t("pkg.op_failed"))
                    self._set_busy(False)
                    self._offer_delete_partial()            # F-B.2 create-failure recovery
            elif kind == "conda-delete":
                ok = packages.conda_result_ok(packages.parse_conda_result(text))
                self._log(self._t("pkg.delete_done") if ok else self._t("pkg.op_failed"))
                self._populate_envs()
                if self.env_combo.count():
                    self.env_combo.setCurrentIndex(0)     # fall back to 'current'
                self._set_busy(False)
            elif kind == "venv-clone-freeze":
                if rc != 0:
                    self._cleanup_clone_tmp()
                    self._log(self._t("pkg.op_failed"))
                    self._set_busy(False)
                    return
                body = packages.extract_freeze_body(text)   # F-critical-1: drop "$ cmd" echo/banner
                try:
                    _atomic_write_text(self._clone_tmp, body)
                except OSError as e:
                    self._cleanup_clone_tmp()
                    self._log("error: {}".format(e))
                    self._set_busy(False)
                    return
                if any(ln.strip().startswith(("-e ", "git+", "hg+", "svn+"))
                       or " @ " in ln or ln.strip().endswith(".whl")
                       for ln in body.splitlines()):
                    self._log(self._t("pkg.freeze_warn"))
                self._start("venv-clone-create", packages.venv_create_argv(
                    self._clone_base, self._new_prefix))
            elif kind == "venv-clone-create":
                if rc != 0:
                    self._cleanup_clone_tmp()
                    self._log(self._t("pkg.op_failed"))
                    self._set_busy(False)
                    self._offer_delete_partial()            # F-B.2 create-failure recovery
                    return
                new_py = envtype.resolve_new_python(self._new_prefix, "venv")
                self._start("venv-clone-install", packages.pip_install_req_argv(
                    new_py, self._clone_tmp))
            elif kind == "venv-clone-install":
                self._cleanup_clone_tmp()
                if rc == 0:
                    self._start("validate", envtype.verify_python_argv(
                        envtype.resolve_new_python(self._new_prefix, self._new_kind)))
                else:
                    self._log(self._t("pkg.op_failed"))
                    self._set_busy(False)
                    self._offer_delete_partial()            # F-B.2 create-failure recovery
            elif kind in ("conda-export", "venv-export"):
                body = (packages.extract_yaml_body(text) if kind == "conda-export"
                        else packages.extract_freeze_body(text))   # F-critical-1: strip echo/banner
                if not body.strip():
                    self._log(self._t("pkg.req_empty"))
                    self._set_busy(False)
                    return
                try:
                    _atomic_write_text(self._export_path, body)
                    self._log(self._t("pkg.req_saved", path=self._export_path))
                except OSError as e:
                    self._log("error: {}".format(e))
                self._set_busy(False)
            elif kind in ("conda-import", "conda-import-update"):
                ok = rc == 0 or packages.conda_result_ok(packages.parse_conda_result(text))
                if ok and self._new_prefix:
                    self._start("validate", envtype.verify_python_argv(
                        envtype.resolve_new_python(self._new_prefix, self._new_kind)))
                else:
                    self._log(self._t("pkg.create_done") if ok else self._t("pkg.op_failed"))
                    self._populate_envs()
                    self._set_busy(False)
            elif kind == "venv-import-create":
                if rc != 0:
                    self._log(self._t("pkg.op_failed"))
                    self._set_busy(False)
                    self._offer_delete_partial()            # F-B.2 create-failure recovery
                    return
                new_py = envtype.resolve_new_python(self._new_prefix, "venv")
                self._start("venv-import-install", packages.pip_install_req_argv(
                    new_py, self._import_req))
            elif kind == "venv-import-install":
                if rc == 0:
                    self._start("validate", envtype.verify_python_argv(
                        envtype.resolve_new_python(self._new_prefix, self._new_kind)))
                else:
                    self._log(self._t("pkg.op_failed"))
                    self._set_busy(False)
                    self._offer_delete_partial()            # F-B.2 create-failure recovery
            elif kind == "req-install":                     # F-B.2: installed into the SELECTED env
                self._log(self._t("pkg.create_done") if rc == 0 else self._t("pkg.op_failed"))
                self._populate_envs()
                self._sync_parent_picker()
                self._set_busy(False)
            else:
                # a lifecycle kind with no branch must NOT silently pass; log + release.
                self._log("{}: rc={}".format(kind, rc))
                self._set_busy(False)

        def _offer_delete_partial(self):
            """F-B.2 create-failure recovery: after a failed create/clone/import (or a failed
            post-op validate), offer the SAME guarded delete for the half-built env. Uses the
            delete guards (can_delete_venv/can_delete_conda), so a base/active/unsafe target is
            still refused. Called only when not busy (the failing branch already released the lock)."""
            from . import packages
            prefix = self._new_prefix
            if not prefix:
                return
            if QtWidgets.QMessageBox.question(
                    self, self._t("pkg.delete_env"),
                    self._t("pkg.offer_delete_partial")) != QtWidgets.QMessageBox.Yes:
                return
            if self._new_kind == "conda":
                if not self._conda_exe:
                    return
                ok, _key = envtype.can_delete_conda(
                    prefix, os.path.basename(prefix.rstrip("/\\")), conda_root=self._conda_root(),
                    running_prefix=sys.prefix, selected_prefix=self._active_target_prefix())
                if ok:
                    self._run("conda-delete", packages.conda_env_remove_argv(
                        self._conda_exe, prefix=prefix), status="pkg.deleting")
            else:
                ok, _key = envtype.can_delete_venv(
                    prefix, running_prefix=sys.prefix, base_prefix=sys.base_prefix,
                    selected_prefix=self._active_target_prefix(), venv_roots=self._venv_roots(),
                    project_dir=os.getcwd())
                if ok:
                    self._start_delete(prefix)

        # --- venv-delete worker plumbing (used by _offer_delete_partial AND on_delete in Task 16) ---
        def _start_delete(self, target):
            # venv delete runs off-thread via _FsWorker (shutil.rmtree). rmtree is UNCANCELLABLE, so
            # b_cancel is force-disabled here (F-safety-4) - the UI must not pretend it can stop it.
            if self._lock_blocked():
                return
            self._cancelled = False                    # reset like _run: a stale True from a prior
                                                        # cancelled op must not swallow this result
            self._delete_target = target
            self._last_argv = ["rmtree", target]
            self.status.setText(self._t("pkg.deleting"))
            self._set_busy(True)
            self.b_cancel.setEnabled(False)            # rmtree cannot be cancelled - keep it disabled
            self._workers = [w for w in self._workers if w.isRunning()]
            w = _FsWorker(target, deleter=self._deleter)
            self._workers.append(w)
            w.done.connect(self._on_delete_done)
            w.start()

        def _sync_parent_picker(self):
            """Tell the main window to refresh its env picker (and mirror the current target) after a
            create/clone/import/delete, so a newly made env shows up there without a reopen."""
            fn = getattr(self.parent(), "_sync_env_picker", None)
            if callable(fn):
                fn(self.env_combo.currentData())

        def _on_delete_done(self, res):
            if self._closing:
                return
            if self._cancelled:                        # defensive: mirror _on_done (Task 16 fix)
                self._set_busy(False)                  # rmtree already ran - never strand the lock
                return
            ok, detail = res
            self._log(self._t("pkg.delete_done") if ok
                      else self._t("pkg.delete_failed", detail=detail))
            self._populate_envs()                      # mixin
            if self.env_combo.count():
                self.env_combo.setCurrentIndex(0)      # never leave the picker on a deleted prefix
            self._sync_parent_picker()                 # the deleted env must leave the main picker too
            self._set_busy(False)

        def _enable_controls(self, enabled):
            for w in (self.env_combo, self.name_edit, self.pyver_edit, self.dir_edit,
                      self.confirm_edit, self.system_site, self.upgrade_deps, self.without_pip,
                      self.import_into, self.from_history, self.no_builds, self.prune,
                      self.channels_edit):
                w.setEnabled(enabled)
            for b in self._btns:
                b.setEnabled(enabled)
            self.b_cancel.setEnabled(not enabled)
            self.progress.setVisible(not enabled)

        def _on_cancel(self):
            # the mixin sets _cancelled, cancels the PkgWorker (tree-kill), and logs pkg.cancelled;
            # the venv-delete _FsWorker is uncancellable and its b_cancel is kept disabled (Task 16).
            super()._on_cancel()
            self._cleanup_clone_tmp()             # drop the venv-clone temp requirements file

        def closeEvent(self, event):
            super().closeEvent(event)             # mixin: cancel/wait workers + release the lock
            self._cleanup_clone_tmp()             # then drop the venv-clone temp

    def _clear_layout(layout, keep_first=0):
        while layout.count() > keep_first:
            item = layout.takeAt(keep_first)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _check_by_name(report, name):
        for c in report.checks:
            if c.name == name:
                return c
        return None

    def _remedy_cmd_text(rem):
        """A human-readable command for the confirm dialog / tooltip (technical, untranslated)."""
        if rem.argv:
            return " ".join(rem.argv)
        if rem.copy_text:
            return rem.copy_text
        if rem.kind == remedies.VENV_LABEL:
            return (f"python3.12 -m venv {remedies.LABEL_VENV_DIR} && "
                    f"{remedies.LABEL_VENV_DIR}/pip install " + " ".join(remedies.LABEL_STACK))
        if rem.kind == remedies.CONDA_ENV:
            conda = rem.conda_exe or "conda"
            cap = "" if _is_micromamba(conda) else "--no-capture-output "
            return (f"{conda} create -y -n {remedies.LABEL_CONDA_ENV} python=3.12 pip && "
                    f"{conda} run {cap}-n {remedies.LABEL_CONDA_ENV} "
                    f"python -m pip install " + " ".join(remedies.LABEL_STACK))
        if rem.url:
            return rem.url
        if rem.settings_uri:
            return rem.settings_uri
        return ""

    def _esc(s):
        return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))

    def _now():
        import time
        return time.strftime("%H:%M:%S")

    def _theme_mode(app):
        """'light' or 'dark'. An explicit user override (View > Theme, persisted as ui/theme) wins;
        otherwise follow the OS color scheme (Qt 6.5+), falling back to window luminance. Read from
        styleHints (OS-level), NOT our overridden palette, so re-applying is stable."""
        from . import theme
        override = QtCore.QSettings("setup-ready", "setup-ready").value("ui/theme", "auto")
        if override in ("light", "dark"):
            return override
        try:
            scheme = app.styleHints().colorScheme()
            if scheme == QtCore.Qt.ColorScheme.Dark:
                return "dark"
            if scheme == QtCore.Qt.ColorScheme.Light:
                return "light"
        except Exception:
            pass
        rgb = app.palette().color(QtGui.QPalette.Window).getRgb()[:3]
        return theme.detect_mode(rgb)

    def _apply_theme(app):
        """Apply the app-wide stylesheet + palette for the current OS mode. Idempotent."""
        from . import theme
        mode = _theme_mode(app)
        roles = {
            "Window": QtGui.QPalette.Window, "WindowText": QtGui.QPalette.WindowText,
            "Base": QtGui.QPalette.Base, "AlternateBase": QtGui.QPalette.AlternateBase,
            "Text": QtGui.QPalette.Text, "Button": QtGui.QPalette.Button,
            "ButtonText": QtGui.QPalette.ButtonText, "Highlight": QtGui.QPalette.Highlight,
            "HighlightedText": QtGui.QPalette.HighlightedText,
            "ToolTipBase": QtGui.QPalette.ToolTipBase, "ToolTipText": QtGui.QPalette.ToolTipText,
            "PlaceholderText": QtGui.QPalette.PlaceholderText,
        }
        pal = app.palette()
        for name, hexv in theme.palette(mode).items():
            pal.setColor(roles[name], QtGui.QColor(hexv))
        app.setPalette(pal)
        app.setStyleSheet(theme.qss(mode))
        return mode

    def _render_svg(svg_str, size):
        """Render an SVG string to a crisp QPixmap at `size` px (device-pixel aware)."""
        from PySide6.QtSvg import QSvgRenderer
        data = QtCore.QByteArray(svg_str.encode("utf-8"))
        r = QSvgRenderer(data)
        dpr = 2.0
        px = QtGui.QPixmap(int(size * dpr), int(size * dpr))
        px.setDevicePixelRatio(dpr)
        px.fill(QtCore.Qt.transparent)
        p = QtGui.QPainter(px)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r.render(p, QtCore.QRectF(0, 0, size, size))
        p.end()
        return px

    def _svg_icon(name, color, size=20):
        from . import icons
        return QtGui.QIcon(_render_svg(icons.svg(name, color), size))

    def _btn_icon(name, size=16):
        """A vector button icon stroked in the current mode's text color (dialogs are opened fresh,
        so binding at build time is enough - no live recolor needed for a transient dialog)."""
        from . import theme
        app = QtWidgets.QApplication.instance()
        col = theme.token("text", _theme_mode(app) if app is not None else "light")
        return _svg_icon(name, col, size)

    def _status_pixmap(sev, color, size=16):
        from . import icons
        return _render_svg(icons.svg(sev, color), size)

    _ICON_CACHE = {}

    def _app_icon():
        """The window/app icon: an accent rounded square with a white ECG pulse line. Cached."""
        if "icon" in _ICON_CACHE:
            return _ICON_CACHE["icon"]
        from . import icons, theme
        icon = QtGui.QIcon(_render_svg(icons.app_logo_svg(theme.ACCENT["light"]), 64))
        _ICON_CACHE["icon"] = icon
        return icon


def main(argv=None):
    """Console-script / ``--gui`` entry. Returns a process exit code.

    ``--self-check`` builds the QApplication + main window offscreen and exits 0 without
    entering the event loop or starting a scan - a headless smoke test that a frozen bundle
    can actually load Qt/shiboken and construct its UI (used by the release build's CI)."""
    if not _HAVE_QT:
        print("the doctor GUI needs PySide6: pip install 'setup-ready[gui]'", file=sys.stderr)
        return 1
    args = sys.argv[1:] if argv is None else list(argv)
    self_check = "--self-check" in args
    if self_check:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if QtWidgets.QApplication.instance() is None:        # rounding policy must precede the app
        QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
        [sys.argv[0]] if self_check else sys.argv)   # keep Qt from parsing --self-check
    app.setStyle("Fusion")
    app.setWindowIcon(_app_icon())
    _apply_theme(app)
    win = DoctorWindow()
    if self_check:                # constructed Qt + window with no display and no scan thread:
        win.close()               # the bundle loads and the UI builds - that is the smoke test
        return 0
    win.show()
    win.rescan()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
