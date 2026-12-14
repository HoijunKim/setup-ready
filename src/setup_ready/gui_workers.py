"""Off-UI-thread QThread workers for the desktop GUI: scans, streamed subprocesses (remedies,
self-tests, pip/conda ops), HTTP fetches, venv deletion and conda-env discovery.
"""
from __future__ import annotations

import sys
from typing import Any

from PySide6 import QtCore

from . import i18n, remedies, winproc
from .gui_model import _find_py312, _rmtree_venv, _terminate_tree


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
        popen_kw: dict[str, Any] = {}
        if sys.platform == "win32":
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
            for ln in self._proc.stdout or ():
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
        create, install = remedies.venv_label_steps(py312)
        rc = self._stream(create)
        if rc != 0 or self._cancelled:
            return rc or 1
        rc = self._stream(install)
        if rc == 0:
            self.line.emit(i18n.tr("remedy.venv_ready", self.lang,
                                   dir=remedies.label_venv_dir(), py=install[0]))
        return rc

    def _run_conda_label(self):
        conda = self.remedy.conda_exe or "conda"     # full path when conda is off-PATH
        create, install = remedies.conda_label_steps(conda)
        # The create is best-effort - an already-existing env makes it fail harmlessly and the
        # install below still runs into that env, so the remedy is safely re-runnable. Success
        # is judged by the install rc (`python -m pip` targets the env's own pip).
        self._stream(create)
        if self._cancelled:
            return 1
        rc = self._stream(install)
        if rc == 0:
            self.line.emit(i18n.tr("remedy.conda_ready", self.lang,
                                   env=remedies.LABEL_CONDA_ENV))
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
                with urllib.request.urlopen(self.url, timeout=8) as r:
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
            ok, detail = False, f"{type(e).__name__}: {e}"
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
