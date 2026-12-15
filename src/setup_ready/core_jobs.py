"""Background jobs shared by the desktop and terminal UIs.

A job is a streamed subprocess or a Python callable that runs on a worker thread. The runner:

- streams each output line as a ``job.line`` event and keeps a captured copy;
- cancels the whole process tree (a ``conda run`` wrapper's pip grandchild must die too);
- keeps *exclusive* jobs single-flight: installs, scans and environment changes never overlap,
  while light jobs (a PyPI lookup, an environment listing) run beside them;
- lets a job's ``on_done`` start the next step of a chain (create -> validate -> refresh) without
  another exclusive job slipping in between.

Events go to one ``emit(event, data)`` callback, called from worker threads. Each UI marshals them
onto its own loop. Nothing here imports a UI toolkit.
"""
from __future__ import annotations

import itertools
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import winproc
from .gui_model import _terminate_tree

Emit = Callable[[str, dict], None]


class Busy(RuntimeError):
    """An exclusive job was requested while another one is running."""


@dataclass
class Job:
    id: int
    kind: str
    title: str
    exclusive: bool
    state: str = "running"               # running | done | failed | cancelled
    rc: int | None = None
    result: Any = None
    error: str = ""
    lines: list[str] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    ended: float | None = None
    cancelled: bool = False
    _proc: Any = field(default=None, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title,
                "exclusive": self.exclusive, "state": self.state, "rc": self.rc,
                "error": self.error, "started": self.started, "ended": self.ended}


class JobRunner:
    def __init__(self, emit: Emit, *, max_lines: int = 20000):
        self._emit_cb = emit
        self._max_lines = max_lines
        self._lock = threading.RLock()
        self._ids = itertools.count(1)
        self._jobs: dict[int, Job] = {}
        self._exclusive: Job | None = None
        self._chain = threading.local()      # set while a job's on_done runs on its thread

    # ------------------------------------------------------------------ queries
    def busy(self) -> bool:
        with self._lock:
            return self._exclusive is not None

    def current(self) -> Job | None:
        with self._lock:
            return self._exclusive

    def get(self, job_id: int) -> Job | None:
        return self._jobs.get(job_id)

    def jobs(self) -> list[dict]:
        with self._lock:
            return [j.to_dict() for j in self._jobs.values()]

    # ------------------------------------------------------------------ starting
    def start_argv(self, kind: str, argv, *, title: str, exclusive: bool = True,
                   on_done: Callable[[Job], None] | None = None,
                   on_finally: Callable[[Job], None] | None = None,
                   runner: Callable[[list, Callable[[str], None]], int] | None = None) -> Job:
        """Run ``argv`` and stream its merged stdout/stderr. ``runner(argv, emit_line) -> rc``
        replaces the real subprocess (a test seam)."""
        cmd = [str(a) for a in argv]

        def work(job: Job) -> None:
            if runner is not None:
                job.rc = runner(cmd, lambda s: self.line(job, s))
            else:
                job.rc = self._stream(job, cmd)

        return self._start(kind, title, exclusive, work, on_done, on_finally)

    def start_call(self, kind: str, fn: Callable[[Job, Callable[[str], None]], Any], *,
                   title: str, exclusive: bool = True,
                   on_done: Callable[[Job], None] | None = None,
                   on_finally: Callable[[Job], None] | None = None) -> Job:
        """Run ``fn(job, emit_line)`` on a worker thread; its return value becomes job.result.
        ``on_done`` runs unless the job was cancelled (it may chain the next step);
        ``on_finally`` always runs last (cleanup such as a temp file)."""
        def work(job: Job) -> None:
            job.result = fn(job, lambda s: self.line(job, s))
            job.rc = 0

        return self._start(kind, title, exclusive, work, on_done, on_finally)

    def _start(self, kind, title, exclusive, work, on_done, on_finally=None) -> Job:
        with self._lock:
            chained_from = getattr(self._chain, "job", None)
            if exclusive and self._exclusive is not None and self._exclusive is not chained_from:
                raise Busy(self._exclusive.title)
            job = Job(next(self._ids), kind, title, exclusive)
            self._jobs[job.id] = job
            if exclusive:
                self._exclusive = job        # a chained step takes over the slot directly
            self._prune()
        self.emit("job.start", job.to_dict())
        t = threading.Thread(target=self._run, args=(job, work, on_done, on_finally), daemon=True,
                             name=f"job-{job.id}-{kind}")
        job._thread = t
        t.start()
        return job

    def _run(self, job: Job, work, on_done, on_finally=None) -> None:
        try:
            work(job)
            job.state = "cancelled" if job.cancelled else ("done" if job.rc == 0 else "failed")
        except Exception as e:                       # never let a job crash its host
            job.error = f"{type(e).__name__}: {e}"
            self.line(job, f"error: {e}")
            job.state = "cancelled" if job.cancelled else "failed"
            if job.rc is None:
                job.rc = 1
        job.ended = time.time()
        if on_done is not None and not job.cancelled:
            self._chain.job = job                    # on_done may start the chain's next step
            try:
                on_done(job)
            except Exception as e:
                job.error = job.error or f"{type(e).__name__}: {e}"
                self.line(job, f"error: {e}")
                if job.state == "done":
                    job.state = "failed"
            finally:
                self._chain.job = None
        if on_finally is not None:
            try:
                on_finally(job)
            except Exception as e:
                self.line(job, f"error: {e}")
        if len(job.lines) > self._max_lines:         # a finished job's log keeps the tail
            del job.lines[: len(job.lines) - self._max_lines]
        with self._lock:
            if self._exclusive is job:
                self._exclusive = None               # unless on_done chained a successor
        self.emit("job.done", job.to_dict())

    # ------------------------------------------------------------------ control
    def cancel(self, job_id: int | None = None) -> bool:
        with self._lock:
            job = self._jobs.get(job_id) if job_id is not None else self._exclusive
        if job is None or job.state != "running":
            return False
        job.cancelled = True
        proc = job._proc                             # read once: the job thread clears it
        if proc is not None:
            _terminate_tree(proc)
        return True

    def wait(self, job_id: int, timeout: float | None = None) -> Job | None:
        job = self._jobs.get(job_id)
        if job is not None and job._thread is not None:
            job._thread.join(timeout)
        return job

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Wait until no job is running (chains included). For tests and shutdown."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._lock:
                running = [j for j in self._jobs.values() if j.state == "running"
                           or (j._thread is not None and j._thread.is_alive())]
            if not running:
                return True
            for j in running:
                if j._thread is not None:
                    j._thread.join(max(0.0, min(0.2, deadline - time.time())))
        return False

    def shutdown(self, timeout: float = 10.0) -> None:
        with self._lock:
            running = [j for j in self._jobs.values() if j.state == "running"]
        for j in running:
            self.cancel(j.id)
        self.wait_idle(timeout)

    # ------------------------------------------------------------------ internals
    def emit(self, event: str, data: dict) -> None:
        try:
            self._emit_cb(event, data)
        except Exception:                            # a UI callback must not kill a job thread
            pass

    def line(self, job: Job, text: str) -> None:
        """Add a line to a job's output (and stream it to the UI). A running job keeps all of it,
        so on_done can parse the whole output (conda's JSON runs to tens of thousands of lines)."""
        job.lines.append(text)
        self.emit("job.line", {"id": job.id, "text": text})

    def _prune(self) -> None:
        finished = [j for j in self._jobs.values() if j.state != "running"]
        for j in finished[:-50]:                     # keep the last 50 finished jobs
            self._jobs.pop(j.id, None)

    def _stream(self, job: Job, cmd: list[str]) -> int:
        self.line(job, "$ " + winproc.cmd_text(cmd))
        popen_kw: dict[str, Any] = {}
        if sys.platform == "win32":
            # own process group (tree-kill on cancel) and no console window flashing up
            popen_kw["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP
                                         | winproc.CREATE_NO_WINDOW)
        else:
            popen_kw["start_new_session"] = True
        rc = 1
        try:
            # utf-8/replace: installer output on a legacy code page (cp949) must not raise
            job._proc = proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                text=True, encoding="utf-8", errors="replace", env=winproc.child_env(), **popen_kw)
            if job.cancelled:                        # cancelled before the process existed
                _terminate_tree(proc)
            for ln in proc.stdout or ():
                if job.cancelled:
                    break
                self.line(job, ln.rstrip())
            if job.cancelled:                        # nothing drains the pipe now: a child still
                _terminate_tree(proc)                # writing would block and wait() never return
            rc = proc.wait()
        except Exception as e:
            self.line(job, f"error: {e}")
            if job._proc is not None:
                try:
                    rc = job._proc.wait()            # always reap the child
                except Exception:
                    pass
        finally:
            job._proc = None
        return rc
