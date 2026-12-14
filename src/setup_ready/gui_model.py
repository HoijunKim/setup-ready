"""Pure view-model and process helpers for the desktop GUI (no PySide6 import).

Everything here is unit-testable without a display: report -> rows/badges/verdict, the shared
fix plan, the confirm-dialog command text, and the subprocess / filesystem helpers the Qt
workers call.
"""
from __future__ import annotations

import os
import sys

from . import i18n, profiles, winproc
from .health import CATEGORIES, Status

STATUS_TAG = {Status.OK: "PASS", Status.WARN: "WARN", Status.FAIL: "FAIL", Status.INFO: "INFO"}
STATUS_SEV = {Status.OK: "pass", Status.WARN: "warn", Status.FAIL: "fail", Status.INFO: "info"}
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


def row_title(row, lang):
    """Human title for a report row: check.<name> from i18n. A 'profile:<id>' overview row reads
    as that profile's label; the 'dep:', 'req:' and 'tool:' families share one title each (the
    detail names the package). An unknown check falls back to its raw id, so a new check is never
    shown blank."""
    name = row["name"]
    kind, _, rest = name.partition(":")
    if kind == "profile" and rest in profiles.ids():
        return i18n.tr(profiles.get(rest).label_key, lang)
    key = "check." + (kind if rest else name)
    title = i18n.tr(key, lang)
    return name if title == key else title


def row_hint(row, lang):
    """Localized hint text for a report row: translate via the check's hint_key when present, else
    the English hint verbatim (same additive contract as row_detail)."""
    key = row.get("hint_key")
    if key:
        return i18n.tr(key, lang, **(row.get("hint_args") or {}))
    return row["hint"]


def rows_by_category(report):
    """Rows grouped in display order: {category: [row, ...]}."""
    grouped: dict[str, list[dict]] = {}
    for row in report_rows(report):
        grouped.setdefault(row["category"], []).append(row)
    return {cat: grouped[cat] for cat in CATEGORIES if cat in grouped}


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


def _terminate_tree(proc):
    """Kill a subprocess AND its descendants. A conda-run wrapper spawns pip as a child; a plain
    terminate() (TerminateProcess on Windows) kills only the wrapper and orphans pip, which then
    keeps mutating the env after the window closes. taskkill /T (Windows) and killpg (POSIX,
    needs start_new_session) take down the whole tree; fall back to terminate() if that fails."""
    import subprocess
    try:
        if sys.platform == "win32":
            r = subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                               capture_output=True, timeout=15, **winproc.no_window_kwargs())
            if r.returncode == 0:
                return
        else:
            import signal
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            return
    except (OSError, subprocess.SubprocessError):
        pass                                  # taskkill missing/hung, or the group is gone
    try:
        proc.terminate()                      # last resort: at least stop the direct child
    except OSError:
        pass


def _env_runner(argv):
    """One-shot subprocess seam for env discovery ONLY (list_registered_conda_envs): a synchronous
    (rc, stdout) with a short timeout. Must NOT go through a dialog's single-flight PkgWorker."""
    import subprocess
    try:
        p = subprocess.run(argv, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=5, **winproc.no_window_kwargs())
    except (OSError, subprocess.SubprocessError):
        return (1, "")
    return (p.returncode, p.stdout or "")


def remedy_cmd_text(rem):
    """A human-readable command for the confirm dialog / tooltip (technical, untranslated)."""
    if rem.argv:
        return winproc.cmd_text(rem.argv)
    return rem.copy_text or rem.url or rem.settings_uri or ""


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
        return (False, "; ".join(f"{p}: {e}" for p, e in failures[:5]))
    return (True, "")
