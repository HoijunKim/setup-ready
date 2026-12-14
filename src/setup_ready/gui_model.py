"""Pure view-model and process helpers for the desktop GUI (no PySide6 import).

Everything here is unit-testable without a display: report -> rows/badges/verdict, the shared
fix plan, the confirm-dialog command text, and the subprocess / filesystem helpers the Qt
workers call.
"""
from __future__ import annotations

import os
import sys

from . import health, i18n, remedies, winproc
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
    """Human title for a report row: check.<name> from i18n. 'dep:<feature>:<dist>' reads as
    '<feature> feature' (the detail already names the dist) and 'wheels:<dist>' as one shared
    title. An unknown check falls back to its raw id, so a new check is never shown blank."""
    name = row["name"]
    kind, _, rest = name.partition(":")
    if kind == "dep":
        return i18n.tr("check.dep", lang, feature=rest.partition(":")[0])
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
    return health.pip_fix_plan(report)[0]


def fix_plan(report):
    """(dists_to_install, note). ``dists`` is what the Fix worker will pip-install; ``note``
    is a non-empty message to show INSTEAD when nothing is installable - surfacing deps that
    are blocked (no wheel for this interpreter) or torch (routed to the CLI --install),
    matching the CLI's --fix messaging instead of a bare 'nothing to install'."""
    dists, blocked, torch_wanted = health.pip_fix_plan(report)
    if dists:
        return dists, ""
    parts = ["Nothing to pip-install here."]
    if blocked:
        parts.append("Blocked (no wheel for this Python):\n  " + "\n  ".join(blocked))
    if torch_wanted:
        parts.append("torch: use the CLI  python -m setup_ready.doctor --install")
    return [], "\n\n".join(parts)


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
    """A human-readable command for the confirm dialog / tooltip (technical, untranslated). For
    the env-creating remedies it renders the SAME step lists the worker runs (the 3.12 interpreter
    is located only at run time, so it shows as a placeholder)."""
    if rem.argv:
        return " ".join(rem.argv)
    if rem.copy_text:
        return rem.copy_text
    if rem.kind == remedies.VENV_LABEL:
        steps = remedies.venv_label_steps(["<python3.12>"])
    elif rem.kind == remedies.CONDA_ENV:
        steps = remedies.conda_label_steps(rem.conda_exe or "conda")
    else:
        return rem.url or rem.settings_uri or ""
    return " && ".join(" ".join(step) for step in steps)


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
