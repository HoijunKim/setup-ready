"""Repo-wide pytest fixtures.

Isolates QtCore.QSettings from the developer's real machine store (Windows registry) so no
test - now or in the future - can leak into it.
"""
import pytest


@pytest.fixture(scope="session", autouse=True)
def _isolate_qsettings(tmp_path_factory):
    """Redirect QtCore.QSettings to a throwaway INI directory before any dialog is constructed,
    so no test can read or write the developer's real machine settings (the Windows registry
    at HKEY_CURRENT_USER\\Software\\setup-ready\\setup-ready). Covers the doctor's persisted "lang" key
    and the Task-8 package-manager prefs ("pkg/channels", "pkg/force_pip", "pkg/dry_run").

    QSettings(organization, application) - the 2-arg form used throughout doctor_gui.py and the
    tests - hardcodes QSettings::NativeFormat regardless of setDefaultFormat()/setPath() (Qt only
    honors those for the 0-arg QSettings() constructor). On Windows, NativeFormat always means
    the registry, so setDefaultFormat(IniFormat) + setPath(...) alone does NOT redirect it
    (verified: fileName() still reports "\\HKEY_CURRENT_USER\\..."). To make the redirect actually
    take effect, this fixture swaps QtCore.QSettings for a thin subclass that rewrites that 2-arg
    call into the explicit (IniFormat, UserScope, org, app) constructor, which DOES honor
    setPath(). Every "QtCore.QSettings(...)" call site (production and tests) looks up QSettings
    as a QtCore module attribute at call time, so patching that attribute here redirects all of
    them without touching production code.
    """
    try:
        from PySide6 import QtCore
    except Exception:
        try:
            from PyQt5 import QtCore
        except Exception:
            yield
            return

    real_qsettings = QtCore.QSettings
    d = str(tmp_path_factory.mktemp("qsettings"))
    real_qsettings.setPath(real_qsettings.IniFormat, real_qsettings.UserScope, d)

    class _SandboxedQSettings(real_qsettings):
        def __init__(self, *args, **kwargs):
            if len(args) == 2 and not kwargs and all(isinstance(a, str) for a in args):
                super().__init__(real_qsettings.IniFormat, real_qsettings.UserScope, *args)
            else:
                super().__init__(*args, **kwargs)

    QtCore.QSettings = _SandboxedQSettings

    # Canary: fail fast (at session start, not mid-suite) if a future Qt/binding change makes
    # the redirect silently stop working - a fixture that fails to redirect is worse than none.
    sandboxed = QtCore.QSettings("setup-ready", "setup-ready")
    fname = sandboxed.fileName().replace("\\", "/").lower()
    assert fname.startswith(d.replace("\\", "/").lower()), (
        f"QSettings redirect did not take effect: fileName()={sandboxed.fileName()!r} "
        f"does not start with sandbox dir {d!r}"
    )

    yield


@pytest.fixture(autouse=True)
def _reset_qsettings(_isolate_qsettings):
    """Clear the sandboxed QSettings before EACH test. The redirect above is session-scoped, so
    without this a pref one test persists (e.g. a dialog test that checks force_pip, writing
    pkg/force_pip=true) would leak into the next test's dialog construction, which loads that pref
    on open. That cross-test leak is not just untidy: a later conda-target dispatch test would then
    see force_pip=true -> _backend()=="pip" -> the pip-into-conda confirm QMessageBox -> a modal
    that blocks the offscreen suite forever. Depends on _isolate_qsettings so the redirect is
    already active before we clear."""
    try:
        from PySide6 import QtCore
    except Exception:
        try:
            from PyQt5 import QtCore
        except Exception:
            yield
            return
    s = QtCore.QSettings("setup-ready", "setup-ready")
    s.clear()
    s.sync()
    yield
