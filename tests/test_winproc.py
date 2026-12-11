"""Tests for the no-flashing-console-window subprocess helper."""
import subprocess
import sys

from setup_ready import winproc


def test_no_window_kwargs_platform():
    kw = winproc.no_window_kwargs()
    if sys.platform == "win32":
        assert kw == {"creationflags": winproc.CREATE_NO_WINDOW}
        assert winproc.CREATE_NO_WINDOW == subprocess.CREATE_NO_WINDOW != 0
    else:
        assert kw == {}


def test_no_window_kwargs_ors_extra_flags():
    extra = 0x00000200  # CREATE_NEW_PROCESS_GROUP's value (defined only on Windows)
    kw = winproc.no_window_kwargs(extra)
    if sys.platform == "win32":
        assert kw["creationflags"] == winproc.CREATE_NO_WINDOW | extra
    else:
        assert kw == {"creationflags": extra}


def test_env_default_runner_passes_no_window(monkeypatch):
    # the real call site (envprobe._default_runner, used by the frozen GUI's scan) must forward
    # the no-window flag so a windowed binary does not flash a console for each interpreter probe.
    from setup_ready import envprobe

    captured = {}

    class _R:
        returncode, stdout, stderr = 0, "", ""

    def fake_run(cmd, **kw):
        captured.update(kw)
        return _R()

    monkeypatch.setattr(envprobe.subprocess, "run", fake_run)
    envprobe._default_runner(["whatever"], 5)
    if sys.platform == "win32":
        assert captured.get("creationflags", 0) & winproc.CREATE_NO_WINDOW
