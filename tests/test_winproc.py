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


def test_child_interpreters_never_import_from_the_working_directory(tmp_path):
    # A module planted in the folder being checked must not shadow the real one.
    (tmp_path / "planted_mod.py").write_text("print('HIJACKED')\n", encoding="utf-8")
    pkg = tmp_path / "setup_ready"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("print('HIJACKED')\n", encoding="utf-8")

    def run(argv):
        return subprocess.run(argv, cwd=tmp_path, capture_output=True, text=True, timeout=120)

    plain = run([sys.executable, "-c", "import planted_mod"])
    assert "HIJACKED" in plain.stdout              # the hole the helpers close is real

    safe = run(winproc.python_c(sys.executable, "import planted_mod"))
    assert "HIJACKED" not in safe.stdout and "ModuleNotFoundError" in safe.stderr

    doctor = run(winproc.python_m(sys.executable, "setup_ready.doctor", "--help"))
    assert doctor.returncode == 0 and "HIJACKED" not in doctor.stdout
    assert "health check" in doctor.stdout.lower()


def test_cmd_text_quotes_only_what_a_shell_would_misread():
    assert winproc.cmd_text(["pip", "install", "numpy>=1.25", "C:\\My Env\\py", "", 'a"b']) == \
        'pip install "numpy>=1.25" "C:\\My Env\\py" "" "a\\"b"'
    assert winproc.cmd_text(["/py", "-m", "pip", "--index-url", "https://x/cu128"]) == \
        "/py -m pip --index-url https://x/cu128"
