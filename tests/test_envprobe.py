"""Tests for the external-interpreter probe (pure; canned runner output, no subprocess)."""
import json

from setup_ready import envprobe, profiles, winproc
from setup_ready.health import Status, check_dependencies


def _probe_stdout(version=(3, 12, 3), torch_installed=True, cuda=True):
    result = {
        "ok": True, "version": list(version), "executable": "/t/python",
        "dists": {
            "numpy": {"present": True, "version": "2.1.0", "feature_ok": True, "note": ""},
            "scipy": {"present": True, "version": "1.13.0", "feature_ok": True, "note": ""},
            "opencv-python": {"present": False, "version": None, "feature_ok": True, "note": ""},
            "pyserial": {"present": False, "version": None, "feature_ok": True, "note": ""},
            "mediapipe": {"present": False, "version": None, "feature_ok": True, "note": ""},
            "torch": {"present": torch_installed, "version": "2.4.0", "feature_ok": True, "note": ""},
        },
        "torch": {"installed": torch_installed, "version": "2.4.0", "version_cuda": "12.4",
                  "cuda_available": cuda, "device_name": "RTX", "mps_available": False},
    }
    return "some target warning line\n" + envprobe._MARKER + json.dumps(result) + "\n"


# --- probe_python ---------------------------------------------------------- #

def test_probe_python_parses_marker_line():
    runner = lambda cmd, timeout: (0, _probe_stdout(), "")
    probe = envprobe.probe_python("/t/python", runner=runner)
    assert probe["ok"] and tuple(probe["version"]) == (3, 12, 3)
    assert probe["dists"]["numpy"]["version"] == "2.1.0"
    assert probe["torch"]["cuda_available"] is True


def test_probe_python_marker_fused_onto_preamble_line():
    # a target that printed a partial (no-newline) line before the marker must still parse
    out = "env-banner" + envprobe._MARKER + '{"ok": true, "version": [3, 12, 0]}\n'
    probe = envprobe.probe_python("/t/py", runner=lambda c, t: (0, out, ""))
    assert probe and probe["ok"] and tuple(probe["version"]) == (3, 12, 0)


def test_probe_python_nonzero_rc_is_none():
    assert envprobe.probe_python("/t/py", runner=lambda c, t: (1, "", "boom")) is None


def test_probe_python_bad_json_is_none():
    bad = envprobe._MARKER + "{not json\n"
    assert envprobe.probe_python("/t/py", runner=lambda c, t: (0, bad, "")) is None


def test_probe_python_runner_raises_is_none():
    def boom(cmd, timeout):
        raise OSError("no such file")
    assert envprobe.probe_python("/t/py", runner=boom) is None


# --- find_target_pythons --------------------------------------------------- #

def test_find_target_pythons_windows_launcher_and_path():
    def runner(cmd, timeout):
        if cmd[:2] == ["py", "-0p"]:
            return (0, " -3.12-64 *        C:\\Py312\\python.exe\n"
                       " -3.10-64          C:\\Py310\\python.exe\n", "")
        return (1, "", "")
    which = lambda name: "C:\\Py312\\python.exe" if name == "python" else None
    got = envprobe.find_target_pythons(runner=runner, which=which, system="Windows",
                                       self_exe=None)
    assert "C:\\Py312\\python.exe" in got and "C:\\Py310\\python.exe" in got
    assert len([g for g in got if g == "C:\\Py312\\python.exe"]) == 1   # deduped


def test_find_target_pythons_handles_spaces_in_path():
    def runner(cmd, timeout):
        if cmd[:2] == ["py", "-0p"]:
            return (0, " -V:3.12 *        C:\\Program Files\\Python312\\python.exe\n", "")
        return (1, "", "")
    got = envprobe.find_target_pythons(runner=runner, which=lambda n: None,
                                       system="Windows", self_exe=None)
    assert got == ["C:\\Program Files\\Python312\\python.exe"]   # not truncated at the space


def test_find_target_pythons_excludes_frozen_self():
    which = lambda name: "/usr/bin/python3" if name == "python3" else None
    got = envprobe.find_target_pythons(runner=lambda c, t: (1, "", ""), which=which,
                                       system="Linux", self_exe="/usr/bin/python3")
    assert got == []                              # the only candidate is the frozen self


def test_find_target_pythons_posix_prefers_python3():
    which = lambda name: {"python3": "/usr/bin/python3", "python": "/usr/bin/python"}.get(name)
    got = envprobe.find_target_pythons(runner=lambda c, t: (1, "", ""), which=which,
                                       system="Linux", self_exe=None)
    assert got[0] == "/usr/bin/python3"


# --- resolve_target_python ------------------------------------------------- #

def test_resolve_explicit_returns_probe():
    exe, probe = envprobe.resolve_target_python(
        explicit="/t/python", prober=lambda e: {"ok": True, "version": [3, 12, 0]})
    assert exe == "/t/python" and probe["ok"]


def test_resolve_auto_skips_old_python():
    def prober(exe):
        return {"ok": True, "version": [3, 8, 0]} if exe == "/old" else \
               {"ok": True, "version": [3, 12, 0]}
    exe, probe = envprobe.resolve_target_python(
        runner=lambda c, t: (1, "", ""),
        which=lambda n: None, system="Linux", self_exe=None,
        prober=prober)
    # find returns [] here, so nothing resolves -> (None, None)
    assert exe is None and probe is None


def test_resolve_auto_picks_first_good(monkeypatch):
    monkeypatch.setattr(envprobe, "find_target_pythons", lambda **k: ["/old", "/good"])
    prober = lambda e: {"ok": True, "version": [3, 8]} if e == "/old" else {"ok": True, "version": [3, 12]}
    exe, _probe = envprobe.resolve_target_python(prober=prober)
    assert exe == "/good"


def test_resolve_forwards_extra_dists_to_the_probe(monkeypatch):
    seen = []
    monkeypatch.setattr(envprobe, "find_target_pythons", lambda **k: ["/good"])

    def prober(exe, extra=()):
        seen.append((exe, tuple(extra)))
        return {"ok": True, "version": [3, 12]}

    envprobe.resolve_target_python(explicit="/t/py", prober=prober, extra=("foo",))
    envprobe.resolve_target_python(prober=prober, extra=("bar",))
    assert seen == [("/t/py", ("foo",)), ("/good", ("bar",))]


def test_probe_python_runs_the_extra_script():
    ran = []

    def runner(cmd, timeout):
        ran.append(cmd[-1])
        return 0, 'SETUP_READY_PROBE:{"ok": true, "version": [3, 12, 0]}', ""

    assert envprobe.probe_python("/t/py", runner=runner, extra=("foo-bar",))["ok"]
    assert "('foo-bar', None)" in ran[0]


# --- prober_from / torch_state_from integrate with health ------------------ #

def test_prober_from_drives_check_dependencies():
    probe = json.loads(_probe_stdout(torch_installed=True)[_probe_stdout().index("{"):])
    prober = envprobe.prober_from(probe)
    checks = check_dependencies(profiles.get("vision"), prober=prober)
    numpy_c = next(c for c in checks if c.name == "dep:vision:numpy")
    serial_c = next(c for c in checks if c.name == "dep:vision:pyserial")
    assert numpy_c.status is Status.OK and "2.1.0" in numpy_c.detail
    assert serial_c.status is Status.WARN            # pyserial absent on the target


def test_torch_state_from():
    probe = {"torch": {"installed": True, "version_cuda": "12.4", "cuda_available": True}}
    assert envprobe.torch_state_from(probe)["cuda_available"] is True
    assert envprobe.torch_state_from(None) == {"installed": False}


def test_child_env_restores_bootloader_paths(monkeypatch):
    monkeypatch.setattr(winproc.sys, "frozen", True, raising=False)
    monkeypatch.setattr(winproc.os, "environ", {
        "LD_LIBRARY_PATH": "/mei/xxx:/usr/lib",
        "LD_LIBRARY_PATH_ORIG": "/usr/lib",
        "DYLD_LIBRARY_PATH": "/mei/xxx",          # no _ORIG -> bundle-only -> dropped
        "PATH": "/usr/bin",
    })
    env = winproc.child_env()
    assert env["LD_LIBRARY_PATH"] == "/usr/lib"    # restored to the original
    assert "DYLD_LIBRARY_PATH" not in env          # dropped (was bundle-only)
    assert env["PATH"] == "/usr/bin"


def test_child_env_keeps_user_ld_preload(monkeypatch):
    # PyInstaller never manages LD_PRELOAD - a user-set value must survive
    monkeypatch.setattr(winproc.sys, "frozen", True, raising=False)
    monkeypatch.setattr(winproc.os, "environ",
                        {"LD_PRELOAD": "/opt/lib/libtcmalloc.so", "LD_LIBRARY_PATH": "/mei"})
    env = winproc.child_env()
    assert env["LD_PRELOAD"] == "/opt/lib/libtcmalloc.so"


def test_child_env_noop_when_not_frozen(monkeypatch):
    monkeypatch.setattr(winproc.sys, "frozen", False, raising=False)
    monkeypatch.setattr(winproc.os, "environ", {"LD_LIBRARY_PATH": "/whatever"})
    assert winproc.child_env()["LD_LIBRARY_PATH"] == "/whatever"   # untouched


def test_child_env_leaves_out_what_the_app_set_for_its_window(monkeypatch):
    monkeypatch.setattr(winproc.os, "environ", {"QTWEBENGINE_DISABLE_SANDBOX": "1", "PATH": "/b"})
    monkeypatch.setattr(winproc, "APP_ONLY_ENV", {"QTWEBENGINE_DISABLE_SANDBOX"})
    assert winproc.child_env() == {"PATH": "/b"}


def test_target_version_tuple():
    assert envprobe.target_version_tuple({"version": [3, 12, 3]}) == (3, 12, 3)
    assert envprobe.target_version_tuple(None) is None


def test_probe_script_dists_are_generated_from_the_presets():
    dists = envprobe.probe_dists()
    assert dists == [*profiles.probe_packages(), ("pip", None)]   # pip: can the target install?
    assert repr(dists) in envprobe.PROBE_SRC          # the child script carries the same list
    extra = envprobe.probe_dists(["numpy", "pip", "foo-bar"])
    assert extra[-1] == ("foo-bar", None) and len(extra) == len(dists) + 1   # no repeats
    assert "('foo-bar', None)" in envprobe.probe_src(["foo-bar"])


def test_probe_script_runs_and_reports_markers_and_metadata_only_dists():
    import subprocess
    import sys
    out = subprocess.run([sys.executable, "-I", "-c", envprobe.probe_src(["packaging", "no-such-dist"])],
                         capture_output=True, text=True, timeout=60).stdout
    probe = json.loads(out.split("SETUP_READY_PROBE:", 1)[1])
    assert probe["markers"]["sys_platform"] == sys.platform
    assert probe["dists"]["packaging"]["present"] is True
    assert probe["dists"]["no-such-dist"] == {"present": False, "version": None,
                                              "feature_ok": True, "note": ""}
    ver = envprobe.version_of_from(probe)
    assert ver("packaging") and ver("no-such-dist") is None and ver("unknown") is None
    assert envprobe.markers_from(probe)["sys_platform"] == sys.platform
    assert envprobe.markers_from(None) == {}
