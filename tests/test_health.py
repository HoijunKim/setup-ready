"""Tests for the full-system health check (pure logic; no hardware, no real installs)."""
import json
from pathlib import Path

from setup_ready import health
from setup_ready.health import Check, DepInfo, HealthReport, Status


def test_environment_check_is_opt_in():
    # off by default so the delegated (--python / frozen) report - whose system section is about
    # the EXTERNAL target - does not gain a WARN describing the host interpreter.
    off = health.run_health(only={"system"})
    assert not any(c.name == "environment" for c in off.checks)
    on = health.run_health(only={"system"}, include_environment=True)
    assert any(c.name == "environment" for c in on.checks)


def test_build_local_report_includes_environment():
    from setup_ready import doctor
    rep = doctor.build_local_report(only={"system"})       # local path: running interp IS target
    assert any(c.name == "environment" for c in rep.checks)


def test_check_autolabel_env_ready_conda():
    c = health.check_autolabel_env(root="/proj", conda_exe="/opt/conda/bin/conda",
                                   isfile=lambda p: "kinelabel-label" in p,
                                   prober=lambda p: {"py": "3.12", "mediapipe": True})
    assert c.status is Status.OK and "ready" in c.detail


def test_check_autolabel_env_exists_but_incomplete():
    c = health.check_autolabel_env(root="/proj", conda_exe="/opt/conda/bin/conda",
                                   isfile=lambda p: "kinelabel-label" in p,
                                   prober=lambda p: {"py": "3.12", "mediapipe": False})
    assert c.status is Status.WARN and "mediapipe" in c.detail


def test_check_autolabel_env_venv_ready_without_conda():
    c = health.check_autolabel_env(root="/proj", conda_exe=None,
                                   isfile=lambda p: ".venv-label" in p,
                                   prober=lambda p: {"py": "3.12", "mediapipe": True})
    assert c.status is Status.OK and ".venv-label" in c.detail


def test_check_accelerators_not_installed():
    c = health.check_accelerators(prober=lambda py: ("missing", None))
    assert c.name == "accelerators" and c.status is Status.INFO and "not installed" in c.detail


def test_check_accelerators_broken_import_is_warn_not_missing():
    # installed but the native import fails -> WARN (reinstall), NOT a misleading "not installed"
    c = health.check_accelerators(prober=lambda py: ("broken", "ImportError: DirectML.dll"))
    assert c.status is Status.WARN and "fails to import" in c.detail and "not installed" not in c.detail


def test_check_accelerators_unknown_probe_is_warn_not_missing():
    # timeout / native abort (no marker) is NOT 'not installed' -> WARN, no first-install remedy
    c = health.check_accelerators(prober=lambda py: ("unknown", "TimeoutExpired"))
    assert c.status is Status.WARN and "not installed" not in c.detail


def test_probe_onnx_broken_native_submodule_is_broken_not_missing(tmp_path, monkeypatch):
    # a partial install (native .pyd absent) raises ModuleNotFoundError for a SUBMODULE; the real
    # subprocess probe must classify that 'broken', not 'missing' (which would offer a bad install)
    import sys
    (tmp_path / "onnxruntime.py").write_text(
        "raise ModuleNotFoundError(\"No module named 'onnxruntime.capi.x'\", "
        "name='onnxruntime.capi.x')\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    state, _ = health._probe_onnx_providers(sys.executable)
    assert state == "broken"


def test_check_accelerators_with_gpu_npu_ep():
    c = health.check_accelerators(
        prober=lambda py: ("ok", ["DmlExecutionProvider", "CPUExecutionProvider"]))
    assert c.status is Status.OK and "Dml" in c.detail


def test_check_accelerators_cpu_only_is_info():
    c = health.check_accelerators(
        prober=lambda py: ("ok", ["AzureExecutionProvider", "CPUExecutionProvider"]))
    assert c.status is Status.INFO and "only the CPU" in c.detail


def test_check_autolabel_env_absent_returns_none():
    c = health.check_autolabel_env(root="/proj", conda_exe=None,
                                   isfile=lambda p: False, prober=lambda p: None)
    assert c is None


def test_check_autolabel_env_prefers_ready_over_incomplete():
    # a conda env exists but has no mediapipe, AND a ready .venv-label exists -> OK wins, not WARN
    def prober(py):
        return {"py": "3.12", "mediapipe": ".venv-label" in py}

    c = health.check_autolabel_env(root="/proj", conda_exe="/opt/conda/bin/conda",
                                   isfile=lambda p: "kinelabel-label" in p or ".venv-label" in p,
                                   prober=prober)
    assert c.status is Status.OK and ".venv-label" in c.detail


def test_check_autolabel_env_finds_micromamba_via_root_prefix():
    # micromamba envs live under MAMBA_ROOT_PREFIX/envs, not dirname(dirname(binary))
    c = health.check_autolabel_env(
        root="/proj", conda_exe="/home/u/.local/bin/micromamba",
        environ={"MAMBA_ROOT_PREFIX": "/home/u/micromamba"},
        isfile=lambda p: "micromamba" in p and "kinelabel-label" in p,
        prober=lambda p: {"py": "3.12", "mediapipe": True})
    assert c.status is Status.OK


def test_check_autolabel_env_finds_venv_in_cwd():
    import os
    cwd_py = os.path.join(os.getcwd(), ".venv-label",
                          "Scripts" if os.name == "nt" else "bin",
                          "python.exe" if os.name == "nt" else "python")
    # remedy creates .venv-label in the CWD, which may differ from the project root
    c = health.check_autolabel_env(root="/some/other/projroot", conda_exe=None,
                                   isfile=lambda p: p == cwd_py,
                                   prober=lambda p: {"py": "3.12", "mediapipe": True})
    assert c.status is Status.OK


# --- fake probes ----------------------------------------------------------- #

def make_prober(present_map, feature_ok_map=None, versions=None, notes=None):
    """Return a prober(dist, import_name) that reports canned presence/version/notes."""
    feature_ok_map = feature_ok_map or {}
    versions = versions or {}
    notes = notes or {}

    def prober(dist, imp):
        return DepInfo(dist, imp, present=present_map.get(imp, False),
                       version=versions.get(imp), feature_ok=feature_ok_map.get(imp, True),
                       note=notes.get(imp, ""))
    return prober


ALL_PRESENT = make_prober(
    {"numpy": True, "scipy": True, "cv2": True, "serial": True, "matplotlib": True,
     "mediapipe": True, "torch": True, "streamlit": True},
    versions={"numpy": "1.26.4", "scipy": "1.11.0"})


# --- report model ---------------------------------------------------------- #

def test_exit_code_ok_and_warn_and_fail():
    r = HealthReport()
    r.add(Check("a", "system", Status.OK))
    r.add(Check("b", "system", Status.WARN))
    assert r.exit_code() == 0                 # warn alone does not fail
    assert r.exit_code(strict=True) == 1      # ...unless strict
    r.add(Check("c", "system", Status.FAIL))
    assert r.exit_code() == 1


def test_counts_and_worst():
    r = HealthReport()
    for s in (Status.OK, Status.OK, Status.WARN, Status.INFO):
        r.add(Check("x", "system", s))
    c = r.counts()
    assert c[Status.OK] == 2 and c[Status.WARN] == 1 and c[Status.INFO] == 1
    assert r.worst() is Status.WARN


def test_feature_rollup_worst_status():
    r = HealthReport()
    r.add(Check("dep:acquire:cv2", "dependencies", Status.OK, feature="acquire"))
    r.add(Check("dep:acquire:serial", "dependencies", Status.WARN, feature="acquire"))
    r.add(Check("dep:core:numpy", "dependencies", Status.OK, feature="core"))
    roll = {f: s for f, s, _ in r.feature_rollup()}
    assert roll["acquire"] is Status.WARN
    assert roll["core"] is Status.OK


# --- encoding guard -------------------------------------------------------- #

def test_ensure_utf8_stdout_never_raises():
    health.ensure_utf8_stdout()  # must not raise regardless of platform/stream type


def test_safe_print_survives_unencodable_codepage():
    import io
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    health.safe_print("port: 표준 Bluetooth 링크", stream=stream)   # non-cp1252 -> must not raise
    stream.flush()


def test_stdout_encoding_flags_legacy():
    assert health.check_stdout_encoding("cp949").status is Status.INFO
    assert "legacy" in health.check_stdout_encoding("cp949").detail
    assert "legacy" not in health.check_stdout_encoding("utf-8").detail


# --- system checks --------------------------------------------------------- #

def test_python_version_floor():
    assert health.check_python_version((3, 12, 0)).status is Status.OK
    assert health.check_python_version((3, 9, 18)).status is Status.FAIL


def test_interpreter_wheels_blocks_mediapipe_on_313():
    absent = make_prober({})  # nothing installed
    checks = health.check_interpreter_wheels(py=(3, 13), prober=absent)
    names = {c.name for c in checks}
    assert "wheels:mediapipe" in names            # no 3.13 wheel
    assert "wheels:torch" not in names            # torch ceiling is 3.13


def test_interpreter_wheels_silent_on_312():
    assert health.check_interpreter_wheels(py=(3, 12), prober=make_prober({})) == []


def test_interpreter_wheels_skips_installed():
    installed = make_prober({"mediapipe": True})
    assert health.check_interpreter_wheels(py=(3, 13), prober=installed) == []


def test_demote_mediapipe_when_autolabel_env_ready():
    # a ready dedicated 3.12 env handles mediapipe -> the running-interp WARNs drop to INFO
    r = health.HealthReport()
    r.add(health.Check("autolabel_env", "system", health.Status.OK, "ready"))
    r.add(health.Check("wheels:mediapipe", "system", health.Status.WARN, "no wheel"))
    r.add(health.Check("dep:label:mediapipe", "dependencies", health.Status.WARN, "missing",
                       fix_dists=("mediapipe",)))
    health._demote_handled_mediapipe(r)
    by = {c.name: c for c in r.checks}
    assert by["wheels:mediapipe"].status is health.Status.INFO
    assert by["dep:label:mediapipe"].status is health.Status.INFO


def test_no_demote_when_autolabel_env_not_ready():
    r = health.HealthReport()
    r.add(health.Check("autolabel_env", "system", health.Status.WARN, "incomplete"))
    r.add(health.Check("wheels:mediapipe", "system", health.Status.WARN, "no wheel"))
    health._demote_handled_mediapipe(r)
    assert {c.name: c for c in r.checks}["wheels:mediapipe"].status is health.Status.WARN


# --- dependency checks ----------------------------------------------------- #

def test_dependencies_core_missing_is_fail():
    prober = make_prober({"scipy": True})   # numpy missing
    checks = health.check_dependencies(prober=prober)
    numpy_check = next(c for c in checks if c.name == "dep:core:numpy")
    assert numpy_check.status is Status.FAIL


def test_dependencies_optional_missing_is_warn_with_fix():
    prober = make_prober({"numpy": True, "scipy": True})  # acquire deps missing
    checks = health.check_dependencies(prober=prober)
    serial = next(c for c in checks if c.name == "dep:acquire:pyserial")
    assert serial.status is Status.WARN
    assert serial.extra == "acq"
    assert serial.fix_dists == ("pyserial",)
    assert "kinelabel[acq]" in serial.hint


def test_dependencies_core_missing_is_remediable():
    prober = make_prober({"scipy": True})                 # numpy (core) missing
    checks = health.check_dependencies(prober=prober)
    numpy_check = next(c for c in checks if c.name == "dep:core:numpy")
    assert numpy_check.status is Status.FAIL
    assert numpy_check.fix_dists == ("numpy",)            # fixable despite extra=None
    assert numpy_check.hint == "pip install numpy"


def test_missing_fix_dists_includes_core():
    rep = health.run_health(only={"dependencies"}, prober=make_prober({"scipy": True}))
    installable, _ = health.missing_fix_dists(rep)
    assert "numpy" in installable


def test_dependencies_present_is_ok():
    checks = health.check_dependencies(prober=ALL_PRESENT)
    assert all(c.status is Status.OK for c in checks)


def test_dependencies_serial_not_pyserial_is_warn():
    prober = make_prober({"numpy": True, "scipy": True, "serial": True},
                         feature_ok_map={"serial": False},
                         notes={"serial": "module 'serial' is not pyserial"})
    checks = health.check_dependencies(prober=prober)
    serial = next(c for c in checks if c.name == "dep:acquire:pyserial")
    assert serial.status is Status.WARN


# --- numpy ABI ------------------------------------------------------------- #

def test_numpy_abi_ok_on_numpy1():
    c = health.check_numpy_abi(numpy_major=1, present={"torch": True})
    assert c.status is Status.OK


def test_numpy_abi_fail_on_incompatible_combo():
    def importer(name):
        return (False, "module compiled against API version 0x10 but numpy is 0x9")
    c = health.check_numpy_abi(numpy_major=2, present={"torch": True}, importer=importer)
    assert c.status is Status.FAIL
    assert "numpy" in c.detail.lower()


def test_numpy_abi_ok_when_imports_clean():
    c = health.check_numpy_abi(numpy_major=2, present={"torch": True},
                               importer=lambda n: (True, ""))
    assert c.status is Status.OK


def test_numpy_abi_warns_on_nonabi_import_failure():
    # a broken import that is NOT a numpy-ABI error must not be reported as "imports cleanly"
    c = health.check_numpy_abi(numpy_major=2, present={"torch": True},
                               importer=lambda n: (False, "OSError WinError 126 fbgemm.dll"))
    assert c.status is Status.WARN and "not a numpy-ABI" in c.detail


def test_numpy_abi_ok_message_names_only_tested_deps():
    # nothing ABI-linked installed -> must not claim scipy/torch/mediapipe "import cleanly"
    c = health.check_numpy_abi(numpy_major=2,
                               present={"scipy": False, "torch": False, "mediapipe": False})
    assert c.status is Status.OK and "import cleanly" not in c.detail
    c2 = health.check_numpy_abi(numpy_major=2, present={"scipy": True},
                                importer=lambda n: (True, ""))
    assert c2.status is Status.OK and "scipy import cleanly" in c2.detail


def test_numpy_abi_checks_scipy():
    c = health.check_numpy_abi(numpy_major=2, present={"scipy": True},
                               importer=lambda n: (False, "module compiled against API version numpy"))
    assert c.status is Status.FAIL and "scipy" in c.detail


def test_probe_dep_guards_non_pyserial_serial(monkeypatch):
    # an importable but non-pyserial 'serial' (no tools subpackage) must degrade to a
    # feature_ok=False WARN, not crash probe_dep via a raising find_spec.
    import importlib
    import types
    fake = types.ModuleType("serial")
    fake.Serial = object
    monkeypatch.setattr(health.importlib, "import_module",
                        lambda name: fake if name == "serial" else importlib.import_module(name))
    real_find_spec = health.importlib.util.find_spec

    def find_spec(name):
        if name == "serial":
            return object()                                  # present
        if name == "serial.tools.list_ports":
            raise ModuleNotFoundError("'serial' is not a package")
        return real_find_spec(name)

    monkeypatch.setattr(health.importlib.util, "find_spec", find_spec)
    info = health.probe_dep("pyserial", "serial")            # must not raise
    assert info.present and info.feature_ok is False


def test_serial_lister_error_degrades_not_crash():
    def boom():
        raise RuntimeError("comports blew up")
    checks = health.check_serial(active=False, prober=make_prober({"serial": True}), lister=boom)
    sp = [c for c in checks if c.name == "serial_ports"]
    assert len(sp) == 1                       # no contradictory "no ports found" INFO
    assert sp[0].status is Status.WARN and "enumerate" in sp[0].detail


# --- opencv GUI build ------------------------------------------------------ #

def test_opencv_gui_ok():
    c = health.check_opencv_gui(prober=make_prober({"cv2": True}),
                                dist_lister=lambda: {"opencv-python"})
    assert c.status is Status.OK


def test_opencv_gui_dual_install_warns():
    c = health.check_opencv_gui(prober=make_prober({"cv2": True}),
                                dist_lister=lambda: {"opencv-python", "opencv-python-headless"})
    assert c.status is Status.WARN
    assert "headless" in c.hint


def test_opencv_gui_headless_warns():
    prober = make_prober({"cv2": True}, notes={"cv2": "headless build - no cv2.imshow"})
    c = health.check_opencv_gui(prober=prober, dist_lister=lambda: {"opencv-python-headless"})
    assert c.status is Status.WARN


# --- devices --------------------------------------------------------------- #

def test_webcam_passive_when_present():
    c = health.check_webcam(active=False, prober=make_prober({"cv2": True}))
    assert c.status is Status.INFO and "--probe" in c.detail


def test_webcam_missing_opencv_warns():
    c = health.check_webcam(active=True, prober=make_prober({}))
    assert c.status is Status.WARN
    assert c.fix_dists == ("opencv-python",)   # so --fix works under --only devices


def test_webcam_active_ok():
    c = health.check_webcam(active=True, prober=make_prober({"cv2": True}),
                            opener=lambda idx: ("ok", "1280x720 frame captured"))
    assert c.status is Status.OK


def test_webcam_active_black_frame_warns_with_hint():
    c = health.check_webcam(active=True, prober=make_prober({"cv2": True}),
                            opener=lambda idx: ("black", "opened but all-black frame"))
    assert c.status is Status.WARN
    assert "privacy" in c.hint


def test_serial_missing_pyserial_warns():
    checks = health.check_serial(active=False,
                                 prober=make_prober({"serial": True},
                                                    feature_ok_map={"serial": False}))
    assert checks[0].status is Status.WARN
    assert checks[0].fix_dists == ("pyserial",)


def test_missing_fix_dists_harvests_device_checks():
    # --only devices still yields installable deps (regression: was "nothing to install")
    rep = health.run_health(only={"devices"}, prober=make_prober({}))
    installable, _ = health.missing_fix_dists(rep)
    assert "opencv-python" in installable and "pyserial" in installable


def test_serial_passive_lists_candidates():
    prober = make_prober({"serial": True})
    checks = health.check_serial(active=False, prober=prober,
                                 lister=lambda: ["COM3 (USB Serial) [1a86:7523]"])
    assert any("COM3" in c.detail for c in checks)


def test_serial_active_requires_port():
    prober = make_prober({"serial": True})
    checks = health.check_serial(active=True, port=None, prober=prober, lister=list)
    probe = next(c for c in checks if c.name == "serial_probe")
    assert probe.status is Status.WARN and "--port" in probe.detail


def test_serial_active_ok_and_silent():
    prober = make_prober({"serial": True})
    ok = health.check_serial(active=True, port="COM3", prober=prober, lister=list,
                             opener=lambda p, b, ch: ("ok", "streaming"))
    assert next(c for c in ok if c.name == "serial_probe").status is Status.OK
    silent = health.check_serial(active=True, port="COM3", prober=prober, lister=list,
                                 opener=lambda p, b, ch: ("silent", "0 valid samples"))
    probe = next(c for c in silent if c.name == "serial_probe")
    assert probe.status is Status.WARN and "baud" in probe.hint


def test_windows_camera_privacy_injected():
    deny = health.check_windows_camera_privacy(reader=lambda: "Deny")
    allow = health.check_windows_camera_privacy(reader=lambda: "Allow")
    # None on non-Windows; on Windows the injected reader drives the verdict.
    assert deny is None or deny.status is Status.WARN
    assert allow is None or allow.status is Status.OK


# --- workspace ------------------------------------------------------------- #

def test_config_file_present_and_absent(tmp_path):
    assert health.check_config_file(str(tmp_path)).status is Status.INFO
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "default.yaml").write_text("x: 1", encoding="utf-8")
    assert health.check_config_file(str(tmp_path)).status is Status.OK


def test_out_writable_probes_without_creating(tmp_path):
    c = health.check_out_writable(str(tmp_path))
    assert c.status is Status.OK and c.detail_key == "detail.out_creatable"
    assert not (tmp_path / "outputs").exists()      # a scan makes no changes
    assert str(tmp_path) in c.detail        # reports the resolved absolute path
    (tmp_path / "outputs").mkdir()
    assert health.check_out_writable(str(tmp_path)).detail_key == "detail.out_writable"
    assert list((tmp_path / "outputs").iterdir()) == []   # probe file cleaned up


def test_out_writable_warns_when_path_is_a_file(tmp_path):
    (tmp_path / "outputs").write_text("x", encoding="utf-8")
    c = health.check_out_writable(str(tmp_path))
    assert c.status is Status.WARN and "not a folder" in c.detail


def test_report_json_round_trip_keeps_i18n_and_fix_handles():
    rep = HealthReport([Check("dep:label:mediapipe", "dependencies", Status.WARN, "missing",
                              hint="pip install mediapipe", feature="label", extra="label",
                              fix_dists=("mediapipe",), detail_key="detail.dep_missing",
                              detail_args={"path": Path("/x")},
                              hint_key="hint.k", hint_args={"n": 1})])
    back = health.report_from_dict(json.loads(json.dumps(health.to_dict(rep))))
    c = back.checks[0]
    assert (c.status, c.fix_dists, c.feature, c.detail_key) == (
        Status.WARN, ("mediapipe",), "label", "detail.dep_missing")
    assert c.detail_args == {"path": str(Path("/x"))}
    assert c.hint_args == {"n": 1}


def test_pip_fix_plan_routes_torch_out():
    rep = HealthReport([Check("a", "dependencies", Status.WARN, fix_dists=("torch", "numpy")),
                        Check("b", "dependencies", Status.FAIL, fix_dists=("mediapipe",))])
    inst, blocked, torch_wanted = health.pip_fix_plan(rep, py=(3, 13))
    assert inst == ["numpy"] and torch_wanted
    assert blocked and "mediapipe" in blocked[0]


def test_disk_headroom_low_and_high(tmp_path):
    low = health.check_disk_headroom(str(tmp_path), usage=(100, 99, 1 * 1024 ** 3))
    high = health.check_disk_headroom(str(tmp_path), usage=(100, 1, 500 * 1024 ** 3))
    assert low.status is Status.WARN and high.status is Status.OK


def test_real_dataset_scipy_missing_is_honest(tmp_path):
    def scan(path):
        raise RuntimeError("scipy is required to scan .mat datasets")
    c = health.check_real_dataset(str(tmp_path), scanner=scan)
    assert c.status is Status.INFO and "could not scan" in c.detail   # not a false "no dataset"


def test_real_dataset_states(tmp_path):
    ok = health.check_real_dataset(str(tmp_path), scanner=lambda p: (2, 0))
    assert ok.status is Status.OK and "2" in ok.detail
    unread = health.check_real_dataset(str(tmp_path), scanner=lambda p: (0, 1))
    assert unread.status is Status.INFO and "unreadable" in unread.detail
    none = health.check_real_dataset(str(tmp_path), scanner=lambda p: (0, 0))
    assert none.status is Status.INFO and "synthetic" in none.detail


# --- fix planning ---------------------------------------------------------- #

def test_missing_fix_dists_blocks_unwheeled():
    r = HealthReport()
    r.add(Check("dep:label:mediapipe", "dependencies", Status.WARN,
                fix_dists=("mediapipe",)))
    r.add(Check("dep:acquire:opencv-python", "dependencies", Status.WARN,
                fix_dists=("opencv-python",)))
    installable, blocked = health.missing_fix_dists(r, py=(3, 13))
    assert "opencv-python" in installable
    assert any("mediapipe" in b for b in blocked)


def test_missing_fix_dists_judges_wheels_by_report_target_version():
    # The report's python_version row is the TARGET interpreter (a picked 3.12 env), even when this
    # code runs on 3.13. mediapipe must be installable for a 3.12 target, blocked for a 3.13 target -
    # so the GUI shows the install button on a 3.12 env instead of hiding it.
    def _rep(ver):
        r = HealthReport()
        r.add(Check("python_version", "system", Status.OK, f"Python {ver}"))
        r.add(Check("dep:label:mediapipe", "dependencies", Status.WARN, fix_dists=("mediapipe",)))
        return r

    inst12, blk12 = health.missing_fix_dists(_rep("3.12.7"))   # no explicit py -> read from report
    assert "mediapipe" in inst12 and not blk12
    inst13, blk13 = health.missing_fix_dists(_rep("3.13.1"))
    assert "mediapipe" not in inst13 and any("mediapipe" in b for b in blk13)


# --- orchestration + render ------------------------------------------------ #

def test_delegated_opencv_gui_ignores_host_dist_list():
    # cv2 present + not headless on the target; an empty dist lister prevents the host's
    # dual-opencv state from leaking into a delegated report.
    prober = make_prober({"cv2": True})
    rep = health.run_health(only={"dependencies"}, prober=prober, dep_prober=prober,
                            abi_check=False, opencv_dist_lister=lambda: set())
    gui = next(c for c in rep.checks if c.name == "opencv_gui")
    assert gui.status is Status.OK        # no false "both opencv builds installed" from host


def test_run_health_only_filter():
    rep = health.run_health(only={"system"}, prober=ALL_PRESENT)
    assert rep.checks and all(c.category == "system" for c in rep.checks)
    assert any(c.name == "python_version" for c in rep.checks)


def test_run_health_workspace(tmp_path):
    rep = health.run_health(root=str(tmp_path), only={"workspace"}, prober=ALL_PRESENT)
    names = {c.name for c in rep.checks}
    assert {"config_file", "out_writable", "disk_headroom", "real_dataset"} <= names


def test_render_report_is_ascii_and_smoke():
    rep = health.run_health(only={"system"}, prober=ALL_PRESENT)
    text = health.render_report(rep)
    assert "setup-ready - system health" in text
    assert text.isascii()                    # never crashes a legacy codepage


def test_to_dict_shape():
    rep = health.run_health(only={"system"}, prober=ALL_PRESENT)
    d = health.to_dict(rep)
    assert set(d) == {"checks", "features", "counts", "verdict"}
    assert isinstance(d["checks"], list) and d["checks"]


def test_videowriter_ok_warn_absent():
    ok = health.check_videowriter(prober=make_prober({"cv2": True}),
                                  writer=lambda: (True, "mp4v encoder OK"))
    assert ok.status is Status.OK
    bad = health.check_videowriter(prober=make_prober({"cv2": True}),
                                   writer=lambda: (False, "0 bytes written"))
    assert bad.status is Status.WARN and "empty" in bad.hint
    assert health.check_videowriter(prober=make_prober({})).status is Status.INFO


def test_find_project_root_walks_up(tmp_path):
    from pathlib import Path
    (tmp_path / "pyproject.toml").write_text("x", encoding="utf-8")
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    assert Path(health.find_project_root(str(sub))) == tmp_path.resolve()
