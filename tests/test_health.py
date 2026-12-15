"""Tests for the full-system health check (pure logic; no hardware, no real installs)."""
import json
from pathlib import Path

from setup_ready import health, profiles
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
    {"numpy": True, "scipy": True, "cv2": True, "serial": True, "mediapipe": True,
     "torch": True},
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


# --- dependency checks ----------------------------------------------------- #

YOLO = profiles.get("yolo")


def _dep(checks, dist):
    return next(c for c in checks if c.name.endswith(":" + dist))


def test_dependencies_required_missing_is_fail_with_fix():
    checks = health.check_dependencies(YOLO, prober=make_prober({"torch": True, "torchvision": True}))
    ul = _dep(checks, "ultralytics")
    assert (ul.name, ul.status, ul.feature) == ("dep:yolo:ultralytics", Status.FAIL, "yolo")
    assert ul.fix_dists == ("ultralytics",) and ul.hint == "pip install ultralytics"
    cv = _dep(checks, "opencv-python")
    assert cv.fix_dists == ("opencv-python>=4.7.0",)       # the project's floor rides along


def test_dependencies_optional_missing_is_warn():
    checks = health.check_dependencies(profiles.get("vision"),
                                       prober=make_prober({"cv2": True, "mediapipe": True,
                                                           "numpy": True}))
    serial = _dep(checks, "pyserial")
    assert serial.status is Status.WARN and serial.fix_dists == ("pyserial",)


def test_dependencies_below_min_version_is_fail_with_upgrade():
    prober = make_prober({"cv2": True}, versions={"cv2": "4.5.1"})
    cv = _dep(health.check_dependencies(YOLO, prober=prober), "opencv-python")
    assert cv.status is Status.FAIL and cv.detail_key == "detail.dep_old"
    assert cv.hint == 'pip install --upgrade "opencv-python>=4.7.0"'


def test_dependencies_torch_family_points_at_the_gpu_installer():
    tv = _dep(health.check_dependencies(YOLO, prober=make_prober({})), "torchvision")
    assert tv.fix_dists == ("torchvision>=0.9.0",) and tv.hint_key == "hint.torch_family"
    assert "--install --packages torchvision" in tv.hint


def test_dependencies_present_is_ok():
    prober = make_prober({"ultralytics": True, "torch": True, "torchvision": True, "cv2": True},
                         versions={"cv2": "4.10.0", "torch": "2.15.0", "torchvision": "0.30.0"})
    assert all(c.status is Status.OK for c in health.check_dependencies(YOLO, prober=prober))


def test_dependencies_serial_not_pyserial_is_warn():
    prober = make_prober({"serial": True}, feature_ok_map={"serial": False},
                         notes={"serial": "module 'serial' is not pyserial"})
    serial = _dep(health.check_dependencies(profiles.get("vision"), prober=prober), "pyserial")
    assert serial.status is Status.WARN and "not pyserial" in serial.detail


def test_overview_is_one_info_row_per_preset_and_probes_each_dist_once():
    seen = []

    def prober(dist, imp):
        seen.append(dist)
        return DepInfo(dist, imp, present=imp in ("torch", "torchvision", "numpy"))

    checks = health.check_dependencies(None, prober=prober, tool_dirs=())
    assert [c.name for c in checks] == [f"profile:{p.id}" for p in profiles.PRESETS]
    by = {c.feature: c for c in checks}
    assert by["pytorch"].status is Status.OK and by["pytorch"].detail_args == {"n": 3}
    assert by["yolo"].status is Status.INFO and "ultralytics" in by["yolo"].detail
    assert by["yolo"].hint == "setup-ready --profile yolo --fix"
    assert len(seen) == len(set(seen))                     # one probe per distribution


def test_overview_counts_a_missing_tool():
    prober = make_prober({"whisper": True, "torch": True, "numba": True, "tiktoken": True})
    checks = health.check_dependencies(None, prober=prober, tool_dirs=())
    w = next(c for c in checks if c.feature == "whisper")
    if health.find_tool("ffmpeg") is None:                 # host-dependent: only when absent
        assert w.status is Status.INFO and "ffmpeg (command)" in w.detail


def test_check_tools_found_and_missing():
    whisper = profiles.get("whisper")
    ok = health.check_tools(whisper, which=lambda name, path=None: "/usr/bin/ffmpeg")
    assert ok[0].status is Status.OK and ok[0].detail_args["path"] == "/usr/bin/ffmpeg"
    miss = health.check_tools(whisper, which=lambda name, path=None: None, system="Darwin")
    assert miss[0].status is Status.FAIL and miss[0].hint == "brew install ffmpeg"
    other = health.check_tools(whisper, which=lambda name, path=None: None, system="Plan9")
    assert other[0].hint == "install ffmpeg and put it on PATH"


def test_find_tool_searches_the_target_env_dirs():
    calls = []

    def which(name, path=None):
        calls.append(path)
        return "/env/bin/ffmpeg" if path else None

    assert health.find_tool("ffmpeg", ("/env/bin",), which) == "/env/bin/ffmpeg"
    assert calls == [None, "/env/bin"]
    assert health.find_tool("ffmpeg", (), lambda n, path=None: None) is None


def test_tool_dirs_for_covers_venv_and_conda_layouts():
    import os
    dirs = health.tool_dirs_for(os.path.join("env", "python"))
    assert "env" in dirs and os.path.join("env", "Library", "bin") in dirs
    assert health.tool_dirs_for(None) == ()


def test_python_floor_warns_below_the_project_minimum():
    comfy = profiles.get("comfyui")
    low = health.check_python_floor(comfy, (3, 11, 9))
    assert low.status is Status.WARN and low.detail_args == {"ver": "3.12", "cur": "3.11"}
    assert health.check_python_floor(comfy, (3, 12, 0)) is None
    assert health.check_python_floor(profiles.get("llm"), (3, 10, 0)) is None


def test_requirements_rows(tmp_path):
    (tmp_path / "requirements.txt").write_text(
        "numpy>=1.25\nfoo-bar==1.0\ntriton; sys_platform == 'never'\n-e ./local\n",
        encoding="utf-8")
    versions = {"numpy": "1.21.0"}
    rows = health.check_requirements(str(tmp_path), version_of=versions.get)
    head, *reqs = rows
    assert head.name == "requirements" and head.status is Status.INFO
    assert head.detail_key == "detail.req_summary_skipped" and head.detail_args["skipped"] == 1
    by = {c.name: c for c in reqs}
    assert set(by) == {"req:numpy", "req:foo-bar"}         # the marker excludes triton
    assert by["req:numpy"].status is Status.FAIL and by["req:numpy"].fix_dists == ("numpy>=1.25",)
    assert by["req:numpy"].detail_key == "detail.req_mismatch"
    assert by["req:foo-bar"].detail_key == "detail.dep_missing"
    versions.update({"numpy": "2.1.0", "foo-bar": "1.0"})
    assert all(c.status is Status.OK for c in health.check_requirements(str(tmp_path),
                                                                         version_of=versions.get)[1:])


def test_requirements_error_is_one_fail_row(tmp_path):
    rows = health.check_requirements(str(tmp_path))
    assert len(rows) == 1 and rows[0].status is Status.FAIL
    assert rows[0].hint_key == "hint.req_error"


def test_run_health_scopes_to_the_profile(tmp_path):
    rep = health.run_health(root=str(tmp_path), profile=profiles.get("llm"),
                            prober=make_prober({}), python_version=(3, 12, 0))
    cats = {c.category for c in rep.checks}
    assert "devices" not in cats and "gpu/torch" not in cats
    assert not any(c.name == "opencv_gui" for c in rep.checks)   # llm has no opencv
    vis = health.run_health(root=str(tmp_path), profile=profiles.get("vision"),
                            prober=make_prober({}), only={"dependencies"})
    assert any(c.name == "opencv_gui" for c in vis.checks)


def test_run_health_requirements_replace_the_package_rows(tmp_path):
    (tmp_path / "requirements.txt").write_text("numpy\n", encoding="utf-8")
    rep = health.run_health(root=str(tmp_path), profile=profiles.PROJECT, only={"dependencies"},
                            requirements=str(tmp_path), version_of=lambda d: "1.0",
                            abi_check=False)
    names = [c.name for c in rep.checks]
    assert names[:2] == ["requirements", "req:numpy"] and not any(n.startswith("dep:") for n in names)


def test_run_health_adds_tools_and_python_floor(tmp_path):
    rep = health.run_health(root=str(tmp_path), profile=profiles.get("comfyui"),
                            only={"system", "dependencies"}, prober=make_prober({}),
                            python_version=(3, 11, 0), abi_check=False)
    assert any(c.name == "python_floor" for c in rep.checks)


def test_missing_fix_dists_skips_info_rows():
    rep = health.run_health(only={"dependencies"}, prober=make_prober({}), abi_check=False)
    assert health.missing_fix_dists(rep) == []             # overview rows are INFO, not to-dos
    rep = health.run_health(only={"dependencies"}, prober=make_prober({}), abi_check=False,
                            profile=profiles.get("llm"))
    assert health.missing_fix_dists(rep) == ["llama-cpp-python", "huggingface-hub"]  # optional = WARN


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
    installable = health.missing_fix_dists(rep)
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
                             opener=lambda p, b: ("ok", "streaming"))
    assert next(c for c in ok if c.name == "serial_probe").status is Status.OK
    silent = health.check_serial(active=True, port="COM3", prober=prober, lister=list,
                                 opener=lambda p, b: ("silent", "no data"))
    probe = next(c for c in silent if c.name == "serial_probe")
    assert probe.status is Status.WARN and "baud" in probe.hint


def test_windows_camera_privacy_injected():
    deny = health.check_windows_camera_privacy(reader=lambda: "Deny")
    allow = health.check_windows_camera_privacy(reader=lambda: "Allow")
    # None on non-Windows; on Windows the injected reader drives the verdict.
    assert deny is None or deny.status is Status.WARN
    assert allow is None or allow.status is Status.OK


# --- workspace ------------------------------------------------------------- #

def test_out_writable_probes_without_creating(tmp_path):
    root = health.check_out_writable(str(tmp_path))      # default: the project folder itself
    assert root.status is Status.OK and root.detail_key == "detail.out_writable"
    assert list(tmp_path.iterdir()) == []                # probe file cleaned up
    c = health.check_out_writable(str(tmp_path), out_root="runs")
    assert c.status is Status.OK and c.detail_key == "detail.out_creatable"
    assert not (tmp_path / "runs").exists()              # a scan makes no changes
    assert str(tmp_path) in c.detail                     # reports the resolved absolute path


def test_out_writable_warns_when_path_is_a_file(tmp_path):
    (tmp_path / "runs").write_text("x", encoding="utf-8")
    c = health.check_out_writable(str(tmp_path), out_root="runs")
    assert c.status is Status.WARN and "not a folder" in c.detail


def test_report_json_round_trip_keeps_i18n_and_fix_handles():
    rep = HealthReport([Check("dep:label:mediapipe", "dependencies", Status.WARN, "missing",
                              hint="pip install mediapipe", feature="label",
                              fix_dists=("mediapipe",), detail_key="detail.dep_missing",
                              detail_args={"path": Path("/x")},
                              hint_key="hint.k", hint_args={"n": 1})])
    back = health.report_from_dict(json.loads(json.dumps(health.to_dict(rep))))
    c = back.checks[0]
    assert (c.status, c.fix_dists, c.feature, c.detail_key) == (
        Status.WARN, ("mediapipe",), "label", "detail.dep_missing")
    assert c.detail_args == {"path": str(Path("/x"))}
    assert c.hint_args == {"n": 1}


def test_pip_fix_plan_routes_the_torch_family_out():
    rep = HealthReport([Check("a", "dependencies", Status.WARN, fix_dists=("torch", "numpy")),
                        Check("b", "dependencies", Status.FAIL,
                              fix_dists=("torchvision>=0.9.0", "mediapipe", "numpy")),
                        Check("c", "dependencies", Status.INFO, fix_dists=("einops",))])
    assert health.pip_fix_plan(rep) == (["numpy", "mediapipe"], ["torch", "torchvision>=0.9.0"])


def test_spec_name():
    assert health.spec_name("numpy>=1.25") == "numpy"
    assert health.spec_name("av[extra]==1") == "av"
    assert health.spec_name("torch") == "torch"


def test_disk_headroom_low_and_high(tmp_path):
    low = health.check_disk_headroom(str(tmp_path), usage=(100, 99, 1 * 1024 ** 3))
    high = health.check_disk_headroom(str(tmp_path), usage=(100, 1, 500 * 1024 ** 3))
    assert low.status is Status.WARN and high.status is Status.OK


# --- fix planning ---------------------------------------------------------- #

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
    assert names == {"out_writable", "disk_headroom"}


def test_render_report_is_ascii_and_smoke():
    rep = health.run_health(only={"system"}, prober=ALL_PRESENT)
    text = health.render_report(rep)
    assert "setup-ready - system health" in text
    assert text.isascii()                    # never crashes a legacy codepage


def test_to_dict_shape():
    rep = health.run_health(only={"system"}, prober=ALL_PRESENT)
    d = health.to_dict(rep)
    assert set(d) == {"checks", "profiles", "counts", "verdict"}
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


def test_requirements_with_their_own_index_get_no_per_package_fix(tmp_path):
    (tmp_path / "requirements.txt").write_text(
        "--index-url https://pkgs.example.invalid/simple\nacme-utils\n", encoding="utf-8")
    head, row = health.check_requirements(str(tmp_path), version_of=lambda d: None)
    assert row.status is Status.FAIL and row.fix_dists == ()            # no PyPI one-click
    assert row.hint.startswith("pip install -r ") and "requirements.txt" in row.hint
    assert head.hint_key == "hint.req_whole_file" and head.hint_args["cmd"] == row.hint
    rep = HealthReport([head, row])
    assert health.missing_fix_dists(rep) == []                         # fix-all skips it too


def test_check_pip_reads_the_target_and_points_at_ensurepip():
    ok = health.check_pip(lambda d: "24.0" if d == "pip" else None)
    assert ok.status is Status.OK and ok.detail == "pip 24.0"
    missing = health.check_pip(lambda d: None)
    assert missing.status is Status.WARN and missing.category == "system"
    assert "ensurepip" in missing.hint and missing.hint_key == "hint.pip_missing"
    assert health.check_pip().detail_key in ("detail.pip_ok", "detail.pip_missing")   # local default
