"""Tests for the environment provisioner / GPU doctor (pure logic, no hardware)."""
import json
import os
import sys
import types

import pytest

import setup_ready
from setup_ready import doctor, profiles, winproc
from setup_ready.health import Status


def test_version_tuple():
    assert doctor.version_tuple("12.8") == (12, 8)
    assert doctor.version_tuple("12") == (12, 0)
    assert doctor.version_tuple("550.54.14") == (550, 54)
    assert doctor.version_tuple("") is None
    assert doctor.version_tuple("none") is None


def test_parse_nvidia_smi_header():
    text = (
        "+-----------------------------------------------------------------------------+\n"
        "| NVIDIA-SMI 550.54.14   Driver Version: 550.54.14   CUDA Version: 12.8    |\n"
        "|-------------------------------+----------------------+----------------------+\n"
    )
    h = doctor.parse_nvidia_smi_header(text)
    assert h["driver_version"] == "550.54.14"
    assert h["cuda_max"] == "12.8"


def test_parse_nvidia_smi_header_missing():
    h = doctor.parse_nvidia_smi_header("no gpu here")
    assert h["driver_version"] is None and h["cuda_max"] is None


def test_parse_nvidia_smi_csv():
    text = ("NVIDIA GeForce RTX 3080, 550.54.14, 10240 MiB\n"
            "NVIDIA GeForce RTX 3080, 550.54.14, 10240 MiB\n")
    gpus = doctor.parse_nvidia_smi_csv(text)
    assert len(gpus) == 2
    assert gpus[0]["name"] == "NVIDIA GeForce RTX 3080"
    assert gpus[0]["driver_version"] == "550.54.14"
    assert gpus[0]["memory_total"] == "10240 MiB"


def test_parse_os_release():
    text = 'ID=ubuntu\nID_LIKE=debian\nVERSION_ID="24.04"\nNAME="Ubuntu"\n'
    osr = doctor.parse_os_release(text)
    assert osr["ID"] == "ubuntu"
    assert osr["VERSION_ID"] == "24.04"
    assert osr["ID_LIKE"] == "debian"


def test_distro_family():
    assert doctor.distro_family({"ID": "ubuntu", "ID_LIKE": "debian"}) == "apt"
    assert doctor.distro_family({"ID": "rocky", "ID_LIKE": "rhel fedora"}) == "dnf"
    assert doctor.distro_family({"ID": "manjaro", "ID_LIKE": "arch"}) == "pacman"
    assert doctor.distro_family({"ID": "centos"}) == "dnf"  # no ID_LIKE
    assert doctor.distro_family({"ID": "weirdos"}) is None


def test_select_wheel_cuda_ceiling():
    w = doctor.select_wheel("Linux", "x86_64", True, "12.8")
    assert w["channel"] == "cu128"
    assert w["index_url"].endswith("/cu128")


def test_select_wheel_picks_highest_below_ceiling():
    # driver caps at 12.4 -> cu124 is the highest known wheel <= 12.4
    w = doctor.select_wheel("Linux", "x86_64", True, "12.4")
    assert w["channel"] == "cu124"


def test_select_wheel_cpu_when_no_gpu():
    w = doctor.select_wheel("Linux", "x86_64", False, None)
    assert w["channel"] == "cpu"
    assert w["index_url"] == doctor.CPU_INDEX_URL
    assert "no NVIDIA GPU" in w["reason"]


def test_select_wheel_gpu_present_unknown_cuda_reason():
    # GPU present but cuda_max unknown must not claim "no NVIDIA GPU detected"
    w = doctor.select_wheel("Linux", "x86_64", True, None)
    assert w["channel"] == "cpu"
    assert "no NVIDIA GPU" not in w["reason"] and "unknown" in w["reason"].lower()


def test_elevate_argv_reruns_as_module(monkeypatch):
    # the elevated relaunch must use -m setup_ready.doctor, not the doctor.py script path
    monkeypatch.setattr(doctor.sys, "argv",
                        [r"C:\x\src\setup_ready\doctor.py", "--system-cuda", "--elevate"])
    argv = doctor._elevate_argv()
    assert argv[:2] == ["-m", "setup_ready.doctor"]
    assert "--system-cuda" in argv
    assert not any(a.endswith("doctor.py") for a in argv)


def test_select_wheel_driver_too_old():
    w = doctor.select_wheel("Linux", "x86_64", True, "10.2")
    assert w["channel"] == "cpu"


def test_select_wheel_macos_arm_is_mps():
    w = doctor.select_wheel("Darwin", "arm64", False, None)
    assert w["channel"] == "mps"
    assert w["index_url"] is None


def test_select_wheel_macos_intel_is_cpu_no_index():
    w = doctor.select_wheel("Darwin", "x86_64", False, None)
    assert w["channel"] == "cpu"
    assert w["index_url"] is None


def test_pip_install_command():
    cmd = doctor.pip_install_command(doctor.WHL_BASE + "cu128", ["torch"], "py")
    assert cmd[:5] == ["py", "-m", "pip", "install", "--upgrade"]
    assert "--index-url" in cmd and cmd[-1].endswith("/cu128")


def test_pip_install_command_no_index_for_macos():
    cmd = doctor.pip_install_command(None, ["torch"], "py")
    assert "--index-url" not in cmd


def test_ltt_install_commands():
    cmds = doctor.ltt_install_commands(["torch"], "py")
    assert any("light-the-torch" in " ".join(c) for c in cmds)
    assert any("light_the_torch" in " ".join(c) and "install" in c for c in cmds)


def test_system_cuda_commands_windows():
    cmds = doctor.system_cuda_commands(None, "Windows")
    assert cmds and "winget" in cmds[0]["command"]
    assert cmds[0]["needs_admin"] is True


def test_system_cuda_commands_apt():
    cmds = doctor.system_cuda_commands("apt", "Linux")
    assert cmds and "cuda-keyring" in cmds[0]["command"]


def test_build_plan_default_no_admin_install():
    state = {
        "os": {"system": "Windows", "release": "11", "machine": "AMD64",
               "python": "3.12", "python_exe": "py", "is_admin": False,
               "distro_family": None, "os_release_id": None},
        "gpu": {"has_gpu": True, "driver_version": "550.0", "cuda_max": "12.8", "gpus":
                [{"name": "RTX 3080"}]},
        "torch": {"installed": False},
        "recommended": doctor.select_wheel("Windows", "AMD64", True, "12.8"),
    }
    plan = doctor.build_plan(state, ["torch"])
    assert plan.primary
    assert plan.primary[0].step.startswith("install-torch")
    assert plan.primary[0].needs_admin is False  # wheel install never needs admin


def test_build_plan_does_not_auto_downgrade_working_cuda_torch():
    # GPU present but cuda_max unknown -> cpu recommendation; a working CUDA torch is
    # already installed, so the install would downgrade it -> must be manual (not auto-run).
    state = {
        "os": {"system": "Linux", "release": "6", "machine": "x86_64", "python": "3.12",
               "python_exe": "py", "is_admin": False, "distro_family": None,
               "os_release_id": None, "os_release_version": None},
        "gpu": {"has_gpu": True, "driver_version": "550", "cuda_max": None, "gpus": [{"name": "x"}]},
        "torch": {"installed": True, "version": "2.4.0", "version_cuda": "12.4",
                  "cuda_available": True},
        "recommended": doctor.select_wheel("Linux", "x86_64", True, None),   # -> cpu
    }
    install = doctor.build_plan(state, ["torch"]).primary[0]
    assert install.step.startswith("install-torch")
    assert install.manual is True


def test_build_plan_ltt():
    state = {
        "os": {"system": "Linux", "release": "6", "machine": "x86_64", "python": "3.12",
               "python_exe": "py", "is_admin": False, "distro_family": "apt",
               "os_release_id": "ubuntu"},
        "gpu": {"has_gpu": True, "driver_version": "550", "cuda_max": "12.8", "gpus": [{"name": "x"}]},
        "torch": {"installed": False},
        "recommended": doctor.select_wheel("Linux", "x86_64", True, "12.8"),
    }
    plan = doctor.build_plan(state, ["torch"], use_ltt=True)
    assert any("light" in a.command.lower() for a in plan.primary)


def test_build_plan_system_cuda_is_admin_and_danger():
    state = {
        "os": {"system": "Linux", "release": "6", "machine": "x86_64", "python": "3.12",
               "python_exe": "py", "is_admin": False, "distro_family": "dnf",
               "os_release_id": "rocky"},
        "gpu": {"has_gpu": True, "driver_version": "550", "cuda_max": "12.8", "gpus": [{"name": "x"}]},
        "torch": {"installed": False},
        "recommended": doctor.select_wheel("Linux", "x86_64", True, "12.8"),
    }
    plan = doctor.build_plan(state, ["torch"], system_cuda=True)
    sysact = [a for a in plan.primary if a.step == "system-cuda-toolkit"]
    assert sysact and sysact[0].needs_admin and sysact[0].danger


def test_build_plan_no_gpu_adds_driver_note():
    state = {
        "os": {"system": "Linux", "release": "6", "machine": "x86_64", "python": "3.12",
               "python_exe": "py", "is_admin": False, "distro_family": "apt",
               "os_release_id": "ubuntu"},
        "gpu": {"has_gpu": False, "driver_version": None, "cuda_max": None, "gpus": []},
        "torch": {"installed": False},
        "recommended": doctor.select_wheel("Linux", "x86_64", False, None),
    }
    plan = doctor.build_plan(state, ["torch"])
    assert any("driver" in n.lower() for n in plan.notes)


def test_is_admin_returns_bool():
    assert isinstance(doctor.is_admin(), bool)


def test_detect_os_runs():
    osi = doctor.detect_os()
    assert "system" in osi and isinstance(osi["is_admin"], bool)


def test_render_report_smoke():
    state = doctor.detect()
    plan = doctor.build_plan(state, ["torch"])
    text = doctor.render_report(state, plan)
    assert "setup-ready environment doctor" in text
    assert "recommendation" in text


# --- regression tests for review-confirmed bugs --------------------------- #

def _state(system="Windows", machine="AMD64", python_exe="py", **gpu):
    g = {"has_gpu": True, "driver_version": "550", "cuda_max": "12.8", "gpus": [{"name": "x"}]}
    g.update(gpu)
    return {
        "os": {"system": system, "release": "x", "machine": machine, "python": "3.12",
               "python_exe": python_exe, "is_admin": False, "distro_family": None,
               "os_release_id": None, "os_release_version": None},
        "gpu": g,
        "torch": {"installed": False},
        "recommended": doctor.select_wheel(system, machine, g["has_gpu"], g.get("cuda_max")),
    }


def test_install_action_keeps_argv_with_spaced_python_path():
    # Bug 1: a spaced interpreter path must survive as a single argv element.
    py = r"C:\Program Files\Python312\python.exe"
    plan = doctor.build_plan(_state(python_exe=py), ["torch"])
    a = plan.primary[0]
    assert a.argv is not None
    assert a.argv[0] == py                       # not split on the space
    assert a.command.split() != a.argv           # the joined string WOULD corrupt it
    assert "torch" in a.argv and "--index-url" in a.argv


def test_dry_run_never_prompts_or_executes():
    # Bug 2: dry-run must not call input() even for a danger action.
    acts = [doctor.Action("danger-step", "echo nope", danger=True)]
    res = doctor.run_actions(acts, assume_yes=False, dry_run=True, allow_elevate=False)
    assert res[0]["status"] == "dry-run"          # if input() were hit, EOFError would fail this


def test_manual_action_is_not_executed():
    # Manual (template) actions are printed, not run.
    acts = [doctor.Action("system-cuda-toolkit", "this-binary-does-not-exist --x",
                          needs_admin=True, danger=True, manual=True)]
    res = doctor.run_actions(acts, assume_yes=False, dry_run=False, allow_elevate=False)
    assert res[0]["status"] == "manual"
    assert "returncode" not in res[0]


def test_nvidia_arch():
    assert doctor.nvidia_arch("x86_64") == "x86_64"
    assert doctor.nvidia_arch("AMD64") == "x86_64"
    assert doctor.nvidia_arch("aarch64") == "sbsa"
    assert doctor.nvidia_arch("arm64") == "sbsa"


def test_nvidia_distro_tag():
    assert doctor.nvidia_distro_tag("ubuntu", "24.04") == "ubuntu2404"
    assert doctor.nvidia_distro_tag("debian", "12") == "debian12"
    assert doctor.nvidia_distro_tag("rocky", "9.4") == "rhel9"
    assert doctor.nvidia_distro_tag("fedora", "41") == "fedora41"
    assert doctor.nvidia_distro_tag("weirdos", "1") is None
    assert doctor.nvidia_distro_tag("ubuntu", None) is None


def test_system_cuda_commands_substitutes_placeholders():
    # Bug 3: known distro -> no leftover $ placeholders.
    cmds = doctor.system_cuda_commands("apt", "Linux", distro_tag="ubuntu2404", arch="x86_64")
    assert cmds and "$" not in cmds[0]["command"]
    assert "ubuntu2404" in cmds[0]["command"]
    # unknown distro -> placeholder remains (caller flags it manual)
    cmds2 = doctor.system_cuda_commands("apt", "Linux", distro_tag=None, arch="x86_64")
    assert "$DISTRO" in cmds2[0]["command"]


def test_build_plan_system_cuda_manual_when_distro_unknown():
    st = _state(system="Linux", machine="x86_64")
    st["os"]["distro_family"] = "apt"  # but no os_release_id/version -> unknown tag
    plan = doctor.build_plan(st, ["torch"], system_cuda=True)
    sysact = next(a for a in plan.primary if a.step == "system-cuda-toolkit")
    assert sysact.manual is True
    assert "$DISTRO" in sysact.command


def test_build_plan_system_cuda_resolved_when_distro_known():
    st = _state(system="Linux", machine="x86_64")
    st["os"].update(distro_family="apt", os_release_id="ubuntu", os_release_version="24.04")
    plan = doctor.build_plan(st, ["torch"], system_cuda=True)
    sysact = next(a for a in plan.primary if a.step == "system-cuda-toolkit")
    assert sysact.manual is False
    assert "$" not in sysact.command and "ubuntu2404" in sysact.command


def test_main_rejects_malicious_backend():
    rc = doctor.main(["--backend", "cpu --extra-index-url http://evil.example"])
    assert rc == 2


def test_main_accepts_valid_backend(capsys):
    rc = doctor.main(["--backend", "cu128"])
    assert rc == 0
    assert "cu128" in capsys.readouterr().out


# --- health-check orchestration in doctor.py ------------------------------ #

def _detect_state(installed=True, cuda=True, has_gpu=True):
    return {
        "gpu": {"has_gpu": has_gpu, "driver_version": "550", "cuda_max": "12.8",
                "gpus": [{"name": "RTX 4090"}]},
        "torch": {"installed": installed, "version": "2.4.0",
                  "version_cuda": "12.1" if cuda else None, "cuda_available": cuda,
                  "device_name": "RTX 4090" if cuda else None, "mps_available": False},
        "recommended": doctor.select_wheel("Linux", "x86_64", has_gpu, "12.8"),
        "os": {"python_exe": "py"},
    }


def test_torch_checks_ok_when_cuda_available():
    checks = doctor.torch_checks(_detect_state(cuda=True))
    names = {c.name for c in checks}
    assert {"gpu_driver", "torch_build", "torch_reco"} <= names
    assert next(c for c in checks if c.name == "torch_build").status is Status.OK


def test_torch_checks_warns_cpu_wheel_with_gpu():
    # genuine CPU-only wheel (version_cuda None) + GPU -> "reinstall a CUDA wheel"
    checks = doctor.torch_checks(_detect_state(installed=True, cuda=False, has_gpu=True))
    build = next(c for c in checks if c.name == "torch_build")
    assert build.status is Status.WARN and "CPU-only" in build.detail


def test_torch_checks_gpu_unknown_cuda_hint_not_reinstall():
    # GPU present but cuda_max unknown -> recommended channel is cpu; the hint must not
    # say "reinstall a CUDA wheel" while pointing at the cpu index.
    st = _detect_state(installed=True, cuda=False, has_gpu=True)
    st["gpu"]["cuda_max"] = None
    st["torch"]["version_cuda"] = None
    st["recommended"] = doctor.select_wheel("Linux", "x86_64", True, None)   # -> cpu channel
    build = next(c for c in doctor.torch_checks(st) if c.name == "torch_build")
    assert build.status is Status.WARN
    assert "could not be determined" in build.detail
    assert "driver" in build.hint and "whl/cpu" not in build.hint


def test_torch_checks_cuda_too_old_not_undetermined():
    # driver reports an old CUDA (10.2) too old for any wheel -> not "could not be determined"
    st = _detect_state(installed=True, cuda=False, has_gpu=True)
    st["gpu"]["cuda_max"] = "10.2"
    st["torch"]["version_cuda"] = None
    st["recommended"] = doctor.select_wheel("Linux", "x86_64", True, "10.2")   # -> cpu
    build = next(c for c in doctor.torch_checks(st) if c.name == "torch_build")
    assert build.status is Status.WARN
    assert "10.2" in build.detail and "could not be determined" not in build.detail


def test_run_actions_dry_run_does_not_elevate(monkeypatch):
    calls = []
    monkeypatch.setattr(doctor, "is_admin", lambda: False)
    monkeypatch.setattr(doctor, "elevate_relaunch", lambda *a, **k: calls.append(1) or True)
    acts = [doctor.Action("system-cuda", "winget install ...", needs_admin=True)]
    res = doctor.run_actions(acts, assume_yes=True, dry_run=True, allow_elevate=True)
    assert not calls                              # no UAC relaunch under --dry-run
    assert res[0]["status"] == "dry-run"


def test_torch_checks_cuda_wheel_but_runtime_unavailable():
    # CUDA wheel present (version_cuda set) but cuda unavailable -> NOT "CPU-only"
    st = _detect_state(installed=True, cuda=False, has_gpu=True)
    st["torch"]["version_cuda"] = "12.8"
    build = next(c for c in doctor.torch_checks(st) if c.name == "torch_build")
    assert build.status is Status.WARN
    assert "CUDA 12.8 build" in build.detail and "CPU-only" not in build.detail
    assert "driver" in build.hint            # points at the driver/runtime, not a reinstall


def test_torch_checks_warns_when_torch_missing():
    checks = doctor.torch_checks(_detect_state(installed=False, cuda=False, has_gpu=False))
    build = next(c for c in checks if c.name == "torch_build")
    assert build.status is Status.WARN and "not installed" in build.detail


def test_main_health_json_is_valid(capsys):
    rc = doctor.main(["--only", "system", "--json"])
    data = json.loads(capsys.readouterr().out)   # stdout must be pure JSON
    assert "checks" in data and rc in (0, 1)


def test_main_default_routes_to_health(capsys):
    rc = doctor.main(["--only", "workspace"])
    assert "system health" in capsys.readouterr().out and rc in (0, 1)


def test_detect_torch_survives_namespace_torch(monkeypatch):
    # PEP-420 namespace 'torch' leftover: import succeeds but torch.version is absent.
    import sys
    import types
    monkeypatch.setattr(doctor, "_torch_on_disk", lambda: True)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    info = doctor.detect_torch()                    # must not raise AttributeError
    assert info["installed"] is True and info["version_cuda"] is None


def test_verify_torch_survives_namespace_torch(monkeypatch):
    import sys
    import types
    monkeypatch.setattr(doctor, "_torch_on_disk", lambda: True)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    out = doctor.verify_torch()                     # must not raise AttributeError
    assert out["installed"] is True


def test_torch_checks_broken_import():
    st = _detect_state()
    st["torch"] = {"installed": True, "import_error": "WinError 126 loading fbgemm.dll"}
    build = next(c for c in doctor.torch_checks(st) if c.name == "torch_build")
    assert build.status is Status.WARN and "fails to import" in build.detail


def test_provision_delegation_reports_target_python_version(capsys, monkeypatch):
    # --install --python <3.11 target> must report the target's version, not the binary's
    monkeypatch.setattr(doctor.envprobe, "resolve_target_python",
                        lambda explicit=None: ("/t/py311",
                                               {"version": [3, 11, 9], "torch": {"installed": False}}))
    monkeypatch.setattr(doctor, "detect", lambda: {
        "os": {"system": "Linux", "release": "x", "machine": "x86_64", "python": "3.13.13",
               "python_exe": "/frozen", "is_admin": False, "distro_family": None,
               "os_release_id": None, "os_release_version": None},
        "gpu": {"has_gpu": False, "driver_version": None, "cuda_max": None, "gpus": []},
        "torch": {"installed": False},
        "recommended": doctor.select_wheel("Linux", "x86_64", False, None),
    })
    rc = doctor.main(["--install", "--dry-run", "--json", "--python", "/t/py311"])
    data = json.loads(capsys.readouterr().out)
    assert data["state"]["os"]["python"] == "3.11.9"          # target's, not 3.13.13
    assert data["state"]["os"]["python_exe"] == "/t/py311"
    assert rc == 0


def test_provision_delegation_refuses_unprobeable_target(monkeypatch):
    monkeypatch.setattr(doctor, "detect", lambda: {
        "os": {"system": "Linux", "release": "x", "machine": "x86_64", "python": "3.13.13",
               "python_exe": "/frozen", "is_admin": False, "distro_family": None,
               "os_release_id": None, "os_release_version": None},
        "gpu": {"has_gpu": False, "driver_version": None, "cuda_max": None, "gpus": []},
        "torch": {"installed": False},
        "recommended": doctor.select_wheel("Linux", "x86_64", False, None),
    })
    monkeypatch.setattr(doctor.envprobe, "resolve_target_python",
                        lambda explicit=None: ("/bad/py", None))     # resolves, probe fails
    assert doctor.main(["--install", "--python", "/bad/py"]) == 2    # refuse, don't leak


def test_main_install_declines_on_closed_stdin(capsys, monkeypatch):
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO(""))     # closed/empty stdin, no --yes
    rc = doctor.main(["--install", "--backend", "cpu"])
    assert rc == 0                                         # declined cleanly, no EOFError
    assert "Aborted." in capsys.readouterr().out


def _canned_probe(numpy_present=True):
    return {
        "ok": True, "version": [3, 12, 3], "executable": "/t/python",
        "dists": {"numpy": {"present": numpy_present, "version": "2.1.0", "feature_ok": True,
                            "note": ""},
                  "scipy": {"present": True, "version": "1.13", "feature_ok": True, "note": ""}},
        "torch": {"installed": True, "version": "2.4.0", "version_cuda": "12.4",
                  "cuda_available": True, "device_name": "RTX", "mps_available": False},
    }


def test_delegated_report_uses_external_probe():
    probe = _canned_probe()
    rep = doctor._delegated_report(False, 0, None, {"system", "dependencies"}, "/t/py", probe,
                                   profiles.get("vision"))
    names = {c.name for c in rep.checks}
    assert "target_python" in names
    numpy_c = next(c for c in rep.checks if c.name == "dep:vision:numpy")
    assert numpy_c.status is Status.OK and "2.1.0" in numpy_c.detail


def test_delegated_report_no_target_says_install_python():
    rep = doctor._delegated_report(False, 0, None, {"system", "dependencies"}, None, None)
    tp = next(c for c in rep.checks if c.name == "target_python")
    assert tp.status is Status.WARN and "no Python" in tp.detail


def test_delegated_report_unprobeable_target_no_version_leak():
    # target path given but probe failed -> must NOT report the binary's own version
    rep = doctor._delegated_report(False, 0, None, {"system", "dependencies"}, "/bad/python", None)
    tp = next(c for c in rep.checks if c.name == "target_python")
    assert tp.status is Status.WARN and "could not probe" in tp.detail
    assert not any(c.name == "python_version" for c in rep.checks)


def test_build_report_frozen_delegates_never_self_execs(monkeypatch):
    # Regression (infinite GUI window loop): a frozen binary's sys.executable IS the app, so the
    # local checks that spawn [sys.executable, "-c", ...] (check_accelerators / torch) would
    # relaunch the app forever. When frozen, build_report MUST delegate and never run them.
    monkeypatch.setattr(doctor, "is_frozen", lambda: True)

    def _boom(*a, **k):
        raise AssertionError("check_accelerators must not run when frozen (would exec the app)")

    monkeypatch.setattr(doctor.health, "check_accelerators", _boom)
    monkeypatch.setattr(doctor.envprobe, "resolve_target_python", lambda explicit=None, **k: (None, None))
    rep = doctor.build_report(only={"system", "gpu/torch"})       # must not raise / not loop
    # no usable external target -> a clear "install/pass Python" signal, not a leaked self-probe
    assert any(c.name == "python_pipeline" for c in rep.checks)


def test_build_report_coerces_sys_executable_to_autoresolve(monkeypatch):
    # A GUI env picker defaulting to sys.executable must not be handed back as a real interpreter
    # target (under a frozen binary that is the app itself) - build_report coerces it to None.
    monkeypatch.setattr(doctor, "is_frozen", lambda: True)
    seen = {}
    monkeypatch.setattr(doctor.envprobe, "resolve_target_python",
                        lambda explicit=None, **k: (seen.setdefault("explicit", explicit), (None, None))[1])
    doctor.build_report(python=sys.executable, only={"system"})
    assert seen["explicit"] is None


def test_build_report_local_when_not_frozen(monkeypatch):
    # Normal interpreter, no explicit target (or the running interpreter itself) -> the local
    # report, computed in an isolated child process (never imported into the caller).
    monkeypatch.setattr(doctor, "is_frozen", lambda: False)
    called = []
    monkeypatch.setattr(doctor, "isolated_local_report",
                        lambda *a, **k: (called.append(a), "LOCAL")[1])
    assert doctor.build_report(only={"system"}) == "LOCAL"
    assert doctor.build_report(python=sys.executable, only={"system"}) == "LOCAL"
    assert len(called) == 2


def test_isolated_local_report_round_trips_the_cli_json():
    # Real child process: the rebuilt report carries the same checks + i18n handles as in-process.
    rep = doctor.isolated_local_report(only={"system"})
    local = doctor.build_local_report(only={"system"})
    assert [c.name for c in rep.checks] == [c.name for c in local.checks]
    pv = next(c for c in rep.checks if c.name == "python_version")
    assert pv.detail_key == "detail.python_version" and pv.detail_args["ver"]


def test_isolated_local_report_passes_flags_and_reports_child_failure():
    seen = {}

    def runner(cmd, **kw):
        seen["cmd"] = cmd
        return types.SimpleNamespace(returncode=3, stdout="not json", stderr="Traceback: boom")

    with pytest.raises(RuntimeError, match=r"exit 3.*boom"):
        doctor.isolated_local_report(probe=True, camera=2, port="COM5",
                                     only={"devices", "system"}, runner=runner)
    cmd = seen["cmd"]
    assert cmd[:4] == winproc.python_m(sys.executable, "setup_ready.doctor", "--json")
    assert cmd[cmd.index("--camera") + 1] == "2" and "--probe" in cmd
    assert cmd[cmd.index("--port") + 1] == "COM5"
    assert cmd[cmd.index("--only") + 1:] == ["devices", "system"]


def test_delegated_report_includes_target_accelerators(monkeypatch):
    # The delegated (frozen / --python) report must probe the TARGET interpreter's ONNX Runtime
    # accelerators, so a frozen scan shows the same accelerators row (+ install hint) as the local
    # report and stays consistent with the accelerator self-test. It must target the external
    # interpreter, never sys.executable (the frozen app).
    from setup_ready.health import Check
    called = {}
    monkeypatch.setattr(doctor, "detect", lambda: {"os": {}})
    monkeypatch.setattr(doctor, "torch_checks", lambda state: [])
    monkeypatch.setattr(doctor.health, "check_accelerators",
                        lambda python_exe=None, **k: (called.__setitem__("py", python_exe),
                        Check("accelerators", "gpu/torch", Status.INFO, "x"))[1])
    rep = doctor._delegated_report(False, 0, None, {"gpu/torch"}, "/t/py", _canned_probe())
    assert any(c.name == "accelerators" for c in rep.checks)
    assert called["py"] == "/t/py"                        # probed the target, not the frozen app


def test_delegated_numpy_abi_fail_and_ok():
    fail = doctor._delegated_numpy_abi(
        {"numpy_abi": {"numpy_major": 2, "broken": ["scipy: compiled against numpy API"]},
         "torch": {}})
    assert fail.status is Status.FAIL and "scipy" in fail.detail
    ok = doctor._delegated_numpy_abi({"numpy_abi": {"numpy_major": 2, "broken": []}, "torch": {}})
    assert ok.status is Status.OK and ok.detail_key == "detail.abi_none"   # nothing to vouch for
    some = doctor._delegated_numpy_abi({"numpy_abi": {"numpy_major": 2, "broken": [],
                                                      "tested": ["scipy"]},
                                        "torch": {"installed": True}})
    assert some.detail_args == {"major": 2, "deps": "scipy, torch"}


def test_delegated_numpy_abi_nonabi_failure_is_warn():
    # a non-ABI import failure on the target (e.g. missing .so) is WARN, not FAIL
    warn = doctor._delegated_numpy_abi({"numpy_abi": {"numpy_major": 2,
        "broken": ["scipy: libgfortran.so.5: cannot open shared object file"]}, "torch": {}})
    assert warn.status is Status.WARN
    fail = doctor._delegated_numpy_abi({"numpy_abi": {"numpy_major": 2,
        "broken": ["scipy: module compiled against API version numpy"]}, "torch": {}})
    assert fail.status is Status.FAIL


def test_verify_target_unprobeable_returns_2(monkeypatch):
    import types
    monkeypatch.setattr(doctor.envprobe, "resolve_target_python",
                        lambda explicit=None: ("/bad/exe", None))   # exe resolves, probe fails
    assert doctor._verify_target(types.SimpleNamespace(python="/bad/exe", json=False)) == 2


def test_verify_target_from_probe(monkeypatch):
    import types
    monkeypatch.setattr(doctor.envprobe, "resolve_target_python",
                        lambda explicit=None: ("/t/py", {"torch": {
                            "installed": True, "version": "2.4.0", "version_cuda": "12.4",
                            "cuda_available": True, "device_name": "RTX"}}))
    assert doctor._verify_target(types.SimpleNamespace(python="/t/py", json=False)) == 0
    monkeypatch.setattr(doctor.envprobe, "resolve_target_python",
                        lambda explicit=None, **k: (None, None))
    assert doctor._verify_target(types.SimpleNamespace(python=None, json=False)) == 2


def test_run_fix_installs_the_torch_family_first_from_the_gpu_index(monkeypatch):
    from setup_ready.health import Check, HealthReport
    calls = []
    monkeypatch.setattr(doctor.subprocess, "call", lambda cmd, **k: calls.append(cmd) or 0)
    monkeypatch.setattr(doctor, "detect", lambda: {"recommended": {"index_url": "https://idx/cu128"}})
    rep = HealthReport([Check("dep:yolo:ultralytics", "dependencies", Status.FAIL,
                              fix_dists=("ultralytics",)),
                        Check("dep:yolo:torch", "dependencies", Status.FAIL,
                              fix_dists=("torch>=1.8.0",)),
                        Check("profile:llm", "dependencies", Status.INFO,
                              fix_dists=("llama-cpp-python",))])      # INFO: never installed
    assert doctor._run_fix(types.SimpleNamespace(yes=True, dry_run=False), rep,
                           python_exe="/t/py") == 0
    assert calls == [["/t/py", "-m", "pip", "install", "--upgrade", "torch>=1.8.0",
                      "--index-url", "https://idx/cu128"],
                     ["/t/py", "-m", "pip", "install", "--upgrade", "ultralytics"]]


def test_run_fix_stops_after_a_failed_step(monkeypatch):
    from setup_ready.health import Check, HealthReport
    calls = []
    monkeypatch.setattr(doctor.subprocess, "call", lambda cmd, **k: calls.append(cmd) or 3)
    monkeypatch.setattr(doctor, "detect", lambda: {"recommended": {}})
    rep = HealthReport([Check("a", "dependencies", Status.FAIL, fix_dists=("torch", "numpy"))])
    assert doctor._run_fix(types.SimpleNamespace(yes=True, dry_run=False), rep,
                           python_exe="/t/py") == 3
    assert calls == [["/t/py", "-m", "pip", "install", "--upgrade", "torch"]]   # no index: PyPI


def test_run_fix_adds_pip_first_to_a_target_without_it(monkeypatch):
    from setup_ready.health import Check, HealthReport
    calls = []
    monkeypatch.setattr(doctor.subprocess, "call", lambda cmd, **k: calls.append(cmd) or 0)
    monkeypatch.setattr(doctor, "detect", lambda: {"recommended": {}})
    rep = HealthReport([Check("pip", "system", Status.WARN),
                        Check("a", "dependencies", Status.FAIL, fix_dists=("numpy",))])
    assert doctor._run_fix(types.SimpleNamespace(yes=True, dry_run=False), rep,
                           python_exe="/t/py") == 0
    assert calls == [["/t/py", "-m", "ensurepip", "--upgrade"],
                     ["/t/py", "-m", "pip", "install", "--upgrade", "numpy"]]


def test_run_fix_points_a_whole_only_project_at_its_own_install(monkeypatch, capsys, tmp_path):
    from setup_ready import health
    calls = []
    monkeypatch.setattr(doctor.subprocess, "call", lambda cmd, **k: calls.append(cmd) or 0)
    (tmp_path / "requirements.txt").write_text("-i https://x.invalid/simple\nacme-utils\n",
                                               encoding="utf-8")
    rep = health.HealthReport(health.check_requirements(str(tmp_path), version_of=lambda d: None))
    assert doctor._run_fix(types.SimpleNamespace(yes=True, dry_run=False), rep,
                           python_exe="/t/py") == 0
    err = capsys.readouterr().err
    assert not calls and "not installing package by package" in err and "pip install -r" in err


def test_elevate_argv_frozen_reruns_binary(monkeypatch):
    monkeypatch.setattr(doctor, "is_frozen", lambda: True)
    monkeypatch.setattr(doctor.sys, "argv",
                        ["/dist/setup-ready.exe", "--system-cuda", "--elevate"])
    assert doctor._elevate_argv() == ["--system-cuda", "--elevate"]   # no -m; re-runs the exe


def test_run_fix_no_target_python_refuses(monkeypatch):
    import types

    from setup_ready.health import HealthReport
    calls = []
    monkeypatch.setattr(doctor.subprocess, "call", lambda *a, **k: calls.append(a) or 0)
    doctor._run_fix(types.SimpleNamespace(fix=True, yes=True, dry_run=False),
                    HealthReport(), python_exe=None)
    assert not calls                              # no target -> no pip into the frozen binary


def test_run_fix_dry_run_does_not_install(monkeypatch):
    import types

    from setup_ready.health import Check, HealthReport
    calls = []
    monkeypatch.setattr(doctor.subprocess, "call", lambda *a, **k: calls.append(a) or 0)
    rep = HealthReport()
    rep.add(Check("dep:acquire:pyserial", "dependencies", Status.WARN,
                  fix_dists=("pyserial",)))
    doctor._run_fix(types.SimpleNamespace(fix=True, yes=True, dry_run=True), rep,
                    python_exe="py")             # target given, so dry-run is the reason
    assert not calls                              # --dry-run must not invoke pip


def test_run_actions_tolerates_stderr_without_fileno(monkeypatch):
    import io
    import sys
    monkeypatch.setattr("sys.stderr", io.StringIO())      # no real fileno (IDE/Jupyter)
    acts = [doctor.Action("noop", "noop", argv=[sys.executable, "-c", "pass"])]
    res = doctor.run_actions(acts, assume_yes=True, dry_run=False, allow_elevate=False)
    assert res[0]["status"] == "ok"                       # did not crash on fileno()


def test_run_actions_danger_skips_on_closed_stdin(monkeypatch):
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    acts = [doctor.Action("danger-step", "echo nope", danger=True)]
    res = doctor.run_actions(acts, assume_yes=False, dry_run=False, allow_elevate=False)
    assert res[0]["status"] == "skipped"                  # EOF -> danger action not executed


def test_main_json_install_keeps_stdout_pure(capsys, monkeypatch):
    import io
    monkeypatch.setattr("sys.stdin", io.StringIO(""))     # decline the run
    rc = doctor.main(["--json", "--install", "--backend", "cpu"])
    json.loads(capsys.readouterr().out)                   # stdout is still valid JSON
    assert rc == 0


def test_fix_failure_makes_the_health_check_exit_nonzero(monkeypatch):
    # A clean report (exit 0) whose --fix pip install fails must not exit 0.
    from setup_ready.health import Check, HealthReport
    rep = HealthReport([Check("dep:acquire:pyserial", "dependencies", Status.WARN,
                              fix_dists=("pyserial",))])
    monkeypatch.setattr(doctor, "is_frozen", lambda: False)
    monkeypatch.setattr(doctor, "build_local_report", lambda *a, **k: rep)
    monkeypatch.setattr(doctor.subprocess, "call", lambda *a, **k: 3)
    args = doctor.build_parser().parse_args(["--fix", "--yes", "--json"])
    assert rep.exit_code() == 0
    assert doctor._run_health_check(args) == 1
    monkeypatch.setattr(doctor.subprocess, "call", lambda *a, **k: 0)
    assert doctor._run_health_check(args) == 0


def test_run_actions_reports_a_missing_executable_instead_of_crashing():
    acts = [doctor.Action(step="x", command="no-such-exe-setup-ready-test",
                          argv=["no-such-exe-setup-ready-test"])]
    res = doctor.run_actions(acts, assume_yes=True, dry_run=False, allow_elevate=False)
    assert res[0]["status"] == "failed" and res[0]["returncode"] == 127


def test_channel_override_validates_and_maps_index_urls():
    assert doctor.channel_override("CU128")["index_url"] == doctor.WHL_BASE + "cu128"
    assert doctor.channel_override("cpu")["index_url"] == doctor.CPU_INDEX_URL
    assert doctor.channel_override("mps")["index_url"] is None
    assert doctor.channel_override("cuda12") is None


@pytest.mark.skipif(sys.platform != "win32", reason="UAC relaunch is Windows-only")
def test_elevate_relaunch_quotes_arguments_like_the_c_runtime(monkeypatch):
    import ctypes
    seen = {}

    def fake_shell_execute(hwnd, verb, exe, params, cwd, show):
        seen["params"] = params
        return 42

    monkeypatch.setattr(ctypes.windll.shell32, "ShellExecuteW", fake_shell_execute)
    monkeypatch.setattr(doctor, "is_frozen", lambda: True)
    monkeypatch.setattr(sys, "argv", ["setup-ready", "--python", "C:\\My Py\\", 'a"b'])
    assert doctor.elevate_relaunch() is True
    assert seen["params"] == '--python "C:\\My Py\\\\" a\\"b'


@pytest.mark.parametrize("torch_state, ok, phrase", [
    ({"installed": False}, False, "not installed"),
    ({"installed": True, "import_error": "DLL load failed"}, False, "fails to import"),
    ({"installed": True, "version": "2.6", "cuda_available": True, "version_cuda": "12.8",
      "device_name": "RTX"}, True, "CUDA available"),
    ({"installed": True, "version": "2.6", "mps_available": True}, True, "MPS available"),
    ({"installed": True, "version": "2.6"}, True, "CPU; no GPU backend"),
])
def test_verify_target_reports_each_torch_state(monkeypatch, capsys, torch_state, ok, phrase):
    monkeypatch.setattr(doctor.envprobe, "resolve_target_python", lambda explicit: ("/t/py", {}))
    monkeypatch.setattr(doctor.envprobe, "torch_state_from", lambda probe: dict(torch_state))
    rc = doctor._verify_target(types.SimpleNamespace(python="/t/py", json=True))
    out = json.loads(capsys.readouterr().out)
    assert rc == (0 if ok else 1) and out["ok"] is ok and phrase in out["message"]


def test_render_report_lists_gpu_torch_and_plan():
    state = {
        "os": {"system": "Linux", "release": "6.8", "machine": "x86_64", "distro_family": "apt",
               "os_release_id": "ubuntu", "python": "3.12.3", "python_exe": "/usr/bin/python3",
               "is_admin": False},
        "gpu": {"has_gpu": True, "gpus": [{"name": "RTX 4090"}], "driver_version": "560.1",
                "cuda_max": "12.6"},
        "torch": {"installed": True, "version": "2.6", "version_cuda": None,
                  "cuda_available": False, "mps_available": True, "device_name": "dev0"},
        "recommended": {"channel": "cu126", "reason": "driver supports CUDA 12.6"},
    }
    plan = doctor.Plan(primary=[doctor.Action(step="install torch", command="pip install torch",
                                              needs_admin=True, danger=True, rationale="why")],
                       notes=["a note"])
    text = doctor.render_report(state, plan)
    for needle in ("distro        : ubuntu (pkg: apt)", "RTX 4090", "(CUDA CPU build; cuda NOT available)",
                   "torch device  : dev0", "torch MPS     : available", "[ADMIN] [DANGER]",
                   "- why", "note: a note"):
        assert needle in text, needle


# --- profiles and project requirements --------------------------------------- #

def test_cli_profile_and_requirements_flags():
    p = doctor.build_parser()
    assert p.parse_args([]).profile == "all" and p.parse_args([]).requirements is None
    assert p.parse_args(["--profile", "comfyui"]).profile == "comfyui"
    assert p.parse_args(["--requirements", "x"]).requirements == "x"
    with pytest.raises(SystemExit):
        p.parse_args(["--profile", "project"])            # project is chosen via --requirements
    with pytest.raises(SystemExit):
        p.parse_args(["--profile", "yolo", "--requirements", "x"])   # mutually exclusive


def test_isolated_local_report_forwards_profile_and_requirements(tmp_path):
    import os
    seen = []

    def runner(cmd, **kw):
        seen.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout='{"checks": []}', stderr="")

    doctor.isolated_local_report(runner=runner, profile=profiles.get("yolo"), only={"system"})
    doctor.isolated_local_report(runner=runner, profile=profiles.PROJECT, requirements="rel")
    doctor.isolated_local_report(runner=runner, profile=profiles.ALL)
    assert seen[0][seen[0].index("--profile") + 1] == "yolo" and seen[0][-2:] == ["--only", "system"]
    assert seen[1][seen[1].index("--requirements") + 1] == os.path.abspath("rel")
    assert "--profile" not in seen[1] and "--profile" not in seen[2]


def test_requirement_names(tmp_path):
    (tmp_path / "requirements.txt").write_text("numpy\nfoo-bar>=1\n", encoding="utf-8")
    assert doctor.requirement_names(str(tmp_path)) == ("numpy", "foo-bar")
    assert doctor.requirement_names(str(tmp_path / "missing")) == ()
    assert doctor.requirement_names(None) == ()


def test_vram_check():
    def state(*mems):
        return {"gpu": {"gpus": [{"memory_total": m} for m in mems]}}

    assert doctor.vram_check(state("8192 MiB", "2048 MiB"), 4).status is Status.OK
    low = doctor.vram_check(state("3072 MiB"), 4)
    assert low.status is Status.WARN and low.detail_args == {"gb": "3.0", "min": "4"}
    assert doctor.vram_check(state("[N/A]"), 4).status is Status.INFO
    assert doctor.vram_check({"gpu": {}}, 4).detail_key == "detail.vram_unknown"


def test_build_local_report_scopes_to_the_profile_and_checks_vram(monkeypatch, tmp_path):
    monkeypatch.setattr(doctor, "detect", lambda: {"gpu": {"gpus": [{"memory_total": "2048 MiB"}]}})
    monkeypatch.setattr(doctor, "torch_checks", lambda state: [])
    monkeypatch.setattr(doctor.health, "check_accelerators", lambda **k: doctor.health.Check(
        "accelerators", "gpu/torch", Status.INFO, "x"))
    rep = doctor.build_local_report(profile=profiles.get("comfyui"), only={"gpu/torch", "devices"})
    assert [c.name for c in rep.checks] == ["accelerators", "vram"]   # comfyui has no devices
    (tmp_path / "requirements.txt").write_text("numpy\n", encoding="utf-8")
    proj = doctor.build_local_report(requirements=str(tmp_path), only={"dependencies"})
    assert any(c.name == "requirements" for c in proj.checks)


def test_delegated_report_judges_requirements_with_the_target_probe(monkeypatch, tmp_path):
    (tmp_path / "requirements.txt").write_text(
        "numpy>=2\nwintool; sys_platform == 'win32'\n", encoding="utf-8")
    probe = _canned_probe()
    probe["markers"] = {"sys_platform": "linux"}
    rep = doctor._delegated_report(False, 0, None, {"dependencies"}, "/t/py", probe,
                                   requirements=str(tmp_path))
    names = [c.name for c in rep.checks]
    assert "req:numpy" in names and "req:wintool" not in names   # target is linux
    assert next(c for c in rep.checks if c.name == "req:numpy").status is Status.OK


def test_run_health_check_threads_profile_to_the_report(monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(doctor, "is_frozen", lambda: False)
    monkeypatch.setattr(doctor, "build_local_report", lambda *a: seen.setdefault("a", a)
                        and doctor.health.HealthReport())
    args = doctor.build_parser().parse_args(["--profile", "whisper", "--json"])
    assert doctor._run_health_check(args) == 0
    assert seen["a"][4] is profiles.get("whisper") and seen["a"][5] is None


def test_python_paths_are_made_absolute_and_bare_names_found_on_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    got = doctor.build_parser().parse_args(["--python", "env/bin/python"]).python
    assert got == os.path.join(str(tmp_path), "env", "bin", "python")   # native separators
    monkeypatch.setattr(doctor.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert doctor.interpreter_arg("python3") == "/usr/bin/python3"
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    assert doctor.interpreter_arg("python3") == "python3"   # reported as unprobeable later


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as e:
        doctor.build_parser().parse_args(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out.strip() == f"setup-ready {setup_ready.__version__}"
