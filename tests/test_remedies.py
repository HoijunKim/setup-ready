"""Tests for the remediation catalogue (pure, platform-injected)."""
import sys

from setup_ready import remedies
from setup_ready.envtype import EnvInfo
from setup_ready.health import Check, HealthReport, Status

_VENV = EnvInfo("venv", "venv", "v", "/x", False)          # isolated, non-conda
_CONDA = EnvInfo("conda-env", "Miniconda", "foo", "/x", False)
_SHARED = EnvInfo("system", "system", "system", "/usr", True)


def _rep(*checks):
    r = HealthReport()
    for c in checks:
        r.add(c)
    return r


def test_pip_remedy_for_missing_dep():
    c = Check("dep:acquire:pyserial", "dependencies", Status.WARN, fix_dists=("pyserial",))
    rems = remedies.remedies_for(c, _rep(c), system="Linux", python_exe="PY")
    assert len(rems) == 1 and rems[0].kind == remedies.PIP
    assert rems[0].argv[0] == "PY" and "pyserial" in rems[0].argv


def test_torch_family_dep_gets_the_gpu_torch_remedy_not_plain_pip():
    t = Check("dep:yolo:torchvision", "dependencies", Status.FAIL, fix_dists=("torchvision>=0.9.0",))
    rems = remedies.remedies_for(t, _rep(t), system="Linux", python_exe="PY", env=_VENV)
    assert [r.kind for r in rems] == [remedies.TORCH]
    assert rems[0].argv == ["PY", "-m", "pip", "install", "--upgrade", "torchvision>=0.9.0"]


def test_pip_remedy_warns_to_install_torch_first_when_torch_is_missing():
    ul = Check("dep:yolo:ultralytics", "dependencies", Status.FAIL, fix_dists=("ultralytics",))
    t = Check("dep:yolo:torch", "dependencies", Status.FAIL, fix_dists=("torch",))
    rems = remedies.remedies_for(ul, _rep(ul, t), system="Linux", python_exe="PY", env=_SHARED)
    assert rems[0].kind == remedies.PIP and rems[0].note_key == "remedy.note_torch_first"
    assert rems[0].fmt == {"dist": "ultralytics"}


def test_overview_row_offers_torch_plus_one_install_for_the_rest():
    c = Check("profile:yolo", "dependencies", Status.INFO,
              fix_dists=("ultralytics", "torch>=1.8.0", "opencv-python>=4.7.0"))
    rems = remedies.remedies_for(c, _rep(c), system="Linux", python_exe="PY", env=_VENV)
    assert [r.kind for r in rems] == [remedies.TORCH, remedies.PIP]
    assert rems[1].label_key == "remedy.install_missing" and rems[1].fmt == {"n": 2}
    assert rems[1].argv[-2:] == ["ultralytics", "opencv-python>=4.7.0"]
    one = Check("profile:llm", "dependencies", Status.INFO, fix_dists=("llama-cpp-python",))
    got = remedies.remedies_for(one, _rep(one), system="Linux", python_exe="PY", env=_VENV)
    assert [r.label_key for r in got] == ["remedy.install_dist"]
    done = Check("profile:pytorch", "dependencies", Status.OK)
    assert remedies.remedies_for(done, _rep(done), system="Linux", python_exe="PY") == []


def test_requirement_row_installs_its_spec():
    c = Check("req:numpy", "dependencies", Status.FAIL, fix_dists=("numpy>=1.25",))
    rems = remedies.remedies_for(c, _rep(c), system="Linux", python_exe="PY", env=_VENV)
    assert rems[0].argv[-1] == "numpy>=1.25" and rems[0].fmt == {"dist": "numpy"}


def test_torch_remedy_pip_installs_into_target_not_setup_ready_module():
    # The torch remedy must pip-install torch straight INTO the target interpreter (the runner adds
    # the GPU --index-url). It must NOT run `-m setup_ready.doctor` in the target: an arbitrary picked
    # env usually has no setup-ready, so that fails with ModuleNotFoundError.
    c = Check("torch_build", "gpu/torch", Status.WARN, "torch not installed",
              hint_key="hint.torch_install_reco")
    rems = remedies.remedies_for(c, _rep(c), system="Linux", python_exe="/env/py")
    torch = [r for r in rems if r.kind == remedies.TORCH]
    assert torch, "torch remedy not offered"
    argv = torch[0].argv
    assert argv == ["/env/py", "-m", "pip", "install", "--upgrade", "torch"]
    assert "setup_ready.doctor" not in argv                 # never runs the module in the target


def test_remedies_never_target_the_frozen_app(monkeypatch):
    # A frozen binary's sys.executable is the app, not a Python; a pip remedy targeting it would
    # relaunch the app instead of installing. When frozen with no explicit target, suppress pip
    # remedies entirely; with a real interpreter, target it.
    c = Check("dep:core:scipy", "dependencies", Status.FAIL, "scipy not installed",
              feature="core", fix_dists=("scipy",))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    # default target would be the frozen app -> no pip remedy, no fix-all
    assert not [r for r in remedies.remedies_for(c, _rep(c), system="Linux", env=_VENV)
                if r.kind == remedies.PIP]
    assert remedies.fix_all_safe(_rep(c)) == []
    # an explicit real interpreter -> pip targets THAT, never the app
    rems = remedies.remedies_for(c, _rep(c), system="Linux", python_exe="/real/py", env=_VENV)
    pip = [r for r in rems if r.kind == remedies.PIP]
    assert pip and pip[0].argv[0] == "/real/py"
    assert remedies.fix_all_safe(_rep(c), python_exe="/real/py")[0].argv[0] == "/real/py"


def test_python_install_command_per_os_and_version():
    k, argv, copy = remedies.python_install_command("Windows", 11)
    assert k == remedies.PYTHON and "Python.Python.3.11" in argv and copy is None
    k, argv, copy = remedies.python_install_command("Darwin", 13)
    assert k == remedies.PYTHON and "python@3.13" in argv
    k, argv, copy = remedies.python_install_command("Linux", 10)
    assert k == remedies.COPY and argv is None and "python3.10" in copy


def test_no_python_offers_version_pick_remedy():
    c = Check("target_python", "system", Status.WARN, "no Python 3.10+ found on this machine",
              detail_key="detail.no_python_found")
    rems = remedies.remedies_for(c, _rep(c), system="Windows")
    assert [r.kind for r in rems] == [remedies.PYTHON_PICK]


def test_camera_privacy_only_on_windows():
    c = Check("camera_privacy", "devices", Status.WARN, "camera off")
    win = remedies.remedies_for(c, _rep(c), system="Windows")
    assert len(win) == 1 and win[0].kind == remedies.OPEN_SETTINGS
    assert win[0].settings_uri == "ms-settings:privacy-webcam"
    assert remedies.remedies_for(c, _rep(c), system="Linux") == []


def test_torch_remedy_only_when_reinstall_helps():
    ni = Check("torch_build", "gpu/torch", Status.WARN, "torch not installed",
              hint_key="hint.torch_install_reco")
    got = remedies.remedies_for(ni, _rep(ni), system="Linux")
    assert len(got) == 1 and got[0].kind == remedies.TORCH
    assert got[0].argv[1:] == ["-m", "pip", "install", "--upgrade", "torch"]   # pip into target

    # a driver/runtime mismatch is NOT fixed by a reinstall -> no torch button (honest)
    mism = Check("torch_build", "gpu/torch", Status.WARN,
                 "torch 2.1 is a CUDA 12 build but torch.cuda.is_available() is False despite "
                 "an NVIDIA GPU", hint_key="hint.driver_update_runtime")
    assert remedies.remedies_for(mism, _rep(mism), system="Linux") == []


def test_onnxruntime_remedy_is_os_specific():
    c = Check("accelerators", "gpu/torch", Status.INFO,
              "onnxruntime not installed - install it to detect/test GPU/NPU accelerators",
              detail_key="detail.accel_missing")
    win = remedies.remedies_for(c, _rep(c), system="Windows", env=_VENV)
    assert win[0].kind == remedies.PIP and "onnxruntime-directml" in win[0].argv
    lin = remedies.remedies_for(c, _rep(c), system="Linux", env=_VENV)
    assert "onnxruntime" in lin[0].argv and "onnxruntime-directml" not in lin[0].argv


def test_pip_remedy_notes_shared_environment():
    c = Check("dep:acquire:pyserial", "dependencies", Status.WARN, fix_dists=("pyserial",))
    shared = remedies.remedies_for(c, _rep(c), system="Linux", env=_SHARED)
    assert shared[0].note_key == "remedy.note_shared_env"
    iso = remedies.remedies_for(c, _rep(c), system="Linux", env=_VENV)
    assert iso[0].note_key is None


def test_fix_all_safe_runs_torch_first_then_one_pip_install():
    c = Check("dep:vision:pyserial", "dependencies", Status.WARN, fix_dists=("pyserial",))
    plan = remedies.fix_all_safe(_rep(c), python_exe="PY")
    assert len(plan) == 1 and plan[0].kind == remedies.PIP and "pyserial" in plan[0].argv

    t = Check("dep:pytorch:torch", "dependencies", Status.FAIL, fix_dists=("torch",))
    info = Check("profile:llm", "dependencies", Status.INFO, fix_dists=("llama-cpp-python",))
    plan = remedies.fix_all_safe(_rep(c, t, info), python_exe="PY")
    assert [r.kind for r in plan] == [remedies.TORCH, remedies.PIP]
    assert plan[0].argv[-1] == "torch" and plan[1].argv[-1] == "pyserial"   # INFO row ignored
    assert remedies.fix_all_safe(_rep(info), python_exe="PY") == []


def test_a_target_without_pip_gets_ensurepip_first():
    nopip = Check("pip", "system", Status.WARN, detail_key="detail.pip_missing")
    c = Check("dep:vision:pyserial", "dependencies", Status.WARN, fix_dists=("pyserial",))
    assert [r.id for r in remedies.remedies_for(nopip, _rep(nopip), python_exe="PY")] == ["ensurepip"]
    plan = remedies.fix_all_safe(_rep(nopip, c), python_exe="PY")
    assert [r.argv[1:3] for r in plan] == [["-m", "ensurepip"], ["-m", "pip"]]
    assert plan[0].argv[0] == "PY"
    one = remedies.remedies_for(c, _rep(nopip, c), python_exe="PY")
    assert [r.id for r in remedies.with_pip(one, _rep(nopip, c))] == ["ensurepip", one[0].id]
    assert remedies.with_pip(one, _rep(c)) == one                     # pip present: as is
    assert remedies.fix_all_safe(_rep(nopip), python_exe="PY") == []  # nothing to install


def _torch_state(torch, has_gpu=False, channel="cpu"):
    return {"gpu": {"has_gpu": has_gpu, "gpus": [], "driver_version": None, "cuda_max": None},
            "torch": torch, "recommended": {"channel": channel, "index_url": None, "reason": "r"},
            "os": {"python_exe": "/env/py"}}


def test_torch_remedy_tracks_the_engine_checks_not_their_wording():
    # Tie the remedy rule to what doctor.torch_checks really emits, so a reworded detail can
    # neither add nor remove the torch button.
    from setup_ready import doctor
    fixable = [_torch_state({"installed": False}),
               _torch_state({"installed": True, "import_error": "DLL load failed"})]
    for state in fixable:
        c = next(c for c in doctor.torch_checks(state) if c.name == "torch_build")
        c.detail = "reworded by a translator"
        got = remedies.remedies_for(c, _rep(c), system="Linux", python_exe="/env/py", env=_VENV)
        assert [r.kind for r in got] == [remedies.TORCH]
    mismatch = _torch_state({"installed": True, "version": "2.5", "version_cuda": "12.4",
                             "cuda_available": False}, has_gpu=True, channel="cu124")
    c = next(c for c in doctor.torch_checks(mismatch) if c.name == "torch_build")
    assert remedies.remedies_for(c, _rep(c), system="Linux", python_exe="/env/py",
                                 env=_VENV) == []
