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


def test_no_pip_for_torch_or_blocked_wheel():
    t = Check("dep:train:torch", "dependencies", Status.WARN, fix_dists=("torch",))
    assert remedies.remedies_for(t, _rep(t), system="Linux") == []
    if sys.version_info[:2] > (3, 12):                    # mediapipe: no wheel -> not installable
        m = Check("dep:label:mediapipe", "dependencies", Status.WARN, fix_dists=("mediapipe",))
        assert remedies.remedies_for(m, _rep(m), system="Linux") == []


def test_torch_remedy_pip_installs_into_target_not_setup_ready_module():
    # The torch remedy must pip-install torch straight INTO the target interpreter (the runner adds
    # the GPU --index-url). It must NOT run `-m setup_ready.doctor` in the target: an arbitrary picked
    # env usually has no setup-ready, so that fails with ModuleNotFoundError.
    c = Check("torch_build", "gpu/torch", Status.WARN, "torch not installed",
              hint_key="hint.torch_install_reco")
    rems = remedies.remedies_for(c, _rep(c), system="Linux", python_exe="/env/py",
                                 py_version=(3, 12))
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
    assert k == remedies.PYTHON312 and "Python.Python.3.11" in argv and copy is None
    k, argv, copy = remedies.python_install_command("Darwin", 13)
    assert k == remedies.PYTHON312 and "python@3.13" in argv
    k, argv, copy = remedies.python_install_command("Linux", 10)
    assert k == remedies.COPY and argv is None and "python3.10" in copy


def test_no_python_offers_version_pick_remedy():
    c = Check("target_python", "system", Status.WARN, "no Python 3.10+ found on this machine",
              detail_key="detail.no_python_found")
    rems = remedies.remedies_for(c, _rep(c), system="Windows")
    assert [r.kind for r in rems] == [remedies.PYTHON_PICK]


def test_autolabel_python_remedy_is_version_locked_312():
    # mediapipe has no wheel above 3.12, so the autolabel Python install stays 3.12 (not choosable)
    r = remedies._python312_remedy("Windows")
    assert r.kind == remedies.PYTHON312 and "Python.Python.3.12" in r.argv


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


def test_torch_remedy_suppressed_above_wheel_ceiling():
    ni = Check("torch_build", "gpu/torch", Status.WARN, "torch not installed",
              hint_key="hint.torch_install_reco")
    assert remedies.remedies_for(ni, _rep(ni), system="Linux", py_version=(3, 13))[0].kind \
        == remedies.TORCH
    # above WHEEL_PY_CEILING['torch'] no wheel resolves -> no dishonest button
    assert remedies.remedies_for(ni, _rep(ni), system="Linux", py_version=(3, 14)) == []


def test_mediapipe_wheels_offers_python312_and_venv_when_no_conda():
    c = Check("wheels:mediapipe", "system", Status.WARN, "mediapipe has no wheel for Python 3.13")
    win = remedies.remedies_for(c, _rep(c), system="Windows", env=_VENV, conda_exe=None)
    kinds = {r.kind for r in win}
    assert remedies.PYTHON312 in kinds and remedies.VENV_LABEL in kinds
    assert remedies.CONDA_ENV not in kinds
    py = next(r for r in win if r.id == "py312")
    assert py.argv[0] == "winget" and py.danger

    lin = remedies.remedies_for(c, _rep(c), system="Linux", env=_VENV, conda_exe=None)
    lpy = next(r for r in lin if r.id == "py312")
    assert lpy.kind == remedies.COPY and "apt" in lpy.copy_text


def test_mediapipe_wheels_offers_conda_env_in_conda():
    c = Check("wheels:mediapipe", "system", Status.WARN, "mediapipe has no wheel for Python 3.13")
    rems = remedies.remedies_for(c, _rep(c), system="Linux", env=_CONDA, conda_exe=None)
    kinds = {r.kind for r in rems}
    assert remedies.CONDA_ENV in kinds
    assert remedies.PYTHON312 not in kinds and remedies.VENV_LABEL not in kinds


def test_mediapipe_prefers_conda_when_available_even_from_a_venv():
    # the reported bug: running from a plain venv on a machine with Anaconda installed should
    # offer a conda env, not a winget Python 3.12.
    c = Check("wheels:mediapipe", "system", Status.WARN, "mediapipe has no wheel for Python 3.13")
    exe = r"C:\Users\me\anaconda3\Scripts\conda.exe"
    rems = remedies.remedies_for(c, _rep(c), system="Windows", env=_VENV, conda_exe=exe)
    kinds = {r.kind for r in rems}
    assert remedies.CONDA_ENV in kinds and remedies.PYTHON312 not in kinds
    conda = next(r for r in rems if r.kind == remedies.CONDA_ENV)
    assert conda.conda_exe == exe                          # off-PATH conda path carried through


def test_no_create_remedy_once_autolabel_env_ready():
    r = HealthReport()
    wc = Check("wheels:mediapipe", "system", Status.WARN, "no wheel for Python 3.13")
    r.add(wc)
    r.add(Check("autolabel_env", "system", Status.OK, "autolabel env ready: kinelabel-label"))
    # env already stood up -> the create-env button disappears (nothing left to do)
    assert remedies.remedies_for(wc, r, system="Windows", env=_CONDA, conda_exe="/x/conda") == []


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


def test_fix_all_safe_collects_installable_excludes_torch():
    c = Check("dep:acquire:pyserial", "dependencies", Status.WARN, fix_dists=("pyserial",))
    plan = remedies.fix_all_safe(_rep(c), python_exe="PY")
    assert len(plan) == 1 and plan[0].kind == remedies.PIP and "pyserial" in plan[0].argv

    t = Check("dep:train:torch", "dependencies", Status.WARN, fix_dists=("torch",))
    assert remedies.fix_all_safe(_rep(t)) == []


def test_fix_all_safe_scoped_to_profile_features():
    # a use-case profile narrows Fix-all to its own deps (AI must not pull the acquire stack)
    r = _rep(
        Check("dep:core:scipy", "dependencies", Status.WARN, fix_dists=("scipy",), feature="core"),
        Check("dep:acquire:pyserial", "dependencies", Status.WARN, fix_dists=("pyserial",),
              feature="acquire"),
    )
    all_argv = remedies.fix_all_safe(r, python_exe="/py")[0].argv
    ai_argv = remedies.fix_all_safe(r, python_exe="/py", features=("core", "train"))[0].argv
    assert "pyserial" in all_argv and "scipy" in all_argv
    assert "scipy" in ai_argv and "pyserial" not in ai_argv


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
        got = remedies.remedies_for(c, _rep(c), system="Linux", python_exe="/env/py",
                                    py_version=(3, 12), env=_VENV, conda_exe=None)
        assert [r.kind for r in got] == [remedies.TORCH]
    mismatch = _torch_state({"installed": True, "version": "2.5", "version_cuda": "12.4",
                             "cuda_available": False}, has_gpu=True, channel="cu124")
    c = next(c for c in doctor.torch_checks(mismatch) if c.name == "torch_build")
    assert remedies.remedies_for(c, _rep(c), system="Linux", python_exe="/env/py",
                                 py_version=(3, 12), env=_VENV, conda_exe=None) == []


def test_label_steps_are_what_the_remedy_runs(monkeypatch):
    venv = remedies.venv_label_steps(["py", "-3.12"], venv_dir="/w/.venv-label")
    assert venv[0] == ["py", "-3.12", "-m", "venv", "/w/.venv-label"]
    assert venv[1][0].startswith("/w/.venv-label") and venv[1][1:5] == ["-m", "pip", "install",
                                                                          "--upgrade"]
    assert list(remedies.LABEL_STACK) == venv[1][5:]
    conda = remedies.conda_label_steps("conda")
    assert conda[0][:2] == ["conda", "create"] and "pip" in conda[0]
    assert conda[1][:3] == ["conda", "run", "--no-capture-output"]
    mm = remedies.conda_label_steps("/x/micromamba")
    assert "--no-capture-output" not in mm[1]
    assert remedies.label_venv_dir().endswith(remedies.LABEL_VENV_DIR)
