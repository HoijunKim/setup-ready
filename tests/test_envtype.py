"""Tests for Python-environment detection (pure, all inputs injected)."""
import os
import sys

from setup_ready import envtype
from setup_ready.envtype import detect_environment, find_conda


def test_list_target_pythons_drops_current_when_frozen(monkeypatch):
    # A PyInstaller-frozen binary's sys.executable is the app, not a Python interpreter, so it must
    # NOT be offered as a scan/install target (probing it would relaunch the app).
    labels_live = [label for label, _ in envtype.list_target_pythons()]
    assert "current" in labels_live                      # normal interpreter: the running one leads
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    labels_frozen = [label for label, _ in envtype.list_target_pythons()]
    assert "current" not in labels_frozen                # frozen: the app itself is never a target


def _fs(files=(), dirs=()):
    fset = {envtype._norm(f) for f in files}
    dset = {envtype._norm(d) for d in dirs}
    return (lambda p: envtype._norm(p) in fset), (lambda p: envtype._norm(p) in dset)


def test_find_conda_prefers_env_var():
    got = find_conda(environ={"CONDA_EXE": "/opt/conda/bin/conda"},
                     which=lambda n: None, isfile=lambda p: p == "/opt/conda/bin/conda")
    assert got == "/opt/conda/bin/conda"


def test_find_conda_on_path():
    got = find_conda(environ={}, which=lambda n: "/usr/bin/conda" if n == "conda" else None,
                     isfile=lambda p: False)
    assert got == "/usr/bin/conda"


def test_find_conda_scans_install_root_off_path():
    # Windows Anaconda: installed under USERPROFILE but NOT on PATH
    home = r"C:\Users\me"
    target = os.path.join(home, "anaconda3", "Scripts", "conda.exe")
    got = find_conda(environ={"USERPROFILE": home}, which=lambda n: None,
                     isfile=lambda p: p == target)
    assert got == target


def test_find_conda_none_when_absent():
    assert find_conda(environ={}, which=lambda n: None, isfile=lambda p: False) is None


def test_conda_env_isolated_miniconda():
    e = detect_environment(
        environ={"CONDA_PREFIX": "/opt/conda/envs/foo", "CONDA_DEFAULT_ENV": "foo",
                 "CONDA_EXE": "/opt/conda/condabin/conda"},
        prefix="/opt/conda/envs/foo", base_prefix="/opt/conda/envs/foo",
        real_prefix=False, conda_meta_names=["numpy-1.26.json"])
    assert e.kind == "conda-env" and e.is_conda() and not e.is_shared
    assert e.manager == "Miniconda" and e.name == "foo"


def test_conda_base_is_shared_and_anaconda():
    e = detect_environment(
        environ={"CONDA_PREFIX": "/opt/anaconda3", "CONDA_DEFAULT_ENV": "base",
                 "CONDA_EXE": "/opt/anaconda3/condabin/conda"},
        prefix="/opt/anaconda3", base_prefix="/opt/anaconda3", real_prefix=False,
        conda_meta_names=["anaconda-2024.02-py311.json", "numpy-1.26.json"])
    assert e.kind == "conda-base" and e.is_shared and e.manager == "Anaconda"


def test_venv_isolated():
    e = detect_environment(environ={}, prefix="/home/u/proj/.venv", base_prefix="/usr",
                           real_prefix=False, pyvenv_cfg="home = /usr/bin\nversion = 3.13")
    assert e.kind == "venv" and e.manager == "venv" and not e.is_shared


def test_virtualenv_detected_from_cfg():
    e = detect_environment(environ={}, prefix="/home/u/.v", base_prefix="/usr",
                           real_prefix=False, pyvenv_cfg="virtualenv = 20.25\nversion = 3.13")
    assert e.kind == "virtualenv" and e.manager == "virtualenv" and not e.is_shared


def test_stdlib_venv_under_virtualenvs_dir_is_not_mislabeled():
    # a plain 'python -m venv ~/.virtualenvs/foo' writes a 'command = ... -m venv .../.virtualenvs/foo'
    # line; the destination path must not be misread as the virtualenv tool.
    cfg = ("home = /usr/bin\nversion = 3.12.3\n"
           "command = /usr/bin/python3.12 -m venv /home/u/.virtualenvs/foo\n")
    e = detect_environment(environ={}, prefix="/home/u/.virtualenvs/foo", base_prefix="/usr",
                           real_prefix=False, pyvenv_cfg=cfg)
    assert e.kind == "venv" and e.manager == "venv"


def test_prefix_conda_env_without_conda_exe_is_isolated():
    # a `conda create -p /data/proj/myenv` env with no CONDA_EXE must NOT be read as the base
    e = detect_environment(
        environ={"CONDA_PREFIX": "/data/proj/myenv", "CONDA_DEFAULT_ENV": "myenv"},
        prefix="/data/proj/myenv", base_prefix="/data/proj/myenv", real_prefix=False,
        conda_meta_names=[])
    assert e.kind == "conda-env" and e.name == "myenv" and not e.is_shared


def test_micromamba_env_via_mamba_exe():
    e = detect_environment(
        environ={"CONDA_PREFIX": "/root/micromamba/envs/foo", "CONDA_DEFAULT_ENV": "foo",
                 "MAMBA_EXE": "/root/.local/bin/micromamba"},
        prefix="/root/micromamba/envs/foo", base_prefix="/root/micromamba/envs/foo",
        real_prefix=False, conda_meta_names=[])
    assert e.kind == "conda-env" and not e.is_shared


def test_pyvenv_cfg_non_utf8_does_not_crash(tmp_path):
    # a pyvenv.cfg with non-UTF-8 bytes (legacy codepage under a non-ASCII home) must degrade,
    # not raise UnicodeDecodeError out of detect_environment (which would abort the doctor).
    (tmp_path / "pyvenv.cfg").write_bytes(b"home = /usr/bin\nversion = 3.12\ncommand = \x8b\x8b\n")
    e = detect_environment(environ={}, prefix=str(tmp_path), base_prefix="/usr", real_prefix=False)
    assert e.kind == "venv"


def test_stale_conda_prefix_not_misread_as_conda():
    # CONDA_PREFIX set (stale/deactivated) but the running prefix is a venv -> not conda
    e = detect_environment(
        environ={"CONDA_PREFIX": "/opt/conda", "CONDA_EXE": "/opt/conda/condabin/conda"},
        prefix="/home/u/proj/.venv", base_prefix="/usr", real_prefix=False,
        pyvenv_cfg="home = /usr/bin")
    assert e.kind == "venv" and not e.is_conda()


def test_system_is_shared():
    e = detect_environment(environ={}, prefix="/usr", base_prefix="/usr", real_prefix=False)
    assert e.kind == "system" and e.is_shared and not e.is_conda()


def test_pyenv_version_is_shared():
    p = "/home/u/.pyenv/versions/3.12.1"
    e = detect_environment(environ={}, prefix=p, base_prefix=p, real_prefix=False)
    assert e.kind == "pyenv" and e.is_shared


def test_classify_target_conda_env():
    # posix layout: python at <prefix>/bin/python, conda-meta at <prefix>/conda-meta
    isf, isd = _fs(dirs=["/opt/conda/envs/dev/conda-meta"])
    t = envtype.classify_target("conda: dev", "/opt/conda/envs/dev/bin/python",
                                conda_exe="/opt/conda/bin/conda", isfile=isf, isdir=isd)
    assert t.kind == "conda" and t.backend in ("conda", "mamba", "micromamba")
    assert t.name == "dev" and t.prefix == "/opt/conda/envs/dev"
    assert t.conda_exe == "/opt/conda/bin/conda" and t.is_shared is False


def test_classify_target_base_is_shared():
    isf, isd = _fs(dirs=["/opt/conda/conda-meta"])
    t = envtype.classify_target("conda: base", "/opt/conda/bin/python",
                                conda_exe="/opt/conda/bin/conda", isfile=isf, isdir=isd)
    assert t.kind == "conda-base" and t.is_base is True and t.is_shared is True


def test_classify_target_current_label_real_base_is_shared():
    # A real conda base ('/opt/miniconda3' - folder NOT literally named 'base') shown as the
    # 'current' target (the only label it gets when the GUI runs on an activated base) must still
    # be flagged base/shared, else _guard_mutating lets install/uninstall mutate the shared base.
    isf, isd = _fs(dirs=["/opt/miniconda3/conda-meta"])
    t = envtype.classify_target("current", "/opt/miniconda3/bin/python",
                                conda_exe="/opt/miniconda3/bin/conda", isfile=isf, isdir=isd)
    assert t.kind == "conda-base" and t.is_base is True and t.is_shared is True


def test_classify_target_venv_and_system():
    isf, isd = _fs(files=["/proj/.venv/pyvenv.cfg"])
    v = envtype.classify_target("venv: .venv", "/proj/.venv/bin/python", isfile=isf, isdir=isd)
    assert v.kind == "venv" and v.backend == "pip" and v.conda_exe is None
    isf2, isd2 = _fs()
    s = envtype.classify_target("current", "/usr/bin/python", isfile=isf2, isdir=isd2)
    assert s.kind == "system" and s.backend == "pip" and s.is_shared is True


def test_classify_target_conda_without_exe_falls_back_to_pip_backend():
    isf, isd = _fs(dirs=["/opt/conda/envs/dev/conda-meta"])
    t = envtype.classify_target("conda: dev", "/opt/conda/envs/dev/bin/python",
                                conda_exe=None, isfile=isf, isdir=isd)
    assert t.kind == "conda" and t.backend == "pip" and t.conda_exe is None


def test_pick_conda_backend():
    # None -> pip fallback so callers never build argv[0] == None
    assert envtype.pick_conda_backend(None) == (None, "pip")
    # an explicit micromamba/mamba exe is returned as-is
    assert envtype.pick_conda_backend("/x/micromamba")[1] == "micromamba"
    assert envtype.pick_conda_backend("/x/mamba")[1] == "mamba"
    # given conda, prefer a real mamba binary sitting in the same root's bin/Scripts
    sub = "Scripts" if envtype.os.name == "nt" else "bin"
    ext = ".exe" if envtype.os.name == "nt" else ""
    mamba = envtype._norm(f"/opt/conda/{sub}/mamba{ext}")
    isf = lambda p: envtype._norm(p) == mamba
    _exe, flavor = envtype.pick_conda_backend("/opt/conda/condabin/conda", isfile=isf)
    assert flavor == "mamba"
    # no faster solver found -> plain conda
    assert envtype.pick_conda_backend("/opt/conda/condabin/conda", isfile=lambda p: False) == (
        "/opt/conda/condabin/conda", "conda")


def test_parse_conda_env_list():
    out = 'Some banner\n{"envs": ["/opt/conda", "/opt/conda/envs/dev", "/custom/prefix/env"]}\n'
    assert envtype.parse_conda_env_list(out) == ["/opt/conda", "/opt/conda/envs/dev",
                                                 "/custom/prefix/env"]
    assert envtype.parse_conda_env_list("no json") == []


def test_list_registered_conda_envs_uses_runner():
    calls = []

    def runner(argv):
        calls.append(argv)
        return (0, '{"envs": ["/opt/conda/envs/dev"]}')

    envs = envtype.list_registered_conda_envs("/opt/conda/bin/conda", runner=runner)
    assert envs == ["/opt/conda/envs/dev"]
    assert calls == [["/opt/conda/bin/conda", "env", "list", "--json"]]
    # no runner or no exe -> empty, never crashes
    assert envtype.list_registered_conda_envs(None, runner=runner) == []
    assert envtype.list_registered_conda_envs("/opt/conda/bin/conda", runner=None) == []


def test_conda_prefix_for_name():
    assert envtype.conda_prefix_for_name("/opt/conda/bin/conda", "dev") == \
        os.path.join("/opt/conda", "envs", "dev")


def test_conda_prefix_for_name_micromamba_uses_mamba_root(monkeypatch):
    # micromamba '-n name' resolves under $MAMBA_ROOT_PREFIX/envs, NOT two-up from the exe (which can
    # live anywhere) - the old assumption pointed create/validate/cleanup at a nonexistent dir.
    root = os.path.join(os.sep, "data", "mm")
    monkeypatch.setattr(envtype.os, "environ", {"MAMBA_ROOT_PREFIX": root})
    got = envtype.conda_prefix_for_name(os.path.join(os.sep, "usr", "local", "bin", "micromamba"), "dev")
    assert got == os.path.join(root, "envs", "dev")


def test_conda_prefix_for_name_micromamba_default_root(monkeypatch):
    # no MAMBA_ROOT_PREFIX -> micromamba's default root is ~/micromamba (mirrors the discovery roots).
    monkeypatch.setattr(envtype.os, "environ", {})
    monkeypatch.setattr(envtype.os.path, "expanduser", lambda p: os.path.join(os.sep, "home", "u"))
    got = envtype.conda_prefix_for_name(os.path.join(os.sep, "opt", "mm", "micromamba"), "dev")
    assert got == os.path.join(os.sep, "home", "u", "micromamba", "envs", "dev")


def test_resolve_new_python_conda_vs_venv():
    from setup_ready import envtype
    assert envtype.resolve_new_python("/p", "conda") == envtype._env_python("/p")
    assert envtype.resolve_new_python("/p", "conda-base") == envtype._env_python("/p")
    assert envtype.resolve_new_python("/p", "venv") == envtype._venv_python("/p")


def test_verify_python_argv_checks_pip():
    from setup_ready import envtype
    assert envtype.verify_python_argv("/x/python") == ["/x/python", "-m", "pip", "--version"]


def test_target_dir_ok_for_create():
    from setup_ready import envtype
    # missing path -> ok
    ok, key = envtype.target_dir_ok_for_create("/new", exists=lambda p: False)
    assert ok and key == ""
    # existing empty dir -> ok
    ok, key = envtype.target_dir_ok_for_create(
        "/e", exists=lambda p: True, isdir=lambda p: True, listdir=lambda p: [])
    assert ok and key == ""
    # existing non-empty -> refuse
    ok, key = envtype.target_dir_ok_for_create(
        "/e", exists=lambda p: True, isdir=lambda p: True, listdir=lambda p: ["x"])
    assert not ok and key == "pkg.dir_not_empty"
    # existing file (not a dir) -> refuse
    ok, key = envtype.target_dir_ok_for_create(
        "/f", exists=lambda p: True, isdir=lambda p: False, listdir=lambda p: [])
    assert not ok and key == "pkg.dir_not_empty"


def test_target_dir_ok_for_create_unreadable_dir_fails_closed(monkeypatch):
    # A populated-but-unlistable dir (Windows ACL / POSIX 0311) must NOT be mistaken for empty:
    # the default listdir must fail closed on OSError, else `python -m venv` clobbers its contents.
    from setup_ready import envtype

    def _deny(p):
        raise PermissionError("listing denied")

    monkeypatch.setattr(envtype.os, "listdir", _deny)
    ok, key = envtype.target_dir_ok_for_create("/locked", exists=lambda p: True, isdir=lambda p: True)
    assert not ok and key == "pkg.dir_not_empty"


def test_can_delete_venv_happy_and_refusals():
    import os

    from setup_ready import envtype
    root = "/home/u/.virtualenvs"
    good = root + "/proj"

    def rp(p):                    # identity realpath for the test
        return p

    fs_files = {os.path.join(good, "pyvenv.cfg")}
    isfile = lambda p: p in fs_files
    isdir = lambda p: False       # no conda-meta anywhere
    islink = lambda p: False
    common = {"realpath": rp, "isfile": isfile, "islink": islink, "isdir": isdir,
                  "home": "/home/u", "venv_roots": [root]}

    ok, key = envtype.can_delete_venv(good, running_prefix="/usr", base_prefix="/usr/base",
                                      **common)
    assert ok and key == ""

    # symlink target -> refuse before any realpath
    ok, key = envtype.can_delete_venv(good, islink=lambda p: True, realpath=rp,
                                      isfile=isfile, isdir=isdir, home="/home/u", venv_roots=[root])
    assert not ok and key == "pkg.not_a_venv"

    # no pyvenv.cfg -> not a venv
    ok, key = envtype.can_delete_venv(root + "/nope", realpath=rp, isfile=lambda p: False,
                                      islink=islink, isdir=isdir, home="/home/u", venv_roots=[root])
    assert not ok and key == "pkg.not_a_venv"

    # conda-meta present -> wrong path (it is a conda env)
    ok, key = envtype.can_delete_venv(good, realpath=rp, isfile=isfile, islink=islink,
                                      isdir=lambda p: p.endswith("conda-meta"),
                                      home="/home/u", venv_roots=[root])
    assert not ok and key == "pkg.not_a_venv"

    # equals the running interpreter's prefix -> refuse (realpath both sides)
    ok, key = envtype.can_delete_venv(good, running_prefix=good, **common)
    assert not ok and key == "pkg.cannot_delete_running"
    ok, key = envtype.can_delete_venv(good, base_prefix=good, **common)
    assert not ok and key == "pkg.cannot_delete_base"
    ok, key = envtype.can_delete_venv(good, selected_prefix=good, **common)
    assert not ok and key == "pkg.cannot_delete_active"

    # outside every known root -> refuse (containment)
    ok, key = envtype.can_delete_venv("/tmp/rogue", realpath=rp,
                                      isfile=lambda p: p == os.path.join("/tmp/rogue", "pyvenv.cfg"),
                                      islink=islink, isdir=isdir, home="/home/u", venv_roots=[root])
    assert not ok and key == "pkg.not_a_venv"


def test_can_delete_conda_happy_and_refusals():
    import os

    from setup_ready import envtype
    rp = lambda p: p
    env = "/opt/conda/envs/dev"
    meta_dirs = {os.path.join(env, "conda-meta")}
    isdir = lambda p: p in meta_dirs
    common = {"conda_root": "/opt/conda", "realpath": rp, "isdir": isdir}

    ok, key = envtype.can_delete_conda(env, "dev", running_prefix="/usr", **common)
    assert ok and key == ""

    ok, key = envtype.can_delete_conda("/opt/conda", "base", **common)
    assert not ok and key == "pkg.cannot_delete_base"
    ok, key = envtype.can_delete_conda(env, "root", **common)
    assert not ok and key == "pkg.cannot_delete_base"

    ok, key = envtype.can_delete_conda("/opt/conda", "notbase",
                                       conda_root="/opt/conda", realpath=rp, isdir=isdir)
    assert not ok and key == "pkg.cannot_delete_base"          # equals the conda root

    ok, key = envtype.can_delete_conda("/opt/conda/envs/x", "x",
                                       conda_root="/opt/conda", realpath=rp,
                                       isdir=lambda p: False)  # no conda-meta
    assert not ok and key == "pkg.not_a_conda_env"

    ok, key = envtype.can_delete_conda(env, "dev", running_prefix=env, **common)
    assert not ok and key == "pkg.cannot_delete_running"
    # running_prefix must be a DIFFERENT env here, else the (now-mandatory) running-prefix
    # check refuses first and this can never reach the selected_prefix branch it's testing.
    ok, key = envtype.can_delete_conda(env, "dev", running_prefix="/usr", selected_prefix=env,
                                       **common)
    assert not ok and key == "pkg.cannot_delete_active"


def test_can_delete_venv_fails_closed_without_containment():
    # a forgetful caller that omits venv_roots/project_dir must NOT get an approval: the guard
    # cannot prove containment, so it has to refuse rather than fall through to (True, "").
    import os

    from setup_ready import envtype
    good = "/home/u/.virtualenvs/proj"
    rp = lambda p: p
    isfile = lambda p: p == os.path.join(good, "pyvenv.cfg")
    isdir = lambda p: False           # no conda-meta anywhere
    islink = lambda p: False

    ok, key = envtype.can_delete_venv(good, realpath=rp, isfile=isfile, islink=islink,
                                      isdir=isdir, home="/home/u")
    assert ok is False and key == "pkg.not_a_venv"


def test_can_delete_venv_refuses_home_floor():
    # target IS the home dir (realpath). Give it a root it's (non-strictly) contained under so
    # containment alone would not explain a refusal - only the floor check can.
    import os

    from setup_ready import envtype
    home = "/home/u"
    rp = lambda p: p
    isfile = lambda p: p == os.path.join(home, "pyvenv.cfg")
    isdir = lambda p: False
    islink = lambda p: False

    ok, key = envtype.can_delete_venv(home, realpath=rp, isfile=isfile, islink=islink,
                                      isdir=isdir, home=home, venv_roots=["/home"])
    assert ok is False and key == "pkg.not_a_venv"


def test_can_delete_conda_fails_closed_without_running_prefix():
    # a valid-looking, non-base conda env with running_prefix=None must be refused: without the
    # active interpreter's prefix we cannot prove this env is not the one currently running.
    import os

    from setup_ready import envtype
    env = "/opt/conda/envs/dev"
    rp = lambda p: p
    isdir = lambda p: p == os.path.join(env, "conda-meta")

    ok, key = envtype.can_delete_conda(env, "dev", conda_root="/opt/conda", realpath=rp,
                                       isdir=isdir, running_prefix=None)
    assert ok is False and key == "pkg.cannot_delete_running"


def test_can_delete_conda_refuses_falsy_prefix():
    from setup_ready import envtype
    ok, key = envtype.can_delete_conda("", "dev")
    assert ok is False and key == "pkg.not_a_conda_env"
    ok, key = envtype.can_delete_conda(None, "dev")
    assert ok is False and key == "pkg.not_a_conda_env"
