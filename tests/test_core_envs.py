import json
import os
import re
import sys
import tempfile
import threading

import pytest

from setup_ready import envtype, packages, winproc
from setup_ready.core_envs import EnvService
from setup_ready.core_session import Session, UserError
from setup_ready.core_settings import Settings
from setup_ready.health import HealthReport

NT = os.name == "nt"
OK_JSON = '{"success": true, "actions": {}}'
FAIL_JSON = '{"success": false, "exception_name": "PackagesNotFoundError"}'


# ---------------------------------------------------------------- fixtures / helpers
def _touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()
    return path


def make_venv(prefix, python=True):
    os.makedirs(prefix, exist_ok=True)
    with open(os.path.join(prefix, "pyvenv.cfg"), "w") as f:
        f.write("home = x\n")
    py = envtype._venv_python(str(prefix))
    return _touch(py) if python else py


def make_conda_env(prefix, python=True):
    os.makedirs(os.path.join(prefix, "conda-meta"), exist_ok=True)
    py = envtype._env_python(str(prefix))
    return _touch(py) if python else py


class World:
    """A conda install, a conda env, a venv under WORKON_HOME and a base interpreter in tmp."""

    def __init__(self, tmp_path, monkeypatch):
        self.tmp = tmp_path
        self.wh = str(tmp_path / "wh")
        os.makedirs(self.wh)
        monkeypatch.setenv("WORKON_HOME", self.wh)
        self.tmpdir = str(tmp_path / "tmp")
        os.makedirs(self.tmpdir)
        monkeypatch.setattr(tempfile, "tempdir", self.tmpdir)
        self.root = str(tmp_path / "conda")
        self.root_py = make_conda_env(self.root)
        self.conda = _touch(os.path.join(self.root, "Scripts", "conda.exe") if NT
                            else os.path.join(self.root, "bin", "conda"))
        self.dev = os.path.join(self.root, "envs", "dev")
        self.dev_py = make_conda_env(self.dev)
        self.proj = os.path.join(self.wh, "proj")
        self.proj_py = make_venv(self.proj)
        self.base_py = _touch(str(tmp_path / "base" / ("python.exe" if NT else "python")))
        self.targets = [("current", sys.executable), ("conda: base", self.root_py),
                        ("conda: dev", self.dev_py), ("venv: proj", self.proj_py)]
        self.target_calls = 0

    def list_targets(self):
        self.target_calls += 1
        return list(self.targets)

    def build(self, *, conda=True, frozen=False, runner=None, lister=list, deleter=None,
              disk_free=lambda p: 10 ** 12):
        events = []
        settings = Settings(str(self.tmp / "s.json"))
        settings.set("lang", "en")
        s = Session(lambda e, d: events.append((e, d)), settings=settings,
                    build_report=lambda **k: HealthReport(), frozen=frozen,
                    conda_exe=self.conda if conda else None, targets=self.list_targets,
                    env_info=envtype.EnvInfo("venv", "venv", "x", str(self.tmp), False))
        svc = EnvService(s, runner=runner, lister=lister, deleter=deleter, disk_free=disk_free)
        return s, svc, events


@pytest.fixture
def world(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


class Runner:
    """runner(cmd, line) -> rc seam; ``handle`` scripts each command, every call is recorded."""

    def __init__(self, handle=None):
        self.calls = []
        self.handle = handle

    def __call__(self, cmd, line):
        self.calls.append(list(cmd))
        return self.handle(cmd, line) if self.handle else 0


def is_validate(cmd):
    return cmd[1:4] == ["-m", "pip", "--version"]


def is_venv_create(cmd):
    return cmd[1:3] == ["-m", "venv"]


def eid(py):
    return envtype._norm(py)


def refuses(s, key, fn, *a, **k):
    with pytest.raises(UserError, match=re.escape(s.t(key))):
        fn(*a, **k)


def run(s, res, typed=None):
    out = s.run_plan(res["plan"]["id"], typed=typed)
    assert s.jobs.wait_idle(10)
    return out


def job_of(s, kind):
    jobs = [s.jobs.get(j["id"]) for j in s.jobs.jobs() if j["kind"] == "envs." + kind]
    assert jobs, kind
    return jobs[-1]


def offers(events):
    return [d for e, d in events if e == "envs.offer_delete"]


def last_envs(events):
    return next((d for e, d in reversed(events) if e == "envs"), None)


def no_temp_left(world):
    return not [n for n in os.listdir(world.tmpdir) if n.startswith("kl-clone-")]


# ---------------------------------------------------------------- listing
def test_lists_and_classifies_fixed_roots_and_merges_registered_conda_prefixes(world):
    side = str(world.tmp / "elsewhere" / "side")
    side_py = make_conda_env(side)
    s, svc, events = world.build(lister=lambda: [side, world.dev, str(world.tmp / "ghost")])
    assert s.services["envs"] is svc
    s.python = world.dev_py                                     # the session's install target
    svc.refresh()
    assert s.jobs.wait_idle(10)
    st = svc.state()
    json.dumps(st)                                              # JSON-safe
    by_id = {e["id"]: e for e in st["envs"]}
    assert len(st["envs"]) == 5                                 # dup dev and the ghost dropped
    side_e = by_id[eid(side_py)]
    assert side_e["label"] == "conda: side" and side_e["kind"] == "conda"
    base = by_id[eid(world.root_py)]
    assert base["kind"] == "conda-base" and base["is_base"] and base["is_shared"]
    dev = by_id[eid(world.dev_py)]
    assert dev["name"] == "dev" and dev["backend"] == "conda" and not dev["is_shared"]
    assert dev["current"] and not dev["running"]
    proj = by_id[eid(world.proj_py)]
    assert proj["kind"] == "venv" and proj["backend"] == "pip" and proj["name"] == "proj"
    cur = by_id[eid(sys.executable)]
    assert cur["label"] == "Current interpreter" and cur["running"] and not cur["current"]
    assert st["loading"] is False and st["last"] == {"created": None}
    assert st["conda"] == {"available": True, "exe": world.conda, "flavor": "conda"}
    assert st["defaults"] == {"venv_dir": os.path.join(os.getcwd(), ".venv"),
                              "python_version": "3.12", "channels": "conda-forge"}
    assert [e for e, _ in events].count("envs") >= 2


def test_refresh_shows_fixed_roots_first_then_merges_when_the_listing_returns(world):
    side = str(world.tmp / "side")
    side_py = make_conda_env(side)
    gate = threading.Event()
    s, svc, _ = world.build(lister=lambda: gate.wait(10) and [side])
    calls = world.target_calls
    svc.refresh()
    st = svc.state()
    assert world.target_calls == calls + 1                      # fixed roots re-listed now
    assert st["loading"] is True and eid(side_py) not in {e["id"] for e in st["envs"]}
    gate.set()
    assert s.jobs.wait_idle(10)
    st = svc.state()
    assert st["loading"] is False and eid(side_py) in {e["id"] for e in st["envs"]}
    assert not s.jobs.busy()                                    # the listing never held the slot


def test_no_conda_state_and_unknown_env_ids(world):
    s, svc, _ = world.build(conda=False)
    assert svc.state()["conda"] == {"available": False, "exe": None, "flavor": ""}
    refuses(s, "envs.gone", svc.plan_delete, "nope")
    assert svc._env(world.proj_py).prefix == world.proj         # a python path works as an id


def test_default_venv_dir(world, monkeypatch):
    _, svc, _ = world.build()
    assert svc.default_venv_dir("x") == os.path.join(world.wh, "x")
    assert svc.default_venv_dir("") == os.path.join(os.getcwd(), ".venv")
    monkeypatch.delenv("WORKON_HOME")
    assert svc.default_venv_dir(" x ") == os.path.join(os.path.expanduser("~"), ".virtualenvs", "x")


# ---------------------------------------------------------------- create venv
def test_create_venv_plan_lists_exact_commands_and_chains_validate_then_refresh(world):
    target = os.path.join(world.wh, "new")
    new_py = envtype._venv_python(target)

    def handle(cmd, line):
        if is_venv_create(cmd):
            make_venv(target)
        return 0

    runner = Runner(handle)
    s, svc, events = world.build(runner=runner)
    res = svc.plan_create_venv("new", target, world.base_py, system_site=True, upgrade_deps=True,
                               with_pip=False)
    plan = res["plan"]
    argv = packages.venv_create_argv(world.base_py, target, system_site=True, upgrade_deps=True,
                                     with_pip=False)
    assert [st["cmd"] for st in plan["steps"]] == [
        winproc.cmd_text(argv), winproc.cmd_text(envtype.verify_python_argv(new_py))]
    assert plan["confirm"] == "none" and plan["warnings"] == []
    calls = world.target_calls
    out = run(s, res)
    assert out["job"]["kind"] == "envs.venv-create"
    assert runner.calls == [argv, envtype.verify_python_argv(new_py)]
    assert svc.state()["last"]["created"] == new_py
    assert world.target_calls > calls                           # session.refresh_targets()
    assert s.t("pkg.create_done") in job_of(s, "validate").lines
    assert last_envs(events)["last"]["created"] == new_py
    assert offers(events) == []


def test_create_venv_blank_folder_uses_the_default_for_the_name(world):
    _, svc, _ = world.build()
    plan = svc.plan_create_venv("proj2", "  ", world.base_py)["plan"]
    assert plan["steps"][0]["cmd"].endswith(winproc.cmd_text([os.path.join(world.wh, "proj2")]))


def test_create_venv_without_a_base_uses_the_session_target(world):
    s, svc, _ = world.build()
    s.python = world.base_py
    plan = svc.plan_create_venv("v", os.path.join(world.wh, "v"), "")["plan"]
    assert plan["steps"][0]["cmd"].startswith(winproc.cmd_text([world.base_py]))


def test_create_venv_guards(world, monkeypatch):
    s, svc, _ = world.build()
    ok_target = os.path.join(world.wh, "new")
    refuses(s, "pkg.no_python", svc.plan_create_venv, "n", ok_target, str(world.tmp / "nope.exe"))
    full = world.tmp / "full"
    full.mkdir()
    (full / "f.txt").write_text("x")
    refuses(s, "pkg.dir_not_empty", svc.plan_create_venv, "n", str(full), world.base_py)
    monkeypatch.setattr(svc, "default_venv_dir", lambda name: "")
    refuses(s, "pkg.need_target_dir", svc.plan_create_venv, "", "", world.base_py)
    with monkeypatch.context() as m:
        m.setattr(os, "access", lambda p, mode: False)
        refuses(s, "pkg.dir_not_writable", svc.plan_create_venv, "n",
                str(world.tmp / "missing" / "new"), world.base_py)
    same = str(world.tmp / "same")
    base_in_target = _touch(envtype._venv_python(same))
    monkeypatch.setattr(envtype, "target_dir_ok_for_create", lambda p: (True, ""))
    refuses(s, "pkg.same_as_base", svc.plan_create_venv, "n", same, base_in_target)


def test_low_disk_is_a_warning_that_needs_a_yes(world):
    s, svc, _ = world.build(disk_free=lambda p: 0)
    plan = svc.plan_create_venv("n", os.path.join(world.wh, "n"), world.base_py)["plan"]
    assert plan["warnings"] == [s.t("pkg.low_disk")] and plan["confirm"] == "yesno"

    def broken(p):
        raise OSError("no stat")

    _, svc2, _ = world.build(disk_free=broken)
    assert svc2.plan_create_venv("n", os.path.join(world.wh, "n"), world.base_py)["plan"][
        "warnings"] == []


def test_failed_venv_create_offers_the_guarded_delete_of_the_partial_env(world):
    target = os.path.join(world.wh, "half")

    def handle(cmd, line):
        if is_venv_create(cmd):
            make_venv(target, python=False)                     # pyvenv.cfg, no interpreter
            return 1
        return 0

    deleted = []
    s, svc, events = world.build(runner=Runner(handle),
                                 deleter=lambda p: deleted.append(p) or (True, ""))
    run(s, svc.plan_create_venv("half", target, world.base_py))
    job = job_of(s, "venv-create")
    assert job.state == "failed" and s.t("pkg.op_failed") in job.lines
    [offer] = offers(events)
    plan = offer["plan"]
    assert plan["confirm"] == "yesno" and plan["danger"]
    assert plan["note"] == s.t("pkg.offer_delete_partial") and plan["steps"][0]["cmd"] == target
    run(s, offer)
    assert deleted == [target]
    assert s.t("pkg.delete_done") in job_of(s, "venv-delete").lines


def test_no_delete_offer_when_the_guard_refuses(world):
    s, svc, events = world.build(runner=Runner(lambda c, line: 1))   # nothing was created
    run(s, svc.plan_create_venv("x", os.path.join(world.wh, "x"), world.base_py))
    assert job_of(s, "venv-create").state == "failed" and offers(events) == []


def test_failed_validation_reports_and_offers_delete(world):
    target = os.path.join(world.wh, "nopip")

    def handle(cmd, line):
        if is_venv_create(cmd):
            make_venv(target)
            return 0
        return 1                                                 # pip --version fails

    s, svc, events = world.build(runner=Runner(handle))
    run(s, svc.plan_create_venv("nopip", target, world.base_py))
    job = job_of(s, "validate")
    assert job.state == "failed" and s.t("pkg.validate_failed") in job.lines
    assert len(offers(events)) == 1 and svc.state()["last"]["created"] is None


# ---------------------------------------------------------------- create conda
def test_create_conda_guards(world):
    s, svc, _ = world.build(conda=False)
    refuses(s, "pkg.no_conda", svc.plan_create_conda, "fresh", "3.12", "conda-forge")
    s, svc, _ = world.build(lister=lambda: [str(world.tmp / "other" / "taken")])
    for bad in ("bad name!", "base", "", "-x"):
        refuses(s, "pkg.bad_env_name", svc.plan_create_conda, bad, "3.12", "")
    for bad in ("", "3", "x.y", "3.12; rm"):
        refuses(s, "pkg.bad_py_version", svc.plan_create_conda, "fresh", bad, "")
    refuses(s, "pkg.env_exists", svc.plan_create_conda, "TAKEN", "3.12", "")   # registered name
    refuses(s, "pkg.env_exists", svc.plan_create_conda, "dev", "3.12", "")     # prefix exists


def test_create_conda_success_is_judged_by_the_json_result_not_rc(world):
    prefix = os.path.join(world.root, "envs", "fresh")
    argv = packages.conda_create_argv(world.conda, name="fresh", python="3.11", specs=["pip"],
                                      channels=("conda-forge", "bioconda"))

    def handle(cmd, line):
        if cmd[1] == "create":
            make_conda_env(prefix)
            line(OK_JSON)
            return 1
        return 0

    runner = Runner(handle)
    s, svc, events = world.build(runner=runner)
    res = svc.plan_create_conda(" fresh ", "3.11", "conda-forge, bioconda")
    assert res["plan"]["steps"][0]["cmd"] == winproc.cmd_text(argv)
    assert res["plan"]["confirm"] == "none"
    run(s, res)
    assert runner.calls[0] == argv and is_validate(runner.calls[1])
    assert svc.state()["last"]["created"] == envtype._env_python(prefix)
    assert offers(events) == []


def test_failed_conda_create_offers_conda_env_remove(world):
    prefix = os.path.join(world.root, "envs", "broken")

    def handle(cmd, line):
        if cmd[1] == "create":
            make_conda_env(prefix, python=False)
            line(FAIL_JSON)
            return 0                                             # rc 0 but the result failed
        line(OK_JSON)
        return 0

    runner = Runner(handle)
    s, svc, events = world.build(runner=runner)
    run(s, svc.plan_create_conda("broken", "3.12", ""))
    assert job_of(s, "conda-create").state == "failed"
    assert not any(is_validate(c) for c in runner.calls)
    [offer] = offers(events)
    remove = packages.conda_env_remove_argv(world.conda, prefix=prefix)
    assert offer["plan"]["steps"][0]["cmd"] == winproc.cmd_text(remove)
    run(s, offer)
    assert runner.calls[-1] == remove
    assert s.t("pkg.delete_done") in job_of(s, "conda-delete").lines


# ---------------------------------------------------------------- clone
def test_clone_conda_uses_the_clone_flag_and_validates(world):
    prefix = os.path.join(world.root, "envs", "copy")

    def handle(cmd, line):
        if "--clone" in cmd:
            make_conda_env(prefix)
            line(OK_JSON)
        return 0

    runner = Runner(handle)
    s, svc, _ = world.build(runner=runner)
    refuses(s, "pkg.env_exists", svc.plan_clone, eid(world.dev_py), "dev", "")
    refuses(s, "pkg.bad_env_name", svc.plan_clone, eid(world.dev_py), "a b", "")
    res = svc.plan_clone(eid(world.dev_py), "copy", "")
    argv = packages.conda_create_argv(world.conda, name="copy", clone="dev")
    assert res["plan"]["steps"][0]["cmd"] == winproc.cmd_text(argv)
    run(s, res)
    assert runner.calls[0] == argv and is_validate(runner.calls[1])
    assert svc.state()["last"]["created"] == envtype._env_python(prefix)


def test_clone_venv_chain_writes_a_clean_temp_file_and_removes_it(world):
    target = os.path.join(world.wh, "copy")
    seen = {}

    def handle(cmd, line):
        if "freeze" in cmd:
            line("$ " + winproc.cmd_text(cmd))
            line("[notice] A new release of pip is available")
            line("numpy==2.5")
            line("-e git+https://example.invalid/x.git#egg=x")
        elif is_venv_create(cmd):
            make_venv(target)
        elif "-r" in cmd:
            with open(cmd[-1], encoding="utf-8") as f:
                seen["req"] = f.read()
        return 0

    runner = Runner(handle)
    s, svc, _ = world.build(runner=runner)
    res = svc.plan_clone(eid(world.proj_py), "", target)
    assert [st["label"] for st in res["plan"]["steps"]] == [
        s.t("pkg.export_req"), s.t("pkg.create_venv"), s.t("pkg.install_req"),
        s.t("envs.step_validate")]
    run(s, res)
    new_py = envtype._venv_python(target)
    assert runner.calls[0] == packages.pip_freeze_argv(world.proj_py)
    assert runner.calls[1] == packages.venv_create_argv(world.proj_py, target)
    assert runner.calls[2][:-1] == packages.pip_install_req_argv(new_py, "x")[:-1]
    assert is_validate(runner.calls[3])
    assert "numpy==2.5" in seen["req"] and "$ " not in seen["req"] and "[notice]" not in seen["req"]
    assert s.t("pkg.freeze_warn") in job_of(s, "venv-clone-freeze").lines
    assert no_temp_left(world) and svc.state()["last"]["created"] == new_py


def test_clone_venv_blank_folder_defaults_from_the_name_or_is_refused(world):
    s, svc, _ = world.build()
    refuses(s, "pkg.need_target_dir", svc.plan_clone, eid(world.proj_py), "", "")
    plan = svc.plan_clone(eid(world.proj_py), "copy2", "")["plan"]
    assert plan["steps"][1]["cmd"].endswith(winproc.cmd_text([os.path.join(world.wh, "copy2")]))


def test_clone_venv_failed_create_removes_the_temp_and_stops(world):
    def handle(cmd, line):
        if "freeze" in cmd:
            line("numpy==2.5")
            return 0
        return 1 if is_venv_create(cmd) else 0

    runner = Runner(handle)
    s, svc, _ = world.build(runner=runner)
    run(s, svc.plan_clone(eid(world.proj_py), "", os.path.join(world.wh, "copy")))
    assert len(runner.calls) == 2 and job_of(s, "venv-clone-create").state == "failed"
    assert no_temp_left(world)


def test_clone_venv_failed_freeze_removes_the_temp(world):
    runner = Runner(lambda cmd, line: 1)
    s, svc, events = world.build(runner=runner)
    run(s, svc.plan_clone(eid(world.proj_py), "", os.path.join(world.wh, "copy")))
    assert len(runner.calls) == 1 and job_of(s, "venv-clone-freeze").state == "failed"
    assert no_temp_left(world) and offers(events) == []


def test_clone_venv_cancel_removes_the_temp(world):
    entered, gate = threading.Event(), threading.Event()

    def handle(cmd, line):
        entered.set()
        gate.wait(10)
        line("numpy==2.5")
        return 0

    runner = Runner(handle)
    s, svc, _ = world.build(runner=runner)
    s.run_plan(svc.plan_clone(eid(world.proj_py), "", os.path.join(world.wh, "c"))["plan"]["id"])
    assert entered.wait(10)
    assert not no_temp_left(world)                               # made at run time
    assert s.cancel()
    gate.set()
    assert s.jobs.wait_idle(10)
    assert job_of(s, "venv-clone-freeze").state == "cancelled"
    assert len(runner.calls) == 1 and no_temp_left(world)


# ---------------------------------------------------------------- export
def test_export_conda_writes_the_yaml_body_atomically(world):
    out = str(world.tmp / "out" / "environment.yml")
    os.makedirs(os.path.dirname(out))

    def handle(cmd, line):
        line("$ " + winproc.cmd_text(cmd))
        line("Collecting package metadata (repodata.json): done")
        line("name: dev")
        line("dependencies:")
        line("- python=3.12")
        return 0

    runner = Runner(handle)
    s, svc, _ = world.build(runner=runner)
    res = svc.export(eid(world.dev_py), out, from_history=True)
    assert res["warnings"] == [s.t("pkg.from_history_warn")]
    assert s.jobs.wait_idle(10)
    assert runner.calls == [packages.conda_env_export_argv(
        world.conda, name="dev", prefix=world.dev, from_history=True, no_builds=True)]
    with open(out, encoding="utf-8") as f:
        body = f.read()
    assert body == "name: dev\ndependencies:\n- python=3.12\n"
    assert os.listdir(os.path.dirname(out)) == ["environment.yml"]   # no .tmp left
    job = job_of(s, "conda-export")
    assert job.state == "done" and s.t("pkg.req_saved", path=out) in job.lines
    assert s.t("pkg.from_history_warn") in job.lines


def test_export_venv_writes_the_freeze_body(world):
    out = str(world.tmp / "requirements.txt")

    def handle(cmd, line):
        line("$ " + winproc.cmd_text(cmd))
        line("[notice] A new release of pip is available")
        line("numpy==2.1")
        return 0

    runner = Runner(handle)
    s, svc, _ = world.build(runner=runner)
    assert svc.export(eid(world.proj_py), out)["warnings"] == []
    assert s.jobs.wait_idle(10)
    assert runner.calls == [packages.pip_freeze_argv(world.proj_py)]
    with open(out, encoding="utf-8") as f:
        assert f.read() == "numpy==2.1\n"


def test_export_refuses_an_empty_body_and_a_missing_path(world):
    out = str(world.tmp / "environment.yml")
    s, svc, _ = world.build(runner=Runner(lambda cmd, line: line("Collecting metadata") or 0))
    refuses(s, "envs.need_path", svc.export, eid(world.dev_py), "")
    svc.export(eid(world.dev_py), out)
    assert s.jobs.wait_idle(10)
    job = job_of(s, "conda-export")
    assert not os.path.exists(out)
    assert job.state == "failed" and s.t("pkg.req_empty") in job.lines


def test_export_write_error_fails_the_job(world):
    out = str(world.tmp / "no" / "such" / "dir" / "r.txt")
    s, svc, _ = world.build(runner=Runner(lambda cmd, line: line("numpy==2.1") or 0))
    svc.export(eid(world.proj_py), out)
    assert s.jobs.wait_idle(10)
    job = job_of(s, "venv-export")
    assert job.state == "failed" and job.lines[-1].startswith("error: ")


def test_export_of_a_conda_env_without_conda_is_refused(world):
    s, svc, _ = world.build(conda=False)
    refuses(s, "pkg.no_conda", svc.export, eid(world.dev_py), str(world.tmp / "e.yml"))


# ---------------------------------------------------------------- import
def _yml(world):
    path = world.tmp / "environment.yml"
    path.write_text("name: dev\ndependencies:\n- python=3.12\n")
    return str(path)


def _req(world):
    path = world.tmp / "requirements.txt"
    path.write_text("numpy==2.5\n")
    return str(path)


def test_import_yaml_creates_a_new_env(world):
    yml = _yml(world)
    runner = Runner()
    s, svc, _ = world.build(runner=runner)
    res = svc.plan_import(yml)                                   # the YAML names the env
    argv = packages.conda_env_create_file_argv(world.conda, yml)
    assert [st["cmd"] for st in res["plan"]["steps"]] == [winproc.cmd_text(argv)]
    run(s, res)
    assert runner.calls == [argv]                                # no prefix known: no validate
    assert s.t("pkg.create_done") in job_of(s, "conda-import").lines

    prefix = os.path.join(world.root, "envs", "fresh")

    def handle(cmd, line):
        if cmd[1:3] == ["env", "create"]:
            make_conda_env(prefix)
        return 0

    runner2 = Runner(handle)
    s2, svc2, _ = world.build(runner=runner2)
    res = svc2.plan_import(yml, name="fresh")
    run(s2, res)
    assert runner2.calls[0] == packages.conda_env_create_file_argv(world.conda, yml, name="fresh")
    assert is_validate(runner2.calls[1])
    assert svc2.state()["last"]["created"] == envtype._env_python(prefix)


def test_import_yaml_updates_an_existing_env_and_prune_needs_a_yes(world):
    yml = _yml(world)
    s, svc, _ = world.build(lister=lambda: [world.dev])
    plan = svc.plan_import(yml, name="dev")["plan"]
    assert plan["steps"][0]["cmd"] == winproc.cmd_text(
        packages.conda_env_update_argv(world.conda, yml, name="dev", prune=False))
    assert plan["confirm"] == "none" and "--prune" not in plan["steps"][0]["cmd"]
    plan = svc.plan_import(yml, name="dev", prune=True)["plan"]
    assert plan["steps"][0]["cmd"] == winproc.cmd_text(
        packages.conda_env_update_argv(world.conda, yml, name="dev", prune=True))
    assert plan["warnings"] == [s.t("pkg.prune_warn")]
    assert plan["confirm"] == "yesno" and plan["danger"]


def test_import_yaml_update_failing_validation_never_offers_to_delete_the_existing_env(world):
    yml = _yml(world)
    runner = Runner(lambda cmd, line: 1 if is_validate(cmd) else 0)
    s, svc, events = world.build(runner=runner)
    run(s, svc.plan_import(yml, name="dev"))
    assert job_of(s, "validate").state == "failed" and offers(events) == []


def test_import_yaml_create_failure_is_reported_without_validate(world):
    runner = Runner(lambda cmd, line: line(FAIL_JSON) or 1)
    s, svc, events = world.build(runner=runner)
    run(s, svc.plan_import(_yml(world), name="fresh"))
    job = job_of(s, "conda-import")
    assert len(runner.calls) == 1 and job.state == "failed" and s.t("pkg.op_failed") in job.lines
    assert offers(events) == []


def test_import_yaml_refusals(world):
    yml = _yml(world)
    s, svc, _ = world.build(conda=False)
    refuses(s, "pkg.no_conda", svc.plan_import, yml)
    s, svc, _ = world.build()
    refuses(s, "pkg.bad_env_name", svc.plan_import, yml, name="bad name")
    gone = str(world.tmp / "gone.yml")
    with pytest.raises(UserError, match=re.escape(s.t("envs.file_missing", path=gone))):
        svc.plan_import(gone)
    with pytest.raises(UserError):
        svc.plan_import("")


def test_import_requirements_into_a_new_venv(world):
    req = _req(world)
    target = os.path.join(world.wh, "imp")
    new_py = envtype._venv_python(target)

    def handle(cmd, line):
        if is_venv_create(cmd):
            make_venv(target)
        return 0

    runner = Runner(handle)
    s, svc, _ = world.build(runner=runner)
    s.python = world.base_py                                     # base = the session's target
    refuses(s, "pkg.need_target_dir", svc.plan_import, req)
    res = svc.plan_import(req, name="imp")                       # default folder from the name
    run(s, res)
    assert runner.calls[0] == packages.venv_create_argv(world.base_py, target)
    assert runner.calls[1] == packages.pip_install_req_argv(new_py, req)
    assert is_validate(runner.calls[2])
    assert svc.state()["last"]["created"] == new_py


def test_failed_requirements_install_into_a_new_venv_offers_delete(world):
    req = _req(world)
    target = os.path.join(world.wh, "imp")

    def handle(cmd, line):
        if is_venv_create(cmd):
            make_venv(target)
            return 0
        return 1

    s, svc, events = world.build(runner=Runner(handle))
    s.python = world.base_py
    run(s, svc.plan_import(req, target_dir=target))
    assert job_of(s, "venv-import-install").state == "failed" and len(offers(events)) == 1


def test_import_requirements_into_an_existing_env(world):
    req = _req(world)
    runner = Runner()
    s, svc, events = world.build(runner=runner)
    res = svc.plan_import(req, into_id=eid(world.proj_py))
    run(s, res)
    assert runner.calls == [packages.pip_install_req_argv(world.proj_py, req)]
    assert s.t("pkg.create_done") in job_of(s, "req-install").lines and offers(events) == []
    refuses(s, "pkg.warn_base", svc.plan_import, req, into_id=eid(world.root_py))
    os.remove(world.proj_py)
    refuses(s, "pkg.no_python", svc.plan_import, req, into_id=eid(world.proj_py))


# ---------------------------------------------------------------- delete
def test_delete_conda_needs_the_typed_name_and_runs_env_remove(world):
    def handle(cmd, line):
        line(OK_JSON)
        return 0

    runner = Runner(handle)
    s, svc, events = world.build(runner=runner)
    res = svc.plan_delete(eid(world.dev_py))
    plan = res["plan"]
    json.dumps(plan)
    remove = packages.conda_env_remove_argv(world.conda, prefix=world.dev)
    assert plan["confirm"] == "type" and plan["confirm_word"] == "dev" and plan["danger"]
    assert plan["steps"][0]["cmd"] == winproc.cmd_text(remove)
    assert plan["note"] == s.t("pkg.confirm_delete", name="dev")
    for wrong in ("", "de", "dev2"):
        with pytest.raises(UserError):
            s.run_plan(plan["id"], typed=wrong)
    assert runner.calls == []
    run(s, res, typed="DEV" if NT else "dev")                    # Windows ignores case
    assert runner.calls == [remove]
    assert s.t("pkg.delete_done") in job_of(s, "conda-delete").lines
    assert last_envs(events) is not None


@pytest.mark.skipif(NT, reason="POSIX names are case-sensitive")
def test_delete_typed_name_is_case_sensitive_off_windows(world):
    s, svc, _ = world.build()
    plan = svc.plan_delete(eid(world.dev_py))["plan"]
    with pytest.raises(UserError):
        s.run_plan(plan["id"], typed="DEV")


def test_delete_conda_guards(world, monkeypatch):
    s, svc, _ = world.build()
    refuses(s, "pkg.cannot_delete_base", svc.plan_delete, eid(world.root_py))
    s.python = world.dev_py                                      # the install target stays put
    refuses(s, "pkg.cannot_delete_active", svc.plan_delete, eid(world.dev_py))
    s.python = ""
    monkeypatch.setattr(sys, "prefix", "")                      # running env unknown: fail closed
    refuses(s, "pkg.cannot_delete_running", svc.plan_delete, eid(world.dev_py))
    refuses(s, "pkg.cannot_delete_running", svc.plan_delete, eid(world.proj_py))


def test_a_delete_plan_is_checked_again_when_it_runs(world):
    runner = Runner(lambda cmd, line: 0)
    s, svc, _ = world.build(runner=runner)
    plan = svc.plan_delete(eid(world.dev_py))["plan"]
    s.python = world.dev_py                          # made the install target after the plan
    with pytest.raises(UserError, match=re.escape(s.t("pkg.cannot_delete_active"))):
        s.run_plan(plan["id"], typed="dev")
    assert runner.calls == []


def test_a_failed_export_never_writes_the_file(world):
    out = world.tmp / "requirements.txt"
    out.write_text("keep me\n", encoding="utf-8")
    s, svc, _ = world.build(runner=Runner(lambda cmd, line: line("numpy==2.1") or 1))
    svc.export(eid(world.proj_py), str(out))
    assert s.jobs.wait_idle(10)
    assert job_of(s, "venv-export").state == "failed"
    assert out.read_text(encoding="utf-8") == "keep me\n"


def test_delete_conda_without_a_conda_exe_is_refused(world):
    s, svc, _ = world.build(conda=False)
    refuses(s, "pkg.no_conda", svc.plan_delete, eid(world.dev_py))


def test_delete_a_failed_conda_remove_is_reported(world):
    def handle(cmd, line):
        line(FAIL_JSON)
        return 0

    s, svc, _ = world.build(runner=Runner(handle))
    run(s, svc.plan_delete(eid(world.dev_py)), typed="dev")
    job = job_of(s, "conda-delete")
    assert job.state == "failed" and s.t("pkg.op_failed") in job.lines


def test_delete_venv_runs_the_deleter_and_reports_failures(world):
    results = [(True, ""), (False, "python.exe is locked")]
    deleted = []
    s, svc, _ = world.build(deleter=lambda p: deleted.append(p) or results.pop(0))
    res = svc.plan_delete(eid(world.proj_py))
    assert res["plan"]["steps"][0]["cmd"] == world.proj and res["plan"]["confirm_word"] == "proj"
    run(s, res, typed="proj")
    assert deleted == [world.proj]
    assert s.t("pkg.delete_done") in job_of(s, "venv-delete").lines
    run(s, svc.plan_delete(eid(world.proj_py)), typed="proj")
    job = job_of(s, "venv-delete")
    assert job.state == "failed"
    assert s.t("pkg.delete_failed", detail="python.exe is locked") in job.lines


def test_delete_venv_guards(world):
    loose = str(world.tmp / "loose" / "v")
    loose_py = make_venv(loose)
    world.targets.append(("venv: v", loose_py))
    s, svc, _ = world.build()
    refuses(s, "pkg.not_a_venv", svc.plan_delete, eid(loose_py))          # outside the venv roots


def test_the_running_venv_is_never_deleted(world, monkeypatch):
    s, svc, _ = world.build()
    monkeypatch.setattr(sys, "prefix", world.proj)   # this app runs from that venv
    refuses(s, "pkg.cannot_delete_running", svc.plan_delete, eid(world.proj_py))


# ---------------------------------------------------------------- frozen / busy
def test_frozen_app_is_never_the_interpreter_of_a_command(world):
    s, svc, _ = world.build(frozen=True)
    refuses(s, "pkg.no_target_frozen", svc.plan_create_venv, "n", os.path.join(world.wh, "n"),
            sys.executable)
    refuses(s, "pkg.no_target_frozen", svc.export, eid(sys.executable), str(world.tmp / "r.txt"))
    refuses(s, "pkg.no_target_frozen", svc.plan_clone, eid(sys.executable), "",
            os.path.join(world.wh, "c"))


def test_busy_becomes_a_user_error_and_leaves_no_temp(world):
    s, svc, _ = world.build(runner=Runner())
    gate = threading.Event()
    s.jobs.start_call("hold", lambda job, line: gate.wait(10), title="hold")
    try:
        res = svc.plan_create_venv("n", os.path.join(world.wh, "n"), world.base_py)
        refuses(s, "pkg.doctor_busy", s.run_plan, res["plan"]["id"])
        res = svc.plan_clone(eid(world.proj_py), "", os.path.join(world.wh, "c"))
        refuses(s, "pkg.doctor_busy", s.run_plan, res["plan"]["id"])
        assert no_temp_left(world)
        refuses(s, "pkg.doctor_busy", svc.export, eid(world.proj_py), str(world.tmp / "r.txt"))
        svc.refresh()                                            # the light listing still runs
    finally:
        gate.set()
    assert s.jobs.wait_idle(10)
