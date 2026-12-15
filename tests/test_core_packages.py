import atexit
import json
import os
import re
import shutil
import sys
import tempfile
import threading

import pytest

from setup_ready import envtype, health, packages, winproc
from setup_ready.core_packages import PackagesService
from setup_ready.core_session import Session, UserError
from setup_ready.core_settings import Settings


def _fake_venv() -> str:
    """A venv-shaped target. The runner's own Python may be a system install (CI's is), which the
    base/shared guard rightly refuses to change; every command here is scripted, never run."""
    prefix = tempfile.mkdtemp(prefix="sr-venv-")
    atexit.register(shutil.rmtree, prefix, True)
    bindir = os.path.join(prefix, "Scripts" if os.name == "nt" else "bin")
    os.makedirs(bindir)
    open(os.path.join(prefix, "pyvenv.cfg"), "w").close()
    exe = os.path.join(bindir, "python.exe" if os.name == "nt" else "python")
    open(exe, "w").close()
    return exe


PY = _fake_venv()


def _msg(s, key, **fmt):
    return re.escape(s.t(key, **fmt))


PIP_LIST = ('[{"name": "numpy", "version": "2.1"}, {"name": "Pandas", "version": "2.2"}, '
            '{"name": "pip", "version": "24.0"}]')


def _op(cmd):
    """What a captured argv does: pip subcommand, conda subcommand, or the special cases."""
    if "--dry-run" in cmd:
        return "preview"
    if "--outdated" in cmd:
        return "outdated"
    if cmd[1:3] == ["-m", "pip"]:
        return cmd[4]
    if cmd[1] == "-c":                                 # the stdlib distribution listing
        return "list"
    if cmd[1:3] == ["-m", "ensurepip"]:
        return "ensurepip"
    return cmd[1]


class Runner:
    """runner(argv, emit_line) -> rc. Echoes "$ cmd" like the real stream, then the scripted
    output for the argv's op; `block` makes that op wait until released."""

    def __init__(self, out=None, block=None):
        self.out = out or {}
        self.calls = []
        self.block = block
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, cmd, line):
        op = _op(cmd)
        self.calls.append(cmd)
        line("$ " + winproc.cmd_text(cmd))
        if op == self.block:
            self.started.set()
            self.release.wait(10)
        rc, text = self.out.get(op, (0, ""))
        for ln in text.splitlines():
            line(ln)
        return rc

    def ops(self):
        return [_op(c) for c in self.calls]


def _session(tmp_path, *, frozen=False, conda_exe=None, targets=None):
    events = []
    s = Session(lambda e, d: events.append((e, d)), settings=Settings(str(tmp_path / "s.json")),
                build_report=lambda **k: health.HealthReport(), frozen=frozen,
                conda_exe=conda_exe,
                targets=targets or (lambda: [("current", PY)]),
                env_info=envtype.EnvInfo("venv", "venv", "x", sys.prefix, False))
    s.python = PY                                      # picked: install there, not in the runner
    return s, events


def _svc(tmp_path, runner=None, fetcher=None, **kw):
    s, events = _session(tmp_path, **kw)
    return PackagesService(s, runner=runner or Runner(), fetcher=fetcher), s, events


def _conda_env(tmp_path, monkeypatch, name="dev", *, with_exe=True):
    """A fake conda install under tmp_path: <root>/envs/<name> (conda-meta marker) and, when
    with_exe, <root>/Scripts/conda.exe as the session's conda."""
    monkeypatch.delenv("MAMBA_EXE", raising=False)      # pick_conda_backend would prefer it
    prefix = tmp_path / "conda" / "envs" / name
    (prefix / "conda-meta").mkdir(parents=True)
    exe = str(tmp_path / "conda" / "Scripts" / "conda.exe") if with_exe else None
    return str(prefix), os.path.join(str(prefix), "python.exe"), exe


def _use(s, label, py):
    s.targets.append({"label": label, "python": py, "name": label})
    s.python = py                                     # set_python would also rescan


def _run(s, result):
    out = s.run_plan(result["plan"]["id"])
    assert s.jobs.wait_idle(10)
    return out


# ---------------------------------------------------------------- listing
def test_refresh_parses_pip_list_into_rows_and_curated_versions(tmp_path):
    r = Runner({"list": (0, PIP_LIST)})
    svc, s, events = _svc(tmp_path, r)
    assert s.services["packages"] is svc
    job = svc.refresh()["job"]
    assert job["kind"] == "pkg:list"
    assert s.jobs.wait_idle(10)
    assert r.calls == [packages.dist_list_argv(PY)]
    st = svc.state()
    assert st["target"]["python"] == PY and st["target"]["backend"] == "pip"
    assert st["target"]["kind"] == "venv" and st["target"]["is_shared"] is False
    assert [(x["name"], x["version"], x["outdated"]) for x in st["rows"]] == \
        [("numpy", "2.1", False), ("Pandas", "2.2", False), ("pip", "24.0", False)]
    data = next(c for c in st["curated"] if c["key"] == "pkg.cat.data")
    assert data["title"] == s.t("pkg.cat.data")
    assert {i["name"]: i["installed"] for i in data["items"]}["numpy"] == "2.1"
    assert {i["name"]: i["installed"] for i in data["items"]}["scipy"] == ""
    snaps = [d for e, d in events if e == "packages"]
    assert any(d["loading"] for d in snaps) and snaps[-1]["loading"] is False
    assert snaps[-1]["rows"] == st["rows"]
    json.dumps(st)                                     # JSON-safe


def test_a_different_target_does_not_show_the_previous_list(tmp_path, monkeypatch):
    svc, s, _ = _svc(tmp_path, Runner({"list": (0, PIP_LIST)}))
    svc.refresh()
    assert s.jobs.wait_idle(10) and svc.state()["rows"]
    _prefix, py, _exe = _conda_env(tmp_path, monkeypatch, with_exe=False)
    _use(s, "conda: dev", py)
    st = svc.state()
    assert st["rows"] == [] and st["target"]["python"] == py and st["target"]["label"] == "conda: dev"


def test_conda_target_lists_with_conda_and_flags_a_mixed_env(tmp_path, monkeypatch):
    prefix, py, exe = _conda_env(tmp_path, monkeypatch)
    out = ('[{"name":"numpy","version":"2.1","channel":"conda-forge"},'
           '{"name":"requests","version":"2.31","channel":"pypi"}]')
    r = Runner({"list": (0, out)})
    svc, s, _ = _svc(tmp_path, r, conda_exe=exe)
    _use(s, "conda: dev", py)
    svc.refresh()
    assert s.jobs.wait_idle(10)
    assert r.calls == [packages.conda_list_argv(exe, name="dev", prefix=prefix)]
    st = svc.state()
    assert st["target"]["backend"] == "conda" and st["target"]["conda"] == exe
    assert [x["name"] for x in st["rows"]] == ["numpy", "requests"] and st["mixed_env"] is True


def test_outdated_marks_rows_and_upgrade_all_clears_them(tmp_path):
    outdated = ('[{"name": "numpy", "version": "2.1", "latest_version": "2.3", '
                '"latest_filetype": "wheel"}]')
    r = Runner({"list": (0, PIP_LIST), "outdated": (0, outdated)})
    svc, s, _ = _svc(tmp_path, r)
    with pytest.raises(UserError, match=_msg(s, "pkg.no_outdated")):
        svc.upgrade_outdated()                          # nothing known yet
    svc.refresh()
    s.jobs.wait_idle(10)
    svc.outdated()
    s.jobs.wait_idle(10)
    rows = {x["name"]: x for x in svc.state()["rows"]}
    assert rows["numpy"]["latest"] == "2.3" and rows["numpy"]["outdated"] is True  # not "2.1"
    assert rows["Pandas"]["latest"] == "" and rows["Pandas"]["outdated"] is False

    plan = svc.upgrade_outdated()["plan"]
    argv = packages.pip_install_argv(PY, ["numpy"], upgrade=True)
    assert plan["confirm"] == "yesno" and plan["steps"][0]["cmd"] == winproc.cmd_text(argv)
    r.out["list"] = (0, '[{"name": "numpy", "version": "2.3"}, {"name": "Pandas", "version": "2.2"}]')
    _run(s, {"plan": plan})
    assert r.ops()[-2:] == ["install", "list"]
    assert not any(x["outdated"] for x in svc.state()["rows"])   # refreshed: now current


def test_outdated_with_nothing_to_upgrade_says_so(tmp_path):
    svc, s, _ = _svc(tmp_path, Runner({"outdated": (0, "[]")}))
    svc.outdated()
    s.jobs.wait_idle(10)
    assert svc.state()["message"] == s.t("pkg.no_outdated")


def test_details_parses_pip_show_or_keeps_the_raw_text(tmp_path):
    show = ("Name: numpy\nVersion: 2.1\nSummary: arrays\nLocation: C:\\site\n"
            "Requires: \nRequired-by: pandas, scipy\nHome-page: https://numpy.org")
    r = Runner({"show": (0, show)})
    svc, s, _ = _svc(tmp_path, r)
    svc.details("numpy")
    s.jobs.wait_idle(10)
    d = svc.state()["details"]
    assert d["name"] == "numpy" and d["version"] == "2.1" and d["requires"] == []
    assert d["required_by"] == ["pandas", "scipy"] and d["location"] == "C:\\site"
    r.out["show"] = (1, "WARNING: Package(s) not found: nope")
    svc.details("nope")
    s.jobs.wait_idle(10)
    assert svc.state()["details"] == "WARNING: Package(s) not found: nope"
    with pytest.raises(UserError):
        svc.details("--index-url=x")


def test_check_and_cache_info_use_the_backend(tmp_path, monkeypatch):
    r = Runner()
    svc, s, _ = _svc(tmp_path, r)
    svc.check()
    s.jobs.wait_idle(10)
    svc.cache_info()
    s.jobs.wait_idle(10)
    assert r.calls == [packages.pip_check_argv(PY),
                       packages.pip_cache_info_argv(PY)]
    _prefix, py, exe = _conda_env(tmp_path, monkeypatch)
    svc2, s2, _ = _svc(tmp_path / "b", r, conda_exe=exe)
    _use(s2, "conda: dev", py)
    svc2.cache_info()
    s2.jobs.wait_idle(10)
    assert r.calls[-1] == packages.conda_clean_argv(exe, dry_run=True)


# ---------------------------------------------------------------- install plans
def test_install_plan_lists_the_command_runs_it_and_refreshes(tmp_path):
    r = Runner({"list": (0, PIP_LIST)})
    svc, s, _ = _svc(tmp_path, r)
    plan = svc.install(["numpy==2.1"])["plan"]
    argv = packages.pip_install_argv(PY, ["numpy==2.1"], upgrade=True)
    assert plan["confirm"] == "none" and plan["warnings"] == []
    assert plan["steps"] == [{"label": plan["title"], "cmd": winproc.cmd_text(argv)}]
    assert r.calls == []                               # nothing runs before the plan does
    out = _run(s, {"plan": plan})
    assert out["job"]["kind"] == "pkg:change"
    assert r.calls == [argv, packages.dist_list_argv(PY)]
    st = svc.state()
    assert st["message"] == s.t("remedy.done") and len(st["rows"]) == 3
    assert svc.copy_last_command() == winproc.cmd_text(argv)    # not the chained refresh


def test_a_failed_pip_install_reports_its_rc_and_still_refreshes(tmp_path):
    r = Runner({"install": (1, "ERROR: no matching distribution")})
    svc, s, _ = _svc(tmp_path, r)
    _run(s, svc.install(["nope"]))
    assert r.ops() == ["install", "list"]
    assert svc.state()["message"] == s.t("remedy.failed", rc=1)


def test_invalid_specs_and_empty_selections_are_refused(tmp_path):
    r = Runner()
    svc, s, _ = _svc(tmp_path, r)
    for call in (lambda: svc.install(["-r evil.txt"]), lambda: svc.install(["a b"]),
                 lambda: svc.install([]), lambda: svc.upgrade(["--index-url=http://x"]),
                 lambda: svc.uninstall(["-y"]), lambda: svc.install_curated(["not-curated"])):
        with pytest.raises(UserError, match=_msg(s, "pkg.invalid_spec")):
            call()
    for call in (lambda: svc.uninstall([]), lambda: svc.upgrade([" "]),
                 lambda: svc.install_curated([]), svc.install_search_hit):
        with pytest.raises(UserError, match=_msg(s, "pkg.none_selected")):
            call()
    assert r.calls == []


def test_install_curated_and_upgrade_build_pip_commands(tmp_path):
    svc, _s, _ = _svc(tmp_path)
    plan = svc.install_curated(["numpy", "Pandas"])["plan"]
    assert plan["steps"][0]["cmd"] == winproc.cmd_text(
        packages.pip_install_argv(PY, ["numpy", "Pandas"], upgrade=True))
    plan = svc.upgrade(["numpy"])["plan"]
    assert plan["confirm"] == "none" and plan["steps"][0]["cmd"].endswith("--upgrade numpy")


def test_base_and_system_envs_refuse_every_change(tmp_path, monkeypatch):
    monkeypatch.delenv("MAMBA_EXE", raising=False)
    root = tmp_path / "miniconda3"
    (root / "conda-meta").mkdir(parents=True)
    exe = str(root / "Scripts" / "conda.exe")
    base_py = str(root / "python.exe")
    req = tmp_path / "requirements.txt"
    req.write_text("numpy\n", encoding="utf-8")
    r = Runner()
    svc, s, _ = _svc(tmp_path, r, conda_exe=exe)
    _use(s, "conda: base", base_py)
    assert svc.state()["target"]["kind"] == "conda-base"
    changes = (lambda: svc.install(["numpy"]), lambda: svc.install_curated(["numpy"]),
               lambda: svc.upgrade(["numpy"]), lambda: svc.uninstall(["numpy"]),
               lambda: svc.install_requirements(str(req)))
    for call in changes:
        with pytest.raises(UserError, match=_msg(s, "pkg.warn_base")):
            call()
    svc.refresh()                                       # reading is fine
    s.jobs.wait_idle(10)
    assert r.ops() == ["list"]

    plain = tmp_path / "py311"                          # no conda-meta, no pyvenv.cfg
    plain.mkdir()
    _use(s, "custom", str(plain / "python.exe"))
    assert svc.state()["target"]["is_shared"] is True
    with pytest.raises(UserError, match=_msg(s, "pkg.warn_base")):
        svc.install(["numpy"])


def test_pip_into_a_conda_env_carries_a_warning_and_asks(tmp_path, monkeypatch):
    _prefix, py, _exe = _conda_env(tmp_path, monkeypatch, with_exe=False)
    svc, s, _ = _svc(tmp_path)                          # no conda exe: pip fallback
    _use(s, "conda: dev", py)
    assert svc.state()["target"]["backend"] == "pip"
    plan = svc.install(["numpy"])["plan"]
    assert plan["warnings"] == [s.t("pkg.warn_pip_in_conda")] and plan["confirm"] == "yesno"
    assert plan["steps"][0]["cmd"] == winproc.cmd_text(
        packages.pip_install_argv(py, ["numpy"], upgrade=True))
    assert svc.uninstall(["numpy"])["plan"]["warnings"] == []   # as before: only installs warn


def test_force_pip_overrides_conda_and_warns(tmp_path, monkeypatch):
    _prefix, py, exe = _conda_env(tmp_path, monkeypatch)
    svc, s, _ = _svc(tmp_path, conda_exe=exe)
    _use(s, "conda: dev", py)
    assert svc.state()["target"]["backend"] == "conda"
    svc.set_option("force_pip", True)
    assert svc.state()["target"]["backend"] == "pip"
    assert svc.upgrade(["numpy"])["plan"]["warnings"] == [s.t("pkg.warn_pip_in_conda")]


def test_uninstall_needs_a_yes(tmp_path):
    svc, _s, _ = _svc(tmp_path)
    plan = svc.uninstall(["numpy", "pandas"])["plan"]
    assert plan["confirm"] == "yesno" and plan["danger"] is True
    assert "numpy, pandas" in plan["note"]
    assert plan["steps"][0]["cmd"] == winproc.cmd_text(
        packages.pip_uninstall_argv(PY, ["numpy", "pandas"]))


def test_install_requirements_is_pip_asks_and_needs_a_file(tmp_path, monkeypatch):
    _prefix, py, exe = _conda_env(tmp_path, monkeypatch)
    svc, s, _ = _svc(tmp_path, conda_exe=exe)
    _use(s, "conda: dev", py)
    with pytest.raises(UserError, match=_msg(s, "pkg.req_missing")):
        svc.install_requirements(str(tmp_path / "missing.txt"))
    req = tmp_path / "requirements.txt"
    req.write_text("numpy\n", encoding="utf-8")
    plan = svc.install_requirements(str(req))["plan"]
    assert plan["steps"][0]["cmd"] == winproc.cmd_text(packages.pip_install_req_argv(py, str(req)))
    assert plan["confirm"] == "yesno" and plan["warnings"] == [s.t("pkg.warn_pip_in_conda")]


def test_cache_purge_asks_and_does_not_refresh(tmp_path):
    r = Runner()
    svc, s, _ = _svc(tmp_path, r)
    plan = svc.cache_purge()["plan"]
    assert plan["confirm"] == "yesno" and plan["note"] == s.t("pkg.confirm_purge")
    _run(s, {"plan": plan})
    assert r.calls == [packages.pip_cache_purge_argv(PY)]


# ---------------------------------------------------------------- conda preview / apply
def test_conda_dry_run_preview_becomes_a_plan_that_applies(tmp_path, monkeypatch):
    prefix, py, exe = _conda_env(tmp_path, monkeypatch)
    dry = ('{"success": true, "dry_run": true, "actions": {"LINK": '
           '[{"name": "numpy", "version": "2.1"}], "UNLINK": ["numpy-1.26-py311"]}}')
    r = Runner({"preview": (1, dry),                    # a dry run may exit 1: judged by JSON
                "install": (0, '{"success": true, "actions": {}}'),
                "list": (0, '[{"name":"numpy","version":"2.1","channel":"conda-forge"}]')})
    svc, s, events = _svc(tmp_path, r, conda_exe=exe)
    _use(s, "conda: dev", py)
    real = packages.conda_install_argv(exe, ["numpy"], name="dev", prefix=prefix,
                                       channels=("conda-forge",))
    plan = svc.install(["numpy"])["plan"]
    assert plan["confirm"] == "none"
    assert plan["steps"][0]["cmd"] == winproc.cmd_text([*real, "--dry-run"])
    preview_job = _run(s, {"plan": plan})["job"]
    assert r.calls == [[*real, "--dry-run"]]           # only the preview ran
    assert s.jobs.get(preview_job["id"]).state == "done"

    previews = [d for e, d in events if e == "packages.preview"]
    assert len(previews) == 1
    pplan = previews[0]["plan"]
    assert pplan["confirm"] == "yesno" and pplan["warnings"] == []
    assert "numpy-2.1" in pplan["steps"][0]["label"]
    assert "numpy-1.26-py311" in pplan["steps"][1]["label"]
    assert pplan["steps"][-1]["cmd"] == winproc.cmd_text(real)

    _run(s, {"plan": pplan})
    assert r.calls[1:] == [real, packages.conda_list_argv(exe, name="dev", prefix=prefix)]
    st = svc.state()
    assert st["message"] == s.t("remedy.done") and st["rows"][0]["name"] == "numpy"
    with pytest.raises(UserError):
        s.run_plan(pplan["id"])                         # a plan runs once


def test_conda_apply_failure_is_reported_even_with_rc_zero(tmp_path, monkeypatch):
    prefix, py, exe = _conda_env(tmp_path, monkeypatch)
    r = Runner({"remove": (0, '{"success": false, "exception_name": "PackagesNotFoundError"}')})
    svc, s, _ = _svc(tmp_path, r, conda_exe=exe)
    _use(s, "conda: dev", py)
    svc.set_option("dry_run", False)
    plan = svc.uninstall(["numpy"])["plan"]
    real = packages.conda_remove_argv(exe, ["numpy"], name="dev", prefix=prefix)
    assert plan["confirm"] == "yesno" and plan["steps"][0]["cmd"] == winproc.cmd_text(real)
    job = _run(s, {"plan": plan})["job"]
    assert s.jobs.get(job["id"]).state == "failed"
    assert svc.state()["message"] == s.t("pkg.op_failed")
    assert r.ops() == ["remove", "list"]                # still refreshes


def test_conda_upgrade_all_uses_update_all(tmp_path, monkeypatch):
    prefix, py, exe = _conda_env(tmp_path, monkeypatch)
    r = Runner({"outdated": (0, '[{"name": "numpy", "version": "1", "latest_version": "2"}]')})
    svc, s, _ = _svc(tmp_path, r, conda_exe=exe)
    _use(s, "conda: dev", py)
    svc.set_option("dry_run", False)
    svc.outdated()
    s.jobs.wait_idle(10)
    plan = svc.upgrade_outdated()["plan"]
    assert plan["confirm"] == "yesno" and plan["steps"][0]["cmd"] == winproc.cmd_text(
        packages.conda_update_argv(exe, name="dev", prefix=prefix, channels=("conda-forge",),
                                   all=True))


# ---------------------------------------------------------------- cancel / busy
def test_cancel_suppresses_the_chained_refresh(tmp_path):
    r = Runner(block="install")
    svc, s, _ = _svc(tmp_path, r)
    job = s.run_plan(svc.install(["numpy"])["plan"]["id"])["job"]
    assert r.started.wait(10)
    assert s.cancel(job["id"])
    r.release.set()
    assert s.jobs.wait_idle(10)
    assert r.ops() == ["install"]                       # no "list" after a cancel
    assert s.jobs.get(job["id"]).state == "cancelled" and svc.state()["loading"] is False


def test_busy_is_refused_with_a_user_error(tmp_path):
    r = Runner(block="list")
    svc, s, _ = _svc(tmp_path, r)
    svc.refresh()
    assert r.started.wait(10)
    assert svc.state()["loading"] is True
    with pytest.raises(UserError, match=_msg(s, "pkg.doctor_busy")):
        svc.outdated()
    plan = svc.install(["numpy"])["plan"]               # planning is fine while busy
    with pytest.raises(UserError, match=_msg(s, "pkg.doctor_busy")):
        s.run_plan(plan["id"])
    r.release.set()
    assert s.jobs.wait_idle(10)
    assert r.ops() == ["list"]


# ---------------------------------------------------------------- search
PYPI = '{"info": {"name": "httpx", "version": "0.27.0", "summary": "HTTP client"}}'


def test_pypi_search_hit_can_be_installed(tmp_path):
    urls = []
    svc, s, _ = _svc(tmp_path, fetcher=lambda url: (urls.append(url), (True, PYPI))[1])
    job = svc.search("httpx")["job"]
    assert job["exclusive"] is False
    assert s.jobs.wait_idle(10)
    assert urls == [packages.pypi_info_url("httpx")]
    st = svc.state()["search"]
    assert st == {"query": "httpx", "status": "hit", "source": "pypi",
                  "hit": {"name": "httpx", "version": "0.27.0", "summary": "HTTP client"}}
    plan = svc.install_search_hit()["plan"]
    assert plan["steps"][0]["cmd"] == winproc.cmd_text(
        packages.pip_install_argv(PY, ["httpx"], upgrade=True))


def test_pypi_search_miss_and_errors(tmp_path):
    svc, s, _ = _svc(tmp_path, fetcher=lambda url: (False, "HTTP Error 404: Not Found"))
    svc.search("nope")
    s.jobs.wait_idle(10)
    assert svc.state()["search"]["status"] == "miss" and svc.state()["search"]["hit"] is None
    with pytest.raises(UserError, match=_msg(s, "pkg.none_selected")):
        svc.install_search_hit()

    def boom(url):
        raise OSError("offline")

    svc2, s2, _ = _svc(tmp_path / "b", fetcher=boom)
    svc2.search("httpx")
    s2.jobs.wait_idle(10)
    assert svc2.state()["search"]["status"] == "miss"
    with pytest.raises(UserError, match=_msg(s2, "pkg.invalid_spec")):
        svc2.search("../../admin")                      # never goes into the URL


def test_a_network_hit_with_a_flag_like_name_is_not_installed(tmp_path):
    body = '{"info": {"name": "--index-url=http://evil", "version": "1", "summary": ""}}'
    svc, s, _ = _svc(tmp_path, fetcher=lambda url: (True, body))
    svc.search("x")
    s.jobs.wait_idle(10)
    with pytest.raises(UserError, match=_msg(s, "pkg.invalid_spec")):
        svc.install_search_hit()


def test_conda_search_reports_the_newest_version(tmp_path, monkeypatch):
    _prefix, py, exe = _conda_env(tmp_path, monkeypatch)
    hits = '{"numpy": [{"version": "1.26.4", "build": "a"}, {"version": "2.1.0", "build": "b"}]}'
    r = Runner({"search": (0, hits)})
    svc, s, _ = _svc(tmp_path, r, conda_exe=exe)
    _use(s, "conda: dev", py)
    svc.search("numpy")
    s.jobs.wait_idle(10)
    assert r.calls == [packages.conda_search_argv(exe, "numpy", channels=("conda-forge",))]
    st = svc.state()["search"]
    assert st["source"] == "conda" and st["status"] == "hit"
    assert st["hit"]["version"] == "2.1.0"
    r.out["search"] = (1, '{"error": "x", "exception_name": "PackagesNotFoundError"}')
    svc.search("nope")
    s.jobs.wait_idle(10)
    assert svc.state()["search"]["status"] == "miss"


def test_search_web_opens_pypi(tmp_path):
    opened = []
    s = Session(settings=Settings(str(tmp_path / "s.json")),
                build_report=lambda **k: health.HealthReport(), frozen=False, conda_exe=None,
                targets=lambda: [("current", sys.executable)], opener=lambda k, t: opened.append(t),
                env_info=envtype.EnvInfo("venv", "venv", "x", sys.prefix, False))
    svc = PackagesService(s)
    assert svc.search_web("http client") == {"open": "https://pypi.org/search/?q=http+client"}
    assert opened == ["https://pypi.org/search/?q=http+client"]


# ---------------------------------------------------------------- export
def test_export_requirements_drops_the_echo_and_noise(tmp_path):
    freeze = "[notice] A new release of pip\nnumpy==2.1\n\nrequests==2.31\nWARNING: x"
    r = Runner({"freeze": (0, freeze)})
    svc, s, _ = _svc(tmp_path, r)
    out = tmp_path / "requirements.txt"
    svc.export_requirements(str(out))
    assert s.jobs.wait_idle(10)
    assert out.read_text(encoding="utf-8") == "numpy==2.1\nrequests==2.31\n"   # no "$ ..." line
    assert svc.state()["message"] == s.t("pkg.req_saved", path=str(out))


def test_export_requirements_with_nothing_to_write_fails_cleanly(tmp_path):
    svc, s, _ = _svc(tmp_path, Runner({"freeze": (0, "")}))
    out = tmp_path / "requirements.txt"
    job = svc.export_requirements(str(out))["job"]
    s.jobs.wait_idle(10)
    assert not out.exists()
    assert s.jobs.get(job["id"]).state == "failed"
    assert svc.state()["message"] == s.t("pkg.req_empty")


# ---------------------------------------------------------------- frozen / options
def test_frozen_without_a_target_refuses_everything(tmp_path):
    r = Runner()
    svc, s, _ = _svc(tmp_path, r, frozen=True, targets=list)
    s.python = ""                                      # nothing picked
    msg = s.t("pkg.no_target_frozen")
    assert svc.state()["target"] is None
    actions = (svc.refresh, svc.outdated, svc.check, svc.cache_info, svc.cache_purge,
               svc.upgrade_outdated, svc.install_search_hit,
               lambda: svc.details("numpy"), lambda: svc.search("numpy"),
               lambda: svc.export_requirements(str(tmp_path / "r.txt")),
               lambda: svc.install(["numpy"]), lambda: svc.install_curated(["numpy"]),
               lambda: svc.upgrade(["numpy"]), lambda: svc.uninstall(["numpy"]),
               lambda: svc.install_requirements(str(tmp_path / "r.txt")))
    for call in actions:
        with pytest.raises(UserError, match=re.escape(msg)):
            call()
    assert r.calls == []


def test_frozen_never_runs_the_app_itself(tmp_path, monkeypatch):
    r = Runner()
    svc, s, _ = _svc(tmp_path, r, frozen=True)
    monkeypatch.setattr(s, "install_target", lambda: sys.executable)
    for call in (svc.refresh, lambda: svc.install(["numpy"])):   # refused before any plan
        with pytest.raises(UserError, match=_msg(s, "pkg.no_target_frozen")):
            call()
    assert r.calls == []


def test_options_persist_and_drive_conda_commands(tmp_path, monkeypatch):
    prefix, py, exe = _conda_env(tmp_path, monkeypatch)
    svc, s, events = _svc(tmp_path, conda_exe=exe)
    _use(s, "conda: dev", py)
    assert svc.state()["options"] == {"channels": "conda-forge", "force_pip": False,
                                      "dry_run": True}
    svc.set_option("channels", " conda-forge, bioconda ")
    svc.set_option("dry_run", 0)
    assert events[-1][0] == "packages" and events[-1][1]["options"]["dry_run"] is False
    saved = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert saved["pkg.channels"] == "conda-forge, bioconda" and saved["pkg.dry_run"] is False
    assert Settings(str(tmp_path / "s.json")).get("pkg.channels") == "conda-forge, bioconda"
    plan = svc.install(["numpy"])["plan"]
    assert plan["steps"][0]["cmd"] == winproc.cmd_text(packages.conda_install_argv(
        exe, ["numpy"], name="dev", prefix=prefix, channels=("conda-forge", "bioconda")))
    svc.set_option("channels", "")                      # blank falls back to conda-forge
    assert "--channel conda-forge" in svc.install(["numpy"])["plan"]["steps"][0]["cmd"]
    with pytest.raises(ValueError):
        svc.set_option("bogus", 1)


# ---------------------------------------------------------------- no pip in the target
NO_PIP = '[{"name": "numpy", "version": "2.1"}]'


def test_a_target_without_pip_says_so_and_installs_pip_first(tmp_path):
    r = Runner({"list": (0, NO_PIP)})
    svc, s, _ = _svc(tmp_path, r)
    assert svc.state()["pip_missing"] is False        # not listed yet: unknown, no banner
    svc.refresh()
    assert s.jobs.wait_idle(10) and svc.state()["pip_missing"] is True
    with pytest.raises(UserError, match=re.escape(s.t("pkg.no_pip"))):
        svc.outdated()                                 # a pip-only read: a clear message
    plan = svc.install(["requests"])["plan"]
    ensure = packages.ensurepip_argv(PY)
    argv = packages.pip_install_argv(PY, ["requests"], upgrade=True)
    assert [st["cmd"] for st in plan["steps"]] == [winproc.cmd_text(ensure), winproc.cmd_text(argv)]
    r.out["list"] = (0, PIP_LIST)                      # ensurepip worked: pip is listed now
    _run(s, {"plan": plan})
    assert r.calls[1:] == [ensure, argv, packages.dist_list_argv(PY)]
    assert svc.state()["pip_missing"] is False


def test_a_failed_ensurepip_stops_before_the_install(tmp_path):
    r = Runner({"list": (0, NO_PIP), "ensurepip": (1, "No module named ensurepip")})
    svc, s, _ = _svc(tmp_path, r)
    svc.refresh()
    assert s.jobs.wait_idle(10)
    _run(s, svc.install(["requests"]))
    assert r.ops()[1:] == ["ensurepip"]                # never pip install
    assert svc.state()["message"] == s.t("pkg.op_failed")


def test_install_pip_adds_pip_then_lists_again(tmp_path):
    r = Runner({"list": (0, NO_PIP)})
    svc, s, _ = _svc(tmp_path, r)
    svc.refresh()
    assert s.jobs.wait_idle(10)
    plan = svc.install_pip()["plan"]
    assert plan["steps"][0]["label"] == s.t("remedy.ensurepip")
    r.out["list"] = (0, PIP_LIST)
    _run(s, {"plan": plan})
    assert r.ops()[1:] == ["ensurepip", "list"] and svc.state()["pip_missing"] is False


def test_the_listing_script_runs_without_pip_and_matches_pip_list_shape():
    import subprocess
    out = subprocess.run(packages.dist_list_argv(sys.executable), capture_output=True,
                         text=True, timeout=60).stdout
    rows = packages.parse_pip_list(out)
    names = [r["name"].lower() for r in rows]
    assert "pytest" in names and len(names) == len(set(names))
    assert names == sorted(names)


def test_switching_the_target_drops_the_old_list_at_once(tmp_path):
    other = str(tmp_path / "other" / "python.exe")
    svc, s, events = _svc(tmp_path, Runner({"list": (0, PIP_LIST)}),
                          targets=lambda: [("current", PY), ("venv: other", other)])
    svc.refresh()
    assert s.jobs.wait_idle(10) and svc.state()["rows"]
    events.clear()
    s.python = other
    s.changed()                                        # what set_python's rescan announces
    snaps = [d for e, d in events if e == "packages"]
    assert snaps and snaps[-1]["rows"] == [] and snaps[-1]["target"]["python"] == other
