"""core_session.Session: scans, targets, plans and fixes, with the doctor and every subprocess
replaced by seams (build_report, test_runner, opener)."""
import json
import os
import re
import sys
import threading

import pytest

from setup_ready import core_session, envtype, remedies
from setup_ready.core_session import Session, UserError
from setup_ready.core_settings import Settings
from setup_ready.health import Check, HealthReport, Status

PIP_ROW = Check("dep:vision:pyserial", "dependencies", Status.WARN, fix_dists=("pyserial",))
NO_PIP = Check("pip", "system", Status.WARN, detail_key="detail.pip_missing")
LLM = Check("profile:llm", "dependencies", Status.INFO, fix_dists=("llama-cpp-python",),
            detail_args={"have": 0, "total": 1, "missing": "llama-cpp-python"})


class Runner:
    def __init__(self, rc=0):
        self.rc, self.calls = rc, []

    def __call__(self, cmd, line):
        self.calls.append(list(cmd))
        line("$ " + " ".join(cmd))
        return self.rc(cmd) if callable(self.rc) else self.rc


def _session(tmp_path, checks=(), *, frozen=False, runner=None, report=None, targets=None,
             opener=None, settings=None):
    events = []
    build = report or (lambda **k: HealthReport(list(checks)))
    s = Session(lambda e, d: events.append((e, d)),
                settings=settings or Settings(str(tmp_path / "s.json")), build_report=build,
                test_runner=runner or Runner(), opener=opener, frozen=frozen, conda_exe=None,
                targets=targets or (lambda: [("current", sys.executable)]),
                env_info=envtype.EnvInfo("venv", "venv", "x", sys.prefix, False))
    return s, events


def _scanned(tmp_path, checks=(), **kw):
    s, events = _session(tmp_path, checks, **kw)
    s.rescan()
    assert s.jobs.wait_idle(10) and s.report is not None
    return s, events


# ---------------------------------------------------------------- helpers
@pytest.mark.parametrize("platform, typed, word, ok", [
    ("win32", "ML-Env", "ml-env", True), ("win32", " ml-env ", "ml-env", True),
    ("linux", "ML-Env", "ml-env", False), ("linux", "ml-env", "ml-env", True),
    ("win32", "", "", False), ("linux", None, "x", False)])
def test_same_word_ignores_case_only_on_windows(monkeypatch, platform, typed, word, ok):
    monkeypatch.setattr(core_session.sys, "platform", platform)
    assert core_session._same_word(typed, word) is ok


def test_env_folder_skips_bin_and_scripts():
    assert core_session._env_folder(os.path.join("x", "envs", "ml", "Scripts", "python.exe")) == "ml"
    assert core_session._env_folder(os.path.join("x", "venv", "bin", "python")) == "venv"
    assert core_session._env_folder(os.path.join("x", "py312", "python.exe")) == "py312"


# ---------------------------------------------------------------- state and scans
def test_state_is_a_json_safe_snapshot(tmp_path):
    s, _ = _scanned(tmp_path, [PIP_ROW])
    st = s.state()
    json.dumps(st)
    assert st["report"]["verdict"]["sev"] == "warn" and st["busy"] is False
    st["targets"][0]["name"] = "changed"                # the snapshot is a copy
    assert s.targets[0]["name"] != "changed"


def test_a_pick_made_during_a_job_scans_when_it_ends(tmp_path):
    gate = threading.Event()
    s, _ = _session(tmp_path)
    s.jobs.start_call("hold", lambda job, line: gate.wait(10), title="hold")
    assert s.rescan() is None and s._rescan_pending   # busy: remembered, not dropped
    assert s.report is None
    gate.set()
    assert s.jobs.wait_idle(10)
    assert s.jobs.wait_idle(10) and s.report is not None and not s._rescan_pending


def test_a_failed_scan_is_reported(tmp_path):
    def broken(**k):
        raise RuntimeError("probe crashed")
    s, _ = _session(tmp_path, report=broken)
    s.rescan()
    assert s.jobs.wait_idle(10)
    assert s.scan_state == "idle" and "probe crashed" in s.scan_failed and s.report is None


def test_report_view_names_the_preset_and_counts_fixes(tmp_path):
    s, _ = _scanned(tmp_path, [PIP_ROW, LLM])
    s.profile = core_session.profiles.get("llm")
    view = s.report_view()
    assert view["verdict"]["text"].startswith(s.t(s.profile.label_key) + ": ")
    assert view["fixall"] == {"available": True, "steps": 1, "needs_target": False}
    assert [p["id"] for p in view["presets"]] == ["llm"]


def test_settings_ignore_unknown_values(tmp_path):
    s, _ = _session(tmp_path)
    s.set_lang("xx")
    s.set_theme("neon")
    assert s.lang in ("en", "ko") and s.theme in ("auto", "light", "dark")
    s.set_lang("ko")
    assert s.strings()["action.rescan"] == s.t("action.rescan") and s.settings.get("lang") == "ko"


# ---------------------------------------------------------------- targets
def test_an_added_interpreter_is_remembered_and_selected(tmp_path):
    env = tmp_path / "myenv" / "Scripts"
    env.mkdir(parents=True)
    py = env / "python.exe"
    py.write_bytes(b"")
    s, _ = _session(tmp_path)
    with pytest.raises(UserError):
        s.add_custom_target(str(tmp_path / "notes.txt"))
    s.add_custom_target(str(py))
    assert s.python == str(py) and {"label": "custom: myenv", "python": str(py),
                                    "name": "custom: myenv"} in s.targets
    s.jobs.wait_idle(10)
    again, _ = _session(tmp_path, settings=Settings(str(tmp_path / "s.json")))
    assert any(t["python"] == str(py) for t in again.targets)
    py.unlink()                                        # gone: no longer offered
    again.refresh_targets()
    assert not any(t["python"] == str(py) for t in again.targets) and again.python == ""


def test_a_project_must_exist(tmp_path):
    s, _ = _session(tmp_path)
    with pytest.raises(UserError, match=re.escape(s.t("profile.project_missing"))):
        s.set_profile("project", str(tmp_path / "nope"))
    s.set_profile("project", str(tmp_path))
    assert s.profile.id == "project" and s.settings.get("recent_projects")[0] == str(tmp_path)


# ---------------------------------------------------------------- plans
def test_a_row_fix_without_pip_installs_pip_first(tmp_path):
    r = Runner()
    s, _ = _scanned(tmp_path, [NO_PIP, PIP_ROW], runner=r)
    plan = s.act(PIP_ROW.name, f"pip:{PIP_ROW.name}:pyserial")["plan"]
    assert len(plan["steps"]) == 2 and "ensurepip" in plan["steps"][0]["cmd"]
    s.run_plan(plan["id"])
    assert s.jobs.wait_idle(10) and s.jobs.wait_idle(10)
    assert [c[1:3] for c in r.calls] == [["-m", "ensurepip"], ["-m", "pip"]]


def test_a_failed_step_stops_the_queue_and_rescans(tmp_path):
    r = Runner(rc=lambda cmd: 1 if "ensurepip" in cmd else 0)
    scans = []
    s, _ = _session(tmp_path, runner=r,
                    report=lambda **k: scans.append(1) or HealthReport([NO_PIP, PIP_ROW]))
    s.rescan()
    assert s.jobs.wait_idle(10)
    s.run_plan(s.plan_fix_all()["plan"]["id"])
    assert s.jobs.wait_idle(10) and s.jobs.wait_idle(10)
    assert [c[1:3] for c in r.calls] == [["-m", "ensurepip"]] and len(scans) == 2


def test_act_refuses_a_stale_row_and_runs_instant_actions(tmp_path):
    opened = []
    cam = Check("camera_privacy", "devices", Status.WARN)
    s, _ = _scanned(tmp_path, [cam], opener=lambda kind, target: opened.append(target))
    with pytest.raises(UserError, match=re.escape(s.t("plan.expired"))):
        s.act("nope", "x")
    if any(r.id == "camset" for r in s._remedies(cam)):  # Windows only
        assert s.act("camera_privacy", "camset") == {"open": "ms-settings:privacy-webcam"}
        assert opened == ["ms-settings:privacy-webcam"]


def test_run_plan_checks_confirmation_and_choice_before_running(tmp_path):
    s, _ = _session(tmp_path)
    ran = []
    typed = core_session.Plan(s._new_id(), "t", [], confirm="type", confirm_word="env")
    typed.run = lambda choice: ran.append(("typed", choice))
    s._plan(typed)
    with pytest.raises(UserError, match=re.escape(s.t("pkg.type_to_confirm"))):
        s.run_plan(typed.id, typed="nope")
    assert s.run_plan(typed.id, typed="env") == {"ok": True}       # kept for a retry
    pick = core_session.Plan(s._new_id(), "t", [], confirm="none", choices=["3.11", "3.12"])
    pick.run = lambda choice: ran.append(("pick", choice))
    s._plan(pick)
    with pytest.raises(UserError, match=re.escape(s.t("plan.pick_one"))):
        s.run_plan(pick.id)
    s.run_plan(pick.id, choice="3.12")
    assert ran == [("typed", None), ("pick", "3.12")]
    with pytest.raises(UserError, match=re.escape(s.t("plan.expired"))):
        s.run_plan(pick.id, choice="3.12")                         # a plan runs once


def test_run_plan_maps_a_busy_runner(tmp_path):
    s, _ = _session(tmp_path)
    plan = core_session.Plan(s._new_id(), "t", [], confirm="none")

    def busy(_choice):
        raise core_session.Busy("job")
    plan.run = busy
    s._plan(plan)
    with pytest.raises(UserError, match=re.escape(s.t("pkg.doctor_busy"))):
        s.run_plan(plan.id)


def test_fix_all_and_presets_explain_why_nothing_runs(tmp_path, monkeypatch):
    s, _ = _session(tmp_path)
    with pytest.raises(UserError, match=re.escape(s.t("remedy.nothing"))):
        s.plan_fix_all()                                # no report yet
    s, _ = _scanned(tmp_path, [Check("ok", "dependencies", Status.OK)])
    with pytest.raises(UserError, match=re.escape(s.t("remedy.nothing"))):
        s.plan_fix_all()
    with pytest.raises(UserError, match=re.escape(s.t("remedy.nothing"))):
        s.plan_preset("llm")                            # no such card in this report
    monkeypatch.setattr(sys, "frozen", True, raising=False)   # remedies see the frozen app too
    frozen, _ = _scanned(tmp_path, [PIP_ROW], frozen=True)
    with pytest.raises(UserError, match=re.escape(frozen.t("remedy.pick_env_first"))):
        frozen.plan_fix_all()                           # the app itself is not a pip target


def test_a_preset_plan_installs_what_its_card_misses(tmp_path):
    r = Runner()
    s, _ = _scanned(tmp_path, [LLM], runner=r)
    plan = s.plan_preset("llm")["plan"]
    assert plan["confirm"] == "yesno" and "llama-cpp-python" in plan["steps"][0]["cmd"]
    s.run_plan(plan["id"])
    assert s.jobs.wait_idle(10) and s.jobs.wait_idle(10)
    assert r.calls[0][-1] == "llama-cpp-python"


def test_a_frozen_app_never_runs_pip_in_itself(tmp_path):
    s, _ = _scanned(tmp_path, [PIP_ROW], frozen=True)
    rem = remedies.Remedy("x", remedies.PIP, "remedy.fixall", argv=[sys.executable, "-m", "pip"])
    with pytest.raises(UserError, match=re.escape(s.t("pkg.no_target_frozen"))):
        s._run_queue([rem])


# ---------------------------------------------------------------- misc
def test_export_report_writes_json(tmp_path):
    s, _ = _session(tmp_path)
    with pytest.raises(UserError):
        s.export_report(str(tmp_path / "r.json"))
    s.rescan()
    assert s.jobs.wait_idle(10)
    assert s.export_report(str(tmp_path / "r.json")) == s.t("export.done", path=str(tmp_path / "r.json"))
    assert "checks" in json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
