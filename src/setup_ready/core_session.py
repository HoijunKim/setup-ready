"""The app's state and actions, independent of any UI toolkit.

``Session`` owns the scan, the chosen profile/project/interpreter, the self-tests and the fixes.
UIs read ``state()`` (a JSON-safe snapshot, localized), call the action methods, and listen to
events:

- ``state``: the snapshot changed (after a scan, a setting, a job start/end);
- ``job.start`` / ``job.line`` / ``job.done``: background work and its streamed output.

Anything that changes the machine goes through a *plan* first: ``act`` / ``plan_fix_all``
return a plan (steps, exact commands, the confirmation it needs) and ``run_plan`` executes it.
Instant actions (open a page, copy a command) return what the UI should do instead.
"""
from __future__ import annotations

import itertools
import json
import os
import platform
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from . import __version__, envtype, health, i18n, profiles, remedies, selftest, winproc
from .core_jobs import Busy, Job, JobRunner
from .core_settings import Settings
from .gui_model import (
    STATUS_SEV,
    _atomic_write_text,
    remedy_cmd_text,
    row_detail,
    row_hint,
    row_title,
    rows_by_category,
    summary_counts,
    verdict_key,
)
from .health import Status

Listener = Callable[[str, dict], None]


class UserError(Exception):
    """A refused action, with a message already localized for the user."""


@dataclass
class Plan:
    id: str
    title: str
    steps: list[dict]                       # [{label, cmd}]
    confirm: str = "yesno"                  # none | yesno | type
    confirm_word: str = ""                  # what to type when confirm == "type"
    danger: bool = False
    note: str = ""
    warnings: list[str] = field(default_factory=list)
    choices: list[str] = field(default_factory=list)   # pick one before running
    run: Callable[[str | None], Any] | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "steps": self.steps, "confirm": self.confirm,
                "confirm_word": self.confirm_word, "danger": self.danger, "note": self.note,
                "warnings": self.warnings, "choices": self.choices}


def _same_word(typed: str | None, word: str) -> bool:
    """The word typed to confirm a delete. Env folder names ignore case on Windows."""
    typed = (typed or "").strip()
    if sys.platform == "win32":
        return bool(word) and typed.casefold() == word.casefold()
    return bool(word) and typed == word


def _env_folder(python: str) -> str:
    """The environment folder a python executable belongs to (bin/ and Scripts/ skipped)."""
    parent = os.path.dirname(os.path.abspath(python))
    if os.path.basename(parent).lower() in ("bin", "scripts"):
        parent = os.path.dirname(parent)
    return os.path.basename(parent) or python


def _frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


class Session:
    def __init__(self, emit: Listener | None = None, *, settings: Settings | None = None,
                 build_report=None, test_runner=None, opener=None, frozen: bool | None = None,
                 env_info=None, conda_exe: str | bool | None = False, targets=None):
        self._listeners: list[Listener] = [emit] if emit else []
        self.settings = settings or Settings()
        self.jobs = JobRunner(self._emit)
        self._build_report = build_report          # test seam for doctor.build_report
        self._test_runner = test_runner            # test seam: runner(argv, line) -> rc
        self._opener = opener                      # test seam: opener(kind, target)
        self.frozen = _frozen() if frozen is None else frozen
        self.env_info = env_info or envtype.detect_environment()
        self.conda_exe = envtype.find_conda() if conda_exe is False else conda_exe
        self._targets_seam = targets
        self._plan_ids = itertools.count(1)
        self._plans: dict[str, Plan] = {}
        self._lock = threading.RLock()

        self.lang = self.settings.lang
        self.theme = self.settings.get("theme")
        self.project_dir = self.settings.get("project_dir") or ""
        self.profile = profiles.get(self.settings.get("profile"))
        if self.profile is profiles.PROJECT and not os.path.exists(self.project_dir):
            self.profile = profiles.ALL                # the remembered project is gone
        self.targets = self._list_targets()
        saved = self.settings.get("python") or ""
        self.python = saved if any(t["python"] == saved for t in self.targets) else ""
        self.probe = False
        self.report: health.HealthReport | None = None
        self.scan_state = "idle"                       # idle | scanning
        self.scan_failed = ""
        self.last_scan: float | None = None
        self.test_results: dict[str, dict] = {}
        self.services: dict[str, Any] = {}             # packages / envs register here
        self._rescan_pending = False                   # a pick made while a job ran

    # ------------------------------------------------------------------ events
    def subscribe(self, listener: Listener) -> None:
        self._listeners.append(listener)

    def _emit(self, event: str, data: dict) -> None:
        for fn in list(self._listeners):
            try:
                fn(event, data)
            except Exception:
                pass
        if event == "job.done" and self._rescan_pending and not self.jobs.busy():
            try:
                self._start_scan()                     # the pick made while that job ran
            except Busy:
                pass                                   # another job won the slot; it rescans later
        if event in ("job.start", "job.done"):
            self.changed()

    def changed(self) -> None:
        state = self.state()
        for fn in list(self._listeners):
            try:
                fn("state", state)
            except Exception:
                pass

    def t(self, key: str, **fmt) -> str:
        return i18n.tr(key, self.lang, **fmt)

    # ------------------------------------------------------------------ targets
    def _list_targets(self) -> list[dict]:
        pairs = list(self._targets_seam() if self._targets_seam
                     else envtype.list_target_pythons(conda_exe=self.conda_exe))
        seen = {os.path.normcase(os.path.normpath(py)) for _label, py in pairs}
        for py in self.settings.get("custom_pythons"):      # added by path, still there
            if (isinstance(py, str) and os.path.isfile(py)
                    and os.path.normcase(os.path.normpath(py)) not in seen):
                pairs.append((f"custom: {_env_folder(py)}", py))
        return [{"label": label, "python": py, "name": self._target_name(label)}
                for label, py in pairs]

    def add_custom_target(self, path: str) -> None:
        """Add an interpreter by path (remembered across runs) and make it the target."""
        path = os.path.abspath(path or "")
        if not (os.path.isfile(path) and os.path.basename(path).lower().startswith("python")):
            raise UserError(self.t("pkg.bad_python"))
        self.settings.add_custom_python(path)
        self.targets = self._list_targets()
        self.set_python(path)

    def _target_name(self, label: str) -> str:
        return self.t("env.current") if label == "current" else label

    def refresh_targets(self) -> None:
        self.targets = self._list_targets()
        if self.python and not any(t["python"] == self.python for t in self.targets):
            self.python = ""
        self.changed()

    def scan_target(self) -> str | None:
        """The interpreter the scan inspects; None lets the doctor resolve one (never the app)."""
        py = self.python
        if not py or py == sys.executable:
            return None
        return py

    def install_target(self) -> str | None:
        """Where fixes install; None when frozen with nothing picked (pip actions are hidden)."""
        return self.scan_target() or (None if self.frozen else sys.executable)

    # ------------------------------------------------------------------ settings
    def set_lang(self, lang: str) -> None:
        if lang not in i18n.LANGS:
            return
        self.lang = lang
        self.settings.set("lang", lang)
        for t in self.targets:
            t["name"] = self._target_name(t["label"])
        self.changed()

    def set_theme(self, theme: str) -> None:
        if theme in ("auto", "light", "dark"):
            self.theme = theme
            self.settings.set("theme", theme)
            self.changed()

    def set_python(self, python: str) -> None:
        self.python = python or ""
        self.settings.set("python", self.python)
        self.rescan()

    def set_profile(self, profile_id: str, project: str | None = None) -> None:
        profile = profiles.get(profile_id)
        if profile is profiles.PROJECT:
            path = project or self.project_dir
            if not path or not os.path.exists(path):
                raise UserError(self.t("profile.project_missing"))
            self.project_dir = os.path.abspath(path)
            self.settings.update({"project_dir": self.project_dir})
            self.settings.add_recent_project(self.project_dir)
        self.profile = profile
        self.settings.set("profile", profile.id)
        self.rescan()

    def set_probe(self, on: bool) -> None:
        self.probe = bool(on)
        self.rescan()

    # ------------------------------------------------------------------ scan
    def rescan(self) -> Job | None:
        # pending first: a job that ends between a busy check and the flag would never rescan
        self._rescan_pending = True
        try:
            return self._start_scan()                  # clears the flag once the scan starts
        except Busy:                                   # scanned when the running job ends
            self.changed()
            return None

    def _start_scan(self) -> Job:
        """Start the scan job. Called from a job's on_done it joins that exclusive chain, so a
        fix is followed by a fresh report with nothing slipping in between."""
        profile, req = self.profile, (self.project_dir if self.profile is profiles.PROJECT
                                      else None)
        python, probe = self.scan_target(), self.probe

        def scan(job, line):
            build = self._build_report
            if build is None:
                from . import doctor
                build = doctor.build_report
            return build(probe=probe, python=python, profile=profile, requirements=req)

        def done(job):
            self.report, self.scan_failed = job.result, ""
            self.last_scan = time.time()

        def finish(job):
            self.scan_state = "idle"
            if job.state == "failed":
                self.scan_failed = job.error or "scan failed"

        # set before the start: a scan that fails at once runs `finish` before start_call returns
        before = self.scan_state, self._rescan_pending
        self.scan_state, self._rescan_pending = "scanning", False
        try:
            return self.jobs.start_call("scan", scan, title=self.t("status.scanning"),
                                        on_done=done, on_finally=finish)
        except Busy:
            self.scan_state, self._rescan_pending = before
            raise

    # ------------------------------------------------------------------ view
    def state(self) -> dict:
        job = self.jobs.current()
        return {
            "version": __version__, "lang": self.lang, "theme": self.theme,
            "frozen": self.frozen, "probe": self.probe,
            "profile": self.profile.id,
            "profiles": [{"id": p.id, "label": self.t(p.label_key),
                          "kind": ("overview" if p is profiles.ALL else
                                   "project" if p is profiles.PROJECT else "preset")}
                         for p in profiles.PROFILES],
            "project_dir": self.project_dir,
            "project_name": os.path.basename(os.path.normpath(self.project_dir))
            if self.project_dir else "",
            "recent_projects": self.settings.get("recent_projects"),
            "python": self.python, "targets": [dict(t) for t in self.targets],   # a snapshot
            "target_label": self.scan_target() or sys.executable,
            "env": {"manager": self.env_info.manager, "kind": self.env_info.kind,
                    "prefix": getattr(self.env_info, "prefix", "")},
            "scan": {"state": self.scan_state, "failed": self.scan_failed,
                     "last": self.last_scan},
            "report": self.report_view() if self.report is not None else None,
            "tests": self.tests_view(),
            "busy": job is not None, "job": job.to_dict() if job else None,
        }

    def report_view(self) -> dict:
        report = self.report
        assert report is not None
        worst = report.worst()
        word = self.t(verdict_key(report))
        if self.profile is profiles.PROJECT:
            name = os.path.basename(os.path.normpath(self.project_dir))
            word = f"{self.t(self.profile.label_key)} ({name}): {word}"
        elif self.profile is not profiles.ALL:
            word = f"{self.t(self.profile.label_key)}: {word}"
        by_name = {c.name: c for c in report.checks}
        categories, presets = [], []
        for cat, rows in rows_by_category(report).items():
            out = []
            for row in rows:
                check = by_name[row["name"]]
                if row["name"].startswith("profile:"):
                    presets.append(self._preset_card(check))
                out.append({
                    "name": row["name"], "sev": STATUS_SEV[row["status"]],
                    "title": row_title(row, self.lang), "detail": row_detail(row, self.lang),
                    "hint": row_hint(row, self.lang) or "",
                    "remedies": [self._remedy_view(r) for r in self._remedies(check)],
                })
            categories.append({"id": cat, "title": self.t("cat." + cat), "rows": out})
        fix_plan = remedies.fix_all_safe(report, python_exe=self.install_target())
        return {
            "verdict": {"text": word, "sev": {Status.OK: "ready", Status.INFO: "ready",
                                              Status.WARN: "warn", Status.FAIL: "fail"}[worst]},
            "counts": summary_counts(report),
            "categories": categories, "presets": presets,
            "fixall": {"available": bool(health.missing_fix_dists(report)),
                       "steps": len(fix_plan),
                       "needs_target": bool(health.missing_fix_dists(report)) and not fix_plan},
        }

    def _preset_card(self, check) -> dict:
        pid = check.name.split(":", 1)[1]
        args = check.detail_args or {}
        ready = check.status is Status.OK
        total = args.get("n") if ready else args.get("total", 0)
        return {"id": pid, "label": self.t(profiles.get(pid).label_key), "ready": ready,
                "have": total if ready else args.get("have", 0), "total": total or 0,
                "missing": "" if ready else args.get("missing", ""),
                "remedies": [self._remedy_view(r) for r in self._remedies(check)]}

    def _remedies(self, check) -> list[remedies.Remedy]:
        assert self.report is not None
        return remedies.remedies_for(check, self.report, env=self.env_info,
                                     python_exe=self.install_target())

    def _remedy_view(self, rem: remedies.Remedy) -> dict:
        return {"id": rem.id, "kind": rem.kind, "label": self.t(rem.label_key, **rem.fmt),
                "danger": rem.danger, "note": self.t(rem.note_key) if rem.note_key else "",
                "cmd": remedy_cmd_text(rem)}

    def tests_view(self) -> list[dict]:
        if self.report is None:
            return []
        wanted = set(profiles.test_ids(self.profile))
        out = []
        for test in selftest.available_tests(self.report, python_exe=self.install_target()):
            if test.id not in wanted:
                continue
            res = self.test_results.get(test.id)
            out.append({"id": test.id, "label": self.t(test.label_key),
                        "result": res})
        return out

    # ------------------------------------------------------------------ plans
    def _plan(self, plan: Plan) -> dict:
        with self._lock:
            self._plans[plan.id] = plan
        return {"plan": plan.to_dict()}

    def _new_id(self) -> str:
        return f"p{next(self._plan_ids)}"

    def run_plan(self, plan_id: str, typed: str | None = None,
                 choice: str | None = None) -> dict:
        with self._lock:
            plan = self._plans.pop(plan_id, None)
        if plan is None or plan.run is None:
            raise UserError(self.t("plan.expired"))
        if plan.confirm == "type" and not _same_word(typed, plan.confirm_word):
            with self._lock:
                self._plans[plan_id] = plan            # let the user try again
            raise UserError(self.t("pkg.type_to_confirm"))
        if plan.choices and choice not in plan.choices:
            with self._lock:
                self._plans[plan_id] = plan
            raise UserError(self.t("plan.pick_one"))
        try:
            result = plan.run(choice)
        except Busy:
            raise UserError(self.t("pkg.doctor_busy")) from None
        return result if isinstance(result, dict) else {"ok": True}

    # ------------------------------------------------------------------ fixes
    def act(self, check_name: str, remedy_id: str) -> dict:
        """Start a row's fix. Returns {"plan"} to confirm, {"job"} when it started right away,
        or {"open"/"copy"} for an instant action the UI completes."""
        if self.report is None:
            raise UserError(self.t("plan.expired"))
        check = next((c for c in self.report.checks if c.name == check_name), None)
        rem = next((r for r in self._remedies(check) if r.id == remedy_id), None) if check else None
        if rem is None:
            raise UserError(self.t("plan.expired"))
        return self._remedy_action(rem)

    def _remedy_action(self, rem: remedies.Remedy) -> dict:
        if rem.kind in remedies.INSTANT_KINDS:
            return self._instant(rem)
        if rem.kind == remedies.PYTHON_PICK:
            plan = Plan(self._new_id(), self.t("python.pick_title"), steps=[],
                        confirm="none", choices=list(remedies.PYTHON_VERSIONS),
                        note=self.t("python.pick_label"))
            plan.run = lambda choice: self._remedy_action(self._python_remedy(choice))
            return self._plan(plan)
        queue = remedies.with_pip([rem], self.report) if self.report else [rem]
        plan = Plan(self._new_id(), self.t(rem.label_key, **rem.fmt),
                    [self._step(r) for r in queue],
                    confirm="yesno" if rem.danger else "none", danger=rem.danger,
                    note=self.t(rem.note_key) if rem.note_key else "")
        plan.run = lambda _choice: self._run_queue(queue)
        return self._plan(plan)

    def _python_remedy(self, ver: str | None) -> remedies.Remedy:
        minor = int(str(ver).split(".")[1])
        kind, argv, copy = remedies.python_install_command(platform.system(), minor)
        if kind == remedies.COPY:
            return remedies.Remedy(f"py-install-{ver}", remedies.COPY, "remedy.install_python_ver",
                                   danger=True, note_key="remedy.note_manual", copy_text=copy,
                                   fmt={"ver": ver})
        return remedies.Remedy(f"py-install-{ver}", kind, "remedy.install_python_ver",
                               danger=True, argv=argv, fmt={"ver": ver})

    def _instant(self, rem: remedies.Remedy) -> dict:
        if rem.kind == remedies.COPY:
            return {"copy": rem.copy_text or "", "message": self.t("remedy.copied")}
        target = rem.url if rem.kind == remedies.OPEN_URL else rem.settings_uri
        self.open_external(target or "")
        return {"open": target}

    def open_external(self, target: str) -> None:
        if not target:
            return
        if self._opener is not None:
            self._opener("open", target)
        elif sys.platform == "win32" and target.startswith("ms-settings:"):
            os.startfile(target)
        else:
            webbrowser.open(target)

    def _argv(self, rem: remedies.Remedy) -> list[str]:
        argv = [str(a) for a in (rem.argv or [])]
        if rem.kind == remedies.TORCH and argv and "--index-url" not in argv:
            from . import doctor
            url = doctor.torch_index_url()             # host GPU/driver -> wheel index
            if url:
                argv += ["--index-url", url]
        return argv

    def _step(self, rem: remedies.Remedy) -> dict:
        return {"label": self.t(rem.label_key, **rem.fmt),
                "cmd": winproc.cmd_text(self._argv(rem))}

    def plan_fix_all(self) -> dict:
        if self.report is None:
            raise UserError(self.t("remedy.nothing"))
        plan_rems = remedies.fix_all_safe(self.report, python_exe=self.install_target())
        if not plan_rems:
            key = ("remedy.pick_env_first" if health.missing_fix_dists(self.report)
                   else "remedy.nothing")
            raise UserError(self.t(key))
        plan = Plan(self._new_id(), self.t("action.fixall"),
                    [self._step(r) for r in plan_rems], confirm="yesno",
                    note=self.t("fixall.note", n=len(plan_rems)))
        plan.run = lambda _choice: self._run_queue(plan_rems)
        return self._plan(plan)

    def plan_preset(self, preset_id: str) -> dict:
        """Everything a preset card is missing as one plan: the GPU torch build first, then the
        rest with pip (the same order as ``--profile <id> --fix``)."""
        if self.report is None:
            raise UserError(self.t("plan.expired"))
        check = next((c for c in self.report.checks if c.name == f"profile:{preset_id}"), None)
        queue = ([r for r in self._remedies(check) if r.kind in (remedies.TORCH, remedies.PIP)]
                 if check else [])
        queue = remedies.with_pip(queue, self.report)
        if not queue:
            raise UserError(self.t("remedy.nothing"))
        plan = Plan(self._new_id(), self.t("preset.setup", name=self.t(profiles.get(preset_id)
                                                                      .label_key)),
                    [self._step(r) for r in queue], confirm="yesno",
                    note=self.t("fixall.note", n=len(queue)))
        plan.run = lambda _choice: self._run_queue(queue)
        return self._plan(plan)

    def _run_queue(self, queue: list[remedies.Remedy]) -> dict:
        """Run fixes one after another (torch first); stop at the first failure; rescan."""
        if self.frozen and any(self._argv(r)[:1] == [sys.executable] for r in queue):
            raise UserError(self.t("pkg.no_target_frozen"))
        steps = list(queue)

        def start(i: int) -> Job:
            rem = steps[i]

            def done(job: Job) -> None:
                if job.rc == 0 and i + 1 < len(steps):
                    start(i + 1)                       # next fix, same exclusive chain
                else:
                    self._start_scan()                 # finished or failed: show the result

            return self.jobs.start_argv(f"fix:{rem.kind}", self._argv(rem),
                                        title=self.t(rem.label_key, **rem.fmt), on_done=done,
                                        runner=self._test_runner)

        job = start(0)
        return {"job": job.to_dict()}

    # ------------------------------------------------------------------ self-tests
    def run_tests(self, ids: list[str] | None = None) -> dict:
        if self.report is None:
            raise UserError(self.t("remedy.nothing"))
        tests = [t for t in selftest.available_tests(self.report, python_exe=self.install_target())
                 if t.id in set(profiles.test_ids(self.profile))
                 and (ids is None or t.id in ids)]
        if not tests:
            raise UserError(self.t("remedy.nothing"))

        def start(i: int) -> Job:
            test = tests[i]

            def done(job: Job) -> None:
                ok, detail = selftest.parse_result(job.text)
                self.test_results[test.id] = {"ok": ok, "detail": detail}
                if i + 1 < len(tests):
                    start(i + 1)

            return self.jobs.start_argv(f"test:{test.id}", list(test.argv),
                                        title=self.t(test.label_key), on_done=done,
                                        runner=self._test_runner)

        try:
            job = start(0)
        except Busy:
            raise UserError(self.t("pkg.doctor_busy")) from None
        return {"job": job.to_dict()}

    # ------------------------------------------------------------------ misc
    def export_report(self, path: str) -> str:
        if self.report is None:
            raise UserError(self.t("remedy.nothing"))
        _atomic_write_text(path, json.dumps(health.to_dict(self.report), indent=2,
                                            ensure_ascii=True))
        return self.t("export.done", path=path)

    def cancel(self, job_id: int | None = None) -> bool:
        return self.jobs.cancel(job_id)

    def job_log(self, job_id: int) -> list[str]:
        job = self.jobs.get(job_id)
        return list(job.lines) if job else []

    def strings(self) -> dict[str, str]:
        """Every UI string in the current language (the web UI formats placeholders itself)."""
        return {k: (v.get(self.lang) or v.get("en") or k) for k, v in i18n.STRINGS.items()}

    def shutdown(self) -> None:
        self.jobs.shutdown()
