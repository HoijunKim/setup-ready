"""The Packages view without a UI toolkit: list, search, install, upgrade and uninstall packages
in the session's install target with pip or conda.

Read-only actions start a job and return ``{"job"}``. Anything that changes the target returns a
plan first (the exact command, the refusals and warnings, the confirmation it needs); running it
starts the job chain, and every change ends with a fresh package list. For conda with the dry-run
option on, the plan runs the ``--dry-run`` preview; its outcome arrives as a second plan on the
``packages.preview`` event, and running that one applies the change.

Every change to ``state()`` is announced as a ``packages`` event.
"""
from __future__ import annotations

import os
import sys
from typing import Any

from . import envtype, packages, winproc
from .core_jobs import Busy, Job
from .core_session import Plan, UserError
from .gui_model import _atomic_write_text

_CURATED_NAMES = {name.lower() for name, _desc in packages.CURATED}


def _urllib_fetch(url: str) -> tuple[bool, str]:
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=8) as r:
            return True, r.read().decode("utf-8", "replace")
    except Exception as e:                       # offline, 404, timeout: reported as a miss
        return False, str(e)


def _without_echo(text: str) -> str:
    """Job output minus the runner's ``$ <cmd>`` echo line."""
    return "\n".join(ln for ln in text.splitlines() if not ln.startswith("$ "))


def _outdated_map(text: str) -> dict[str, str]:
    """{name.lower(): newest} from ``pip list --outdated --format=json``. pip puts the INSTALLED
    version in "version" and the newest one in "latest_version"."""
    data = packages._last_json(_without_echo(text))
    if not isinstance(data, list):
        return {}
    return {str(d["name"]).lower(): str(d.get("latest_version") or d.get("version", ""))
            for d in data if isinstance(d, dict) and "name" in d}


def _split_list(raw: str) -> list[str]:
    return [p.strip() for p in (raw or "").split(",") if p.strip()]


class PackagesService:
    def __init__(self, session, *, runner=None, fetcher=None):
        self.s = session
        self._runner = runner                    # test seam: runner(argv, emit_line) -> rc
        self._fetch = fetcher or _urllib_fetch   # test seam: fetcher(url) -> (ok, text)
        self._last_argv: list[str] | None = None
        self._search_seq = 0
        self._py: str | None = None
        self._reset()
        session.services["packages"] = self
        session.subscribe(self._on_event)

    # ------------------------------------------------------------------ target
    def _reset(self) -> None:
        """Forget what belongs to the previous environment (rows, outdated, details, search)."""
        self._rows: list[dict] = []
        self._outdated: dict[str, str] = {}
        self._mixed = False
        self._pip: bool | None = None                # pip in the target (None: not listed yet)
        self._details: dict | str | None = None
        self._message = ""
        self._search: dict[str, Any] = {"query": "", "status": "idle", "hit": None, "source": "pypi"}

    def _resolve(self) -> envtype.TargetEnv | None:
        py = self.s.install_target()
        if py != self._py:                       # another environment: its list is not this one
            self._py = py
            self._reset()
        if not py:
            return None
        label = next((t["label"] for t in self.s.targets if t["python"] == py), "custom")
        return envtype.classify_target(label, py, conda_exe=self.s.conda_exe)

    def _target(self) -> envtype.TargetEnv:
        t = self._resolve()
        # a frozen build's sys.executable is the app itself, never an interpreter to install into
        if t is None or (self.s.frozen and os.path.normcase(t.python_exe)
                         == os.path.normcase(sys.executable)):
            raise UserError(self.s.t("pkg.no_target_frozen"))
        return t

    def _backend(self, t: envtype.TargetEnv) -> str:
        if self.s.settings.get("pkg.force_pip"):
            return "pip"
        if t.backend != "pip" and t.conda_exe is None:   # conda kind but no exe: pip fallback
            return "pip"
        return t.backend

    def _conda(self, t: envtype.TargetEnv) -> bool:
        return self._backend(t) != "pip"

    def _channels(self) -> tuple[str, ...]:
        return tuple(_split_list(str(self.s.settings.get("pkg.channels") or ""))) or ("conda-forge",)

    def _guard(self, t: envtype.TargetEnv) -> None:
        """A change to a base/shared env (conda base, system Python) can break the env itself."""
        if t.is_base or t.is_shared:
            raise UserError(self.s.t("pkg.warn_base"))

    def _names(self, names, conda: bool) -> list[str]:
        out = [str(n).strip() for n in names or () if str(n).strip()]
        if not out:
            raise UserError(self.s.t("pkg.none_selected"))
        valid = packages.valid_conda_spec if conda else packages.valid_spec
        if not all(valid(n) for n in out):           # names reach argv: never a flag
            raise UserError(self.s.t("pkg.invalid_spec"))
        return out

    # ------------------------------------------------------------------ view
    def state(self) -> dict:
        t = self._resolve()
        cur = self.s.jobs.current()
        have = packages.installed_versions(self._rows)
        return {
            "target": None if t is None else {
                "python": t.python_exe, "label": t.label, "kind": t.kind,
                "backend": self._backend(t), "is_shared": t.is_shared, "conda": t.conda_exe},
            "rows": [{"name": r["name"], "version": r["version"],
                      "latest": self._outdated.get(r["name"].lower(), ""),
                      "outdated": bool(self._outdated.get(r["name"].lower()))}
                     for r in self._rows],
            "curated": [{"key": key, "title": self.s.t(key),
                         "items": [{"name": n, "desc": d, "installed": have.get(n.lower(), "")}
                                   for n, d in items]}
                        for key, items in packages.CURATED_CATEGORIES],
            "search": dict(self._search),
            "details": self._details,
            "options": self._options(),
            "loading": bool(cur is not None and cur.kind.startswith("pkg:")),
            "mixed_env": self._mixed,
            "pip_missing": self._pip is False,
            "message": self._message,
        }

    def _options(self) -> dict:
        get = self.s.settings.get
        return {"channels": str(get("pkg.channels") or ""), "force_pip": bool(get("pkg.force_pip")),
                "dry_run": bool(get("pkg.dry_run"))}

    def _changed(self) -> None:
        self.s._emit("packages", self.state())

    def _on_event(self, event: str, data: dict) -> None:
        # job.done comes after on_done and after the exclusive slot is released (or handed to the
        # chained refresh), so the snapshot then shows both the result and the right "loading".
        if event in ("job.start", "job.done") and str(data.get("kind", "")).startswith("pkg:"):
            self._changed()
        elif event == "state" and self.s.install_target() != self._py:
            self._changed()                          # another target: the old list is gone

    def set_option(self, name: str, value) -> dict:
        if name == "channels":
            value = str(value or "").strip()
        elif name in ("force_pip", "dry_run"):
            value = bool(value)
        else:
            raise ValueError(f"unknown packages option: {name}")
        self.s.settings.set("pkg." + name, value)
        if name == "force_pip":                      # the search source follows the backend
            self._search = {**self._search, "status": "idle", "hit": None}
        self._changed()
        return self._options()

    def copy_last_command(self) -> str:
        return winproc.cmd_text(self._last_argv) if self._last_argv else ""

    def search_web(self, query: str) -> dict:
        url = packages.pypi_search_url(query)
        self.s.open_external(url)
        return {"open": url}

    # ------------------------------------------------------------------ jobs
    def _start(self, kind: str, argv, title: str, on_done=None, *, on_finally=None,
               remember: bool = True) -> Job:
        argv = [str(a) for a in argv]
        # sys.executable of a frozen build is the app itself: [<app>.exe, -m, pip] relaunches it
        if self.s.frozen and argv[:1] == [sys.executable]:
            raise UserError(self.s.t("pkg.no_target_frozen"))
        if self._pip is False and argv[1:3] == ["-m", "pip"]:
            raise UserError(self.s.t("pkg.no_pip"))  # say so instead of "No module named pip"
        try:
            job = self.s.jobs.start_argv("pkg:" + kind, argv, title=title, on_done=on_done,
                                         on_finally=on_finally, runner=self._runner)
        except Busy:
            raise UserError(self.s.t("pkg.doctor_busy")) from None
        if remember:                                 # the chained refresh is not "the command"
            self._last_argv = argv
        return job

    def _job(self, kind: str, argv, title: str, on_done=None) -> dict:
        return {"job": self._start(kind, argv, title, on_done).to_dict()}

    def _fail(self, job: Job, msg: str) -> None:
        job.state, job.error, self._message = "failed", msg, msg

    # ------------------------------------------------------------------ read-only
    def refresh(self) -> dict:
        return {"job": self._list_job(self._target()).to_dict()}

    def _list_job(self, t: envtype.TargetEnv, *, remember: bool = True) -> Job:
        conda = self._conda(t)
        argv = (packages.conda_list_argv(t.conda_exe, name=t.name, prefix=t.prefix) if conda
                else packages.dist_list_argv(t.python_exe))

        def done(job: Job) -> None:
            if t.python_exe != self._py:
                return
            if conda:
                rows = packages.parse_conda_list(job.text)
                self._mixed = packages.has_pip_packages(rows)
                self._rows = packages.conda_list_to_pip_rows(rows)
            else:
                self._rows, self._mixed = packages.parse_pip_list(job.text), False
            if job.rc == 0:
                self._pip = "pip" in packages.installed_versions(self._rows)
            have = packages.installed_versions(self._rows)
            self._outdated = {k: v for k, v in self._outdated.items()   # upgraded or removed
                              if have.get(k) not in (None, v)}

        return self._start("list", argv, self.s.t("pkg.refresh"), done, remember=remember)

    def outdated(self) -> dict:
        t = self._target()

        def done(job: Job) -> None:
            if t.python_exe != self._py:
                return
            self._outdated = _outdated_map(job.text)
            self._message = (self.s.t("pkg.no_outdated")
                             if job.rc == 0 and not self._outdated else "")

        return self._job("outdated", packages.pip_outdated_argv(t.python_exe),
                         self.s.t("pkg.outdated"), done)

    def details(self, name: str) -> dict:
        t = self._target()
        name = self._names([name], conda=False)[0]

        def done(job: Job) -> None:
            if t.python_exe != self._py:
                return
            text = _without_echo(job.text)
            show = packages.parse_pip_show(text)
            if not show.get("name"):
                self._details = text.strip()         # "not found" and friends, shown as is
                return
            self._details = {
                "name": show["name"], "version": show.get("version", ""),
                "summary": show.get("summary", ""), "requires": packages.show_requires(show),
                "required_by": _split_list(show.get("required-by", "")),
                "location": show.get("location", ""), "home_page": show.get("home-page", "")}

        return self._job("show", packages.pip_show_argv(t.python_exe, name),
                         self.s.t("pkg.details"), done)

    def check(self) -> dict:
        t = self._target()
        return self._job("check", packages.pip_check_argv(t.python_exe), self.s.t("pkg.check"))

    def cache_info(self) -> dict:
        t = self._target()
        argv = (packages.conda_clean_argv(t.conda_exe, dry_run=True) if self._conda(t)
                else packages.pip_cache_info_argv(t.python_exe))
        return self._job("cache", argv, self.s.t("pkg.cache_info"))

    def search(self, query: str) -> dict:
        t = self._target()
        q = (query or "").strip()
        conda = self._conda(t)
        if not (packages.valid_conda_spec(q) if conda else packages.valid_spec(q)):
            raise UserError(self.s.t("pkg.invalid_spec"))   # q goes into a URL path / argv
        self._search_seq += 1
        seq = self._search_seq
        self._search = {"query": q, "status": "pending", "hit": None,
                        "source": "conda" if conda else "pypi"}

        def settle(job: Job, hit: dict | None) -> None:
            if seq != self._search_seq:              # a newer search owns the result
                return
            status = "idle" if job.cancelled else ("hit" if hit else "miss")
            self._search = {**self._search, "status": status, "hit": None if job.cancelled else hit}

        title = self.s.t("pkg.search_btn")
        if conda:
            def conda_done(job: Job) -> None:
                hits = packages.parse_conda_search(job.text)
                name = next(iter(hits), None)
                recs = hits.get(name) or []
                # conda search lists versions oldest first: the newest is the last record
                settle(job, {"name": name, "version": recs[-1]["version"] if recs else "?",
                             "summary": ""} if name else None)
            try:
                job = self._start("search", packages.conda_search_argv(
                    t.conda_exe, q, channels=self._channels()), title, on_finally=conda_done)
            except UserError:                        # busy: nothing is pending
                self._search = {**self._search, "status": "idle"}
                raise
            return {"job": job.to_dict()}

        url = packages.pypi_info_url(q)

        def fetch(job: Job, line) -> dict | None:
            line("$ GET " + url)
            try:
                ok, text = self._fetch(url)
            except Exception as e:
                ok, text = False, str(e)
            info = packages.parse_pypi_info(text) if ok else None
            if not (info and info["name"]):
                line(text.strip()[:300] if not ok else self.s.t("pkg.search_miss", q=q))
                return None
            return {k: info[k] for k in ("name", "version", "summary")}

        job = self.s.jobs.start_call("pkg:search", fetch, title=title, exclusive=False,
                                     on_finally=lambda j: settle(j, j.result))
        return {"job": job.to_dict()}

    def export_requirements(self, path: str) -> dict:
        t = self._target()
        if not path:
            raise UserError(self.s.t("pkg.none_selected"))

        def done(job: Job) -> None:
            if job.rc != 0:                          # never write a partial freeze
                return self._fail(job, self.s.t("pkg.op_failed"))
            body = packages.extract_freeze_body(job.text)   # drop the "$ cmd" echo and banners
            if not body:
                return self._fail(job, self.s.t("pkg.req_empty"))
            try:
                _atomic_write_text(path, body)
            except OSError as e:
                return self._fail(job, f"error: {e}")
            msg = self.s.t("pkg.req_saved", path=path)
            if packages.freeze_has_unportable_lines(body):
                msg += " " + self.s.t("pkg.freeze_warn")
            self._message = msg

        return self._job("freeze", packages.pip_freeze_argv(t.python_exe),
                         self.s.t("pkg.export_req"), done)

    # ------------------------------------------------------------------ changes (plans)
    def _plan(self, title: str, steps: list[dict], run, *, confirm: str = "none",
              warnings=(), note: str = "", danger: bool = False) -> dict:
        warnings = list(warnings)
        plan = Plan(self.s._new_id(), title, steps,
                    confirm="yesno" if warnings and confirm == "none" else confirm,
                    danger=danger, note=note, warnings=warnings)
        plan.run = lambda _choice: run()
        return self.s._plan(plan)

    def _then_refresh(self, t: envtype.TargetEnv):
        def done(job: Job) -> None:
            self._message = (self.s.t("remedy.done") if job.rc == 0
                             else self.s.t("remedy.failed", rc=job.rc))
            self._list_job(t, remember=False)        # same exclusive chain
        return done

    def _pip_plan(self, t: envtype.TargetEnv, title: str, argv, *, warn: bool = True,
                  **kw) -> dict:
        # pip does not know conda's package DB: it can clobber conda-managed files
        warnings = [self.s.t("pkg.warn_pip_in_conda")] if warn and t.kind.startswith("conda") else []
        steps = [{"label": title, "cmd": winproc.cmd_text(argv)}]
        if self._pip is False:                       # no pip yet: add it first, then go on
            return self._plan(title, [self._ensurepip_step(t), *steps],
                              lambda: self._ensurepip(t, then=lambda: self._start(
                                  "change", argv, title, self._then_refresh(t))),
                              warnings=warnings, **kw)
        return self._plan(title, steps,
                          lambda: self._job("change", argv, title, self._then_refresh(t)),
                          warnings=warnings, **kw)

    def _ensurepip_step(self, t: envtype.TargetEnv) -> dict:
        return {"label": self.s.t("remedy.ensurepip"),
                "cmd": winproc.cmd_text(packages.ensurepip_argv(t.python_exe))}

    def _ensurepip(self, t: envtype.TargetEnv, then) -> dict:
        def done(job: Job) -> None:
            if job.rc == 0:
                self._pip = None                     # the refresh after `then` confirms it
                then()                               # same exclusive chain
            else:
                self._fail(job, self.s.t("pkg.op_failed"))
        return self._job("ensurepip", packages.ensurepip_argv(t.python_exe),
                         self.s.t("remedy.ensurepip"), done)

    def install_pip(self) -> dict:
        """Add pip to a target that has none (stdlib ensurepip), then list it again."""
        t = self._target()
        self._guard(t)
        title = self.s.t("remedy.ensurepip")
        return self._plan(title, [self._ensurepip_step(t)],
                          lambda: self._ensurepip(t, then=lambda: self._list_job(t, remember=False)))

    def _conda_plan(self, t: envtype.TargetEnv, title: str, argv, **kw) -> dict:
        if not self.s.settings.get("pkg.dry_run"):
            return self._plan(title, [{"label": title, "cmd": winproc.cmd_text(argv)}],
                              lambda: self._apply(t, title, argv), **kw)
        preview = argv if "--dry-run" in argv else [*argv, "--dry-run"]
        return self._plan(title, [{"label": self.s.t("pkg.dry_run"),
                                   "cmd": winproc.cmd_text(preview)}],
                          lambda: self._job("preview", preview, self.s.t("pkg.solving"),
                                            self._on_preview(t, title, argv)), **kw)

    def _on_preview(self, t: envtype.TargetEnv, title: str, argv):
        def done(job: Job) -> None:
            result = packages.parse_conda_result(job.text)
            ok = packages.conda_result_ok(result)
            job.state = "done" if ok else "failed"   # conda's rc lies (a dry run can exit 1)
            links, unlinks = packages.parse_conda_dry_run(result)
            plan = Plan(self.s._new_id(), self.s.t("pkg.preview_plan"), [
                {"label": self.s.t("pkg.preview_install", items=", ".join(links) or "-"), "cmd": ""},
                {"label": self.s.t("pkg.preview_remove", items=", ".join(unlinks) or "-"), "cmd": ""},
                {"label": title, "cmd": winproc.cmd_text(argv)},
            ], confirm="yesno", warnings=[] if ok else [self.s.t("pkg.op_failed")])
            plan.run = lambda _choice: self._apply(t, title, argv)
            self.s._emit("packages.preview", self.s._plan(plan))
        return done

    def _apply(self, t: envtype.TargetEnv, title: str, argv) -> dict:
        def done(job: Job) -> None:
            if packages.conda_result_ok(packages.parse_conda_result(job.text)):
                self._message = self.s.t("remedy.done")
            else:
                self._fail(job, self.s.t("pkg.op_failed"))
            self._list_job(t, remember=False)
        return self._job("apply", argv, title, done)

    def _install(self, t: envtype.TargetEnv, title: str, specs: list[str]) -> dict:
        if self._conda(t):
            return self._conda_plan(t, title, packages.conda_install_argv(
                t.conda_exe, specs, name=t.name, prefix=t.prefix, channels=self._channels()))
        return self._pip_plan(t, title, packages.pip_install_argv(t.python_exe, specs, upgrade=True))

    def install(self, specs: list[str]) -> dict:
        t = self._target()
        self._guard(t)
        conda = self._conda(t)
        specs = [str(s).strip() for s in specs or () if str(s).strip()]
        valid = packages.valid_conda_spec if conda else packages.valid_spec
        if not specs or not all(valid(s) for s in specs):
            raise UserError(self.s.t("pkg.invalid_spec"))
        return self._install(t, self.s.t("pkg.search_install", name=", ".join(specs)), specs)

    def install_curated(self, names: list[str]) -> dict:
        t = self._target()
        names = [str(n).strip() for n in names or () if str(n).strip()]
        if not names:
            raise UserError(self.s.t("pkg.none_selected"))
        if any(n.lower() not in _CURATED_NAMES for n in names):
            raise UserError(self.s.t("pkg.invalid_spec"))
        self._guard(t)
        return self._install(t, self.s.t("pkg.install_selected"), names)

    def install_search_hit(self) -> dict:
        self._target()                               # a switched target drops the old hit
        hit = self._search["hit"] if self._search["status"] == "hit" else None
        if not hit:
            raise UserError(self.s.t("pkg.none_selected"))
        return self.install([hit["name"]])           # the name came off the network: validate

    def upgrade(self, names: list[str]) -> dict:
        t = self._target()
        conda = self._conda(t)
        names = self._names(names, conda)
        self._guard(t)
        title = self.s.t("pkg.upgrade")
        if conda:
            return self._conda_plan(t, title, packages.conda_update_argv(
                t.conda_exe, names, name=t.name, prefix=t.prefix, channels=self._channels()))
        return self._pip_plan(t, title, packages.pip_install_argv(t.python_exe, names, upgrade=True))

    def uninstall(self, names: list[str]) -> dict:
        t = self._target()
        conda = self._conda(t)
        names = self._names(names, conda)
        self._guard(t)
        title = self.s.t("pkg.uninstall")
        kw = {"confirm": "yesno", "danger": True,
              "note": self.s.t("pkg.confirm_uninstall", names=", ".join(names))}
        if conda:
            return self._conda_plan(t, title, packages.conda_remove_argv(
                t.conda_exe, names, name=t.name, prefix=t.prefix), **kw)
        return self._pip_plan(t, title, packages.pip_uninstall_argv(t.python_exe, names),
                              warn=False, **kw)

    def upgrade_outdated(self) -> dict:
        t = self._target()
        if not self._outdated:
            raise UserError(self.s.t("pkg.no_outdated"))
        self._guard(t)
        title = self.s.t("pkg.upgrade_outdated")
        if self._conda(t):
            return self._conda_plan(t, title, packages.conda_update_argv(
                t.conda_exe, name=t.name, prefix=t.prefix, channels=self._channels(), all=True),
                confirm="yesno")
        return self._pip_plan(t, title, packages.pip_install_argv(
            t.python_exe, sorted(self._outdated), upgrade=True), confirm="yesno")

    def install_requirements(self, path: str) -> dict:
        t = self._target()
        self._guard(t)
        if not path or not os.path.isfile(path):
            raise UserError(self.s.t("pkg.req_missing"))
        # always pip (a requirements file is pip's format), whatever the backend
        return self._pip_plan(t, self.s.t("pkg.install_req"),
                              packages.pip_install_req_argv(t.python_exe, path), confirm="yesno")

    def cache_purge(self) -> dict:
        t = self._target()
        argv = (packages.conda_clean_argv(t.conda_exe) if self._conda(t)
                else packages.pip_cache_purge_argv(t.python_exe))
        title = self.s.t("pkg.cache_purge")
        return self._plan(title, [{"label": title, "cmd": winproc.cmd_text(argv)}],
                          lambda: self._job("purge", argv, title), confirm="yesno", danger=True,
                          note=self.s.t("pkg.confirm_purge"))
