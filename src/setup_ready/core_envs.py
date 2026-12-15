"""Environment lifecycle for the desktop and terminal UIs: list, create, clone, export, import
and delete conda / venv environments, independent of any UI toolkit.

A port of the Qt Environments dialog (gui_envs.py plus the environment-list half of
gui_widgets._WorkerDialogMixin). Anything that changes the machine is a Session plan listing
the exact commands and the confirmation it needs; a refusal is a UserError with a localized
message. Work runs on the session's JobRunner as chains: create -> validate -> refresh, the venv
clone freeze -> create -> install -> validate, and a failed create offers the guarded delete of
the half-built environment (``envs.offer_delete``). After a change the service emits ``envs``
with a fresh ``state()``.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile

from . import envtype, packages, winproc
from .core_jobs import Busy, Job
from .core_session import Plan, UserError
from .gui_model import _atomic_write_text, _env_runner, _rmtree_venv

_MIN_FREE_BYTES = 500 * 1024 * 1024      # 500 MB - a fresh env easily exceeds this
_DEFAULT_PY = "3.12"
_DEFAULT_CHANNELS = "conda-forge"


def _existing(path: str) -> str:
    """``path`` or its nearest ancestor that exists."""
    while path and not os.path.isdir(path):
        up = os.path.dirname(path)
        if up == path:
            break
        path = up
    return path


def _real(path: str) -> str:
    return envtype._norm(os.path.realpath(path)) if path else ""


def _basename(prefix: str) -> str:
    return os.path.basename((prefix or "").rstrip("/\\"))


def _chan_list(channels) -> tuple[str, ...]:
    items = channels.split(",") if isinstance(channels, str) else (channels or ())
    chans = tuple(c.strip() for c in items if c and c.strip())
    return chans or (_DEFAULT_CHANNELS,)


def _conda_ok(job: Job) -> bool:
    return packages.conda_result_ok(packages.parse_conda_result(job.text))   # never rc alone


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


class EnvService:
    def __init__(self, session, *, runner=None, lister=None, deleter=None, disk_free=None):
        self.session = session
        self._runner = runner                        # start_argv(runner=...) test seam
        self._lister = lister or self._default_lister
        self._deleter = deleter or _rmtree_venv
        self._disk_free = disk_free or (lambda p: shutil.disk_usage(p).free)
        self._prefixes: list[str] = []               # registered conda prefixes, last listing
        self._envs: dict[str, envtype.TargetEnv] = {}
        self._gen = 0                                # only the newest listing is applied
        self.loading = False
        self.last_created: str | None = None
        self._rebuild()
        session.services["envs"] = self

    def _t(self, key: str, **fmt) -> str:
        return self.session.t(key, **fmt)

    def _default_lister(self) -> list[str]:
        return envtype.list_registered_conda_envs(self.session.conda_exe, runner=_env_runner)

    # ------------------------------------------------------------------ view
    def state(self) -> dict:
        target = envtype._norm(self.session.install_target() or "")
        running = _real(sys.prefix)
        conda = self.session.conda_exe
        envs = [{"id": env_id,
                 "label": self._t("env.current") if t.label == "current" else t.label,
                 "name": t.name or _basename(t.prefix), "python": t.python_exe, "kind": t.kind,
                 "backend": t.backend, "prefix": t.prefix, "is_base": t.is_base,
                 "is_shared": t.is_shared, "current": env_id == target,
                 "running": bool(running) and _real(t.prefix) == running}
                for env_id, t in list(self._envs.items())]
        return {
            "envs": envs,
            "conda": {"available": bool(conda), "exe": conda or None,
                      "flavor": envtype.pick_conda_backend(conda)[1] if conda else ""},
            "defaults": {"venv_dir": self.default_venv_dir(""), "python_version": _DEFAULT_PY,
                         "channels": _DEFAULT_CHANNELS},
            "loading": self.loading,
            "last": {"created": self.last_created},
        }

    def _changed(self) -> None:
        self.session._emit("envs", self.state())

    def refresh(self) -> None:
        """Rebuild the list: the fixed roots now, registered conda prefixes when listed."""
        self.session.refresh_targets()
        self._rebuild()
        self._gen += 1
        gen = self._gen
        self.loading = True
        self._changed()

        def done(job: Job) -> None:
            if gen == self._gen and job.state == "done":
                self._prefixes = list(job.result or [])
                self._rebuild()

        def finish(job: Job) -> None:
            if gen == self._gen:
                self.loading = False
                self._changed()

        self.session.jobs.start_call("envs.list", lambda job, line: self._lister(),
                                     title=self._t("pkg.envs"), exclusive=False,
                                     on_done=done, on_finally=finish)

    def _rebuild(self) -> None:
        pairs = [(t["label"], t["python"]) for t in self.session.targets]
        seen = {envtype._norm(py) for _label, py in pairs}
        for prefix in self._prefixes:                # -p envs the fixed roots missed
            py = envtype._env_python(prefix)
            if envtype._norm(py) not in seen and os.path.isfile(py):
                pairs.append(("conda: " + os.path.basename(prefix), py))
                seen.add(envtype._norm(py))
        conda = self.session.conda_exe
        self._envs = {envtype._norm(py): envtype.classify_target(label, py, conda_exe=conda)
                      for label, py in pairs}

    def _env(self, env_id: str) -> envtype.TargetEnv:
        t = self._envs.get(env_id) or self._envs.get(envtype._norm(env_id or ""))
        if t is None:
            raise UserError(self._t("envs.gone"))
        return t

    def default_venv_dir(self, name: str) -> str:
        """$WORKON_HOME/<name>, else ~/.virtualenvs/<name>, else ./.venv."""
        name = (name or "").strip()
        workon = os.environ.get("WORKON_HOME")
        if workon and name:
            return os.path.join(workon, name)
        home = os.path.expanduser("~")
        if home and name:
            return os.path.join(home, ".virtualenvs", name)
        return os.path.join(os.getcwd(), ".venv")

    # ------------------------------------------------------------------ plumbing
    def _check_argv(self, argv) -> None:
        # Never spawn a child against the frozen app: sys.executable is the .exe, not a Python,
        # and the bootloader would ignore the args and relaunch the app.
        if self.session.frozen and argv and argv[0] == sys.executable:
            raise UserError(self._t("pkg.no_target_frozen"))

    def _step(self, label_key: str, argv) -> dict:
        self._check_argv(argv)
        return {"label": self._t(label_key), "cmd": winproc.cmd_text(argv)}

    def _validate_step(self, prefix: str, kind: str) -> dict:
        py = envtype.resolve_new_python(prefix, kind)
        return self._step("envs.step_validate", envtype.verify_python_argv(py))

    def _plan(self, title_key: str, steps, run, *, warnings=(), confirm=None, danger=False,
              note="", confirm_word="") -> dict:
        warnings = list(warnings)
        plan = Plan(self.session._new_id(), self._t(title_key), steps,
                    confirm=confirm or ("yesno" if warnings else "none"),
                    confirm_word=confirm_word, danger=danger, note=note, warnings=warnings)
        plan.run = run
        return self.session._plan(plan)

    def _start(self, kind: str, argv, title_key: str, on_done=None, on_finally=None) -> Job:
        self._check_argv(argv)
        try:
            return self.session.jobs.start_argv("envs." + kind, argv, title=self._t(title_key),
                                                on_done=on_done, on_finally=on_finally,
                                                runner=self._runner)
        except Busy:
            raise UserError(self._t("pkg.doctor_busy")) from None

    def _run(self, kind: str, argv, title_key: str, on_done=None, on_finally=None):
        """A plan's run callable that starts one job."""
        return lambda _choice: {"job": self._start(kind, argv, title_key, on_done,
                                                   on_finally).to_dict()}

    def _note(self, job: Job, text: str) -> None:
        self.session.jobs.line(job, text)

    def _fail(self, job: Job, text: str) -> None:
        self._note(job, text)
        job.error = text
        job.state = "failed"

    # ------------------------------------------------------------------ chains
    def _chain(self, prefix: str, kind: str, then=None, ok=None):
        """on_done for a create step: on success run ``then(job)`` (default: validate), else
        report the failure and offer to delete the half-built env."""
        def done(job: Job) -> None:
            good = ok(job) if ok else job.rc == 0
            if good:
                if then:
                    then(job)
                else:
                    self._validate(prefix, kind)
            else:
                self._fail_create(job, prefix, kind)
        return done

    def _validate(self, prefix: str, kind: str, *, offer: bool = True) -> None:
        """Last step of every create: prove the new interpreter runs and has pip."""
        py = envtype.resolve_new_python(prefix, kind)

        def done(job: Job) -> None:
            if job.rc == 0 and os.path.isfile(py):
                self._note(job, self._t("pkg.create_done"))
                self.last_created = py
            else:
                self._fail(job, self._t("pkg.validate_failed"))
                if offer:
                    self._offer_delete(prefix, kind)
            self.refresh()

        self._start("validate", envtype.verify_python_argv(py), "envs.step_validate",
                    on_done=done)

    def _fail_create(self, job: Job, prefix: str, kind: str) -> None:
        self._fail(job, self._t("pkg.op_failed"))
        self._offer_delete(prefix, kind)
        self.refresh()

    def _offer_delete(self, prefix: str | None, kind: str) -> None:
        """Offer the guarded delete of a half-built env; silent when a guard refuses."""
        if not prefix:
            return
        conda_exe = self.session.conda_exe if kind.startswith("conda") else None
        if kind.startswith("conda") and not conda_exe:
            return
        try:
            self._delete_guard(prefix, kind, _basename(prefix))
        except UserError:
            return
        self.session._emit("envs.offer_delete", self._delete_plan(
            prefix, conda_exe, confirm="yesno", note=self._t("pkg.offer_delete_partial")))

    def _refresh_after(self, job: Job) -> None:
        self.refresh()

    # ------------------------------------------------------------------ guards
    def _disk_warnings(self, path: str) -> list[str]:
        try:
            low = self._disk_free(_existing(os.path.abspath(path))) < _MIN_FREE_BYTES
        except OSError:
            low = False
        return [self._t("pkg.low_disk")] if low else []

    def _venv_target_guard(self, base: str, target: str) -> list[str]:
        """Refuse an unusable base interpreter or new-venv folder; return plan warnings."""
        if not base or not os.path.isfile(base):
            raise UserError(self._t("pkg.no_python"))
        if not target:
            raise UserError(self._t("pkg.need_target_dir"))
        ok, key = envtype.target_dir_ok_for_create(target)
        if not ok:
            raise UserError(self._t(key))
        anc = _existing(os.path.dirname(os.path.abspath(target)) or ".")
        if anc and not os.access(anc, os.W_OK):
            raise UserError(self._t("pkg.dir_not_writable"))
        if envtype._norm(envtype._venv_python(target)) == envtype._norm(base):
            raise UserError(self._t("pkg.same_as_base"))
        return self._disk_warnings(target)

    def _new_conda_prefix(self, conda_exe: str, name: str) -> str:
        prefix = envtype.conda_prefix_for_name(conda_exe, name)
        existing = {os.path.basename(p).lower() for p in self._lister()}
        if name.lower() in existing or os.path.isdir(prefix):
            raise UserError(self._t("pkg.env_exists"))
        return prefix

    def _venv_dir(self, name: str, target_dir: str) -> str:
        """Clone/import target: the given folder, else the default for a given name."""
        name = (name or "").strip()
        return (target_dir or "").strip() or (self.default_venv_dir(name) if name else "")

    def _conda_root(self) -> str | None:
        exe = self.session.conda_exe
        return os.path.dirname(os.path.dirname(exe)) if exe else None

    def _venv_roots(self) -> list[str]:
        home = os.path.expanduser("~")
        roots = [os.path.join(home, ".virtualenvs"), os.path.join(home, "venvs"),
                 os.path.join(home, ".venvs")]
        if os.environ.get("WORKON_HOME"):
            roots.append(os.environ["WORKON_HOME"])
        return roots

    def _selected_prefix(self) -> str | None:
        """Prefix of the session's install target: the env being installed into stays put."""
        py = self.session.install_target()
        return envtype.classify_target("", py, conda_exe=self.session.conda_exe).prefix if py \
            else None

    def _delete_guard(self, prefix: str, kind: str, name: str | None) -> None:
        running = sys.prefix
        if not running:                              # cannot prove it is not the running env
            raise UserError(self._t("pkg.cannot_delete_running"))
        selected = self._selected_prefix()
        if kind.startswith("conda"):
            ok, key = envtype.can_delete_conda(prefix, name, conda_root=self._conda_root(),
                                               running_prefix=running, selected_prefix=selected)
        else:
            ok, key = envtype.can_delete_venv(prefix, running_prefix=running,
                                              base_prefix=sys.base_prefix,
                                              selected_prefix=selected,
                                              venv_roots=self._venv_roots(),
                                              project_dir=os.getcwd())
        if not ok:
            raise UserError(self._t(key))

    # ------------------------------------------------------------------ create
    def plan_create_venv(self, name, target_dir, base_python, *, system_site=False,
                         upgrade_deps=False, with_pip=True) -> dict:
        base = base_python or self.session.install_target() or ""
        target = (target_dir or "").strip() or self.default_venv_dir(name)
        warnings = self._venv_target_guard(base, target)
        argv = packages.venv_create_argv(base, target, system_site=system_site,
                                         upgrade_deps=upgrade_deps, with_pip=with_pip)
        steps = [self._step("pkg.create_venv", argv), self._validate_step(target, "venv")]
        return self._plan("pkg.create_venv", steps,
                          self._run("venv-create", argv, "pkg.create_venv",
                                    on_done=self._chain(target, "venv")),
                          warnings=warnings)

    def plan_create_conda(self, name, python_version, channels) -> dict:
        exe = self.session.conda_exe
        if not exe:
            raise UserError(self._t("pkg.no_conda"))
        name, pyver = (name or "").strip(), (python_version or "").strip()
        if not packages.valid_env_name(name):
            raise UserError(self._t("pkg.bad_env_name"))
        if not packages.valid_python_version(pyver):    # always pin python
            raise UserError(self._t("pkg.bad_py_version"))
        prefix = self._new_conda_prefix(exe, name)
        ok, key = envtype.target_dir_ok_for_create(prefix)
        if not ok:
            raise UserError(self._t(key))
        argv = packages.conda_create_argv(exe, name=name, python=pyver, specs=["pip"],
                                          channels=_chan_list(channels))
        steps = [self._step("pkg.create_conda", argv), self._validate_step(prefix, "conda")]
        return self._plan("pkg.create_conda", steps,
                          self._run("conda-create", argv, "pkg.create_conda",
                                    on_done=self._chain(prefix, "conda", ok=_conda_ok)),
                          warnings=self._disk_warnings(prefix))

    # ------------------------------------------------------------------ clone
    def plan_clone(self, source_id, name, target_dir) -> dict:
        src = self._env(source_id)
        if src.kind.startswith("conda"):
            exe = src.conda_exe or self.session.conda_exe
            if not exe:
                raise UserError(self._t("pkg.no_conda"))
            dst = (name or "").strip()
            if not packages.valid_env_name(dst):
                raise UserError(self._t("pkg.bad_env_name"))
            prefix = self._new_conda_prefix(exe, dst)
            argv = packages.conda_create_argv(exe, name=dst, clone=(src.name or src.prefix))
            steps = [self._step("pkg.clone_env", argv), self._validate_step(prefix, "conda")]
            return self._plan("pkg.clone_env", steps,
                              self._run("conda-clone", argv, "pkg.clone_env",
                                        on_done=self._chain(prefix, "conda", ok=_conda_ok)),
                              warnings=self._disk_warnings(prefix))
        base = src.python_exe
        target = self._venv_dir(name, target_dir)
        warnings = self._venv_target_guard(base, target)
        new_py = envtype.resolve_new_python(target, "venv")
        shown_tmp = os.path.join(tempfile.gettempdir(), "kl-clone-XXXX.txt")   # made at run time
        steps = [self._step("pkg.export_req", packages.pip_freeze_argv(base)),
                 self._step("pkg.create_venv", packages.venv_create_argv(base, target)),
                 self._step("pkg.install_req", packages.pip_install_req_argv(new_py, shown_tmp)),
                 self._validate_step(target, "venv")]
        return self._plan("pkg.clone_env", steps, lambda _c: self._clone_venv(base, target),
                          warnings=warnings)

    def _clone_venv(self, base: str, target: str) -> dict:
        """freeze -> write temp requirements -> create -> install -> validate. The temp file is
        removed when the chain ends: success, failure or cancel."""
        if self.session.jobs.busy():                 # before mkstemp: refused leaves no temp
            raise UserError(self._t("pkg.doctor_busy"))
        fd, tmp = tempfile.mkstemp(suffix=".txt", prefix="kl-clone-")
        os.close(fd)
        handed: set[int] = set()                     # steps whose on_done passed tmp onward
        new_py = envtype.resolve_new_python(target, "venv")

        def drop(job: Job) -> None:
            if job.id not in handed:
                _remove(tmp)

        def install(job: Job) -> None:
            self._start("venv-clone-install", packages.pip_install_req_argv(new_py, tmp),
                        "pkg.install_req", on_done=self._chain(target, "venv"), on_finally=drop)
            handed.add(job.id)

        def frozen(job: Job) -> None:
            if job.rc != 0:
                self._fail(job, self._t("pkg.op_failed"))
                return
            body = packages.extract_freeze_body(job.text)   # drop the "$ cmd" echo and banners
            _atomic_write_text(tmp, body)
            if packages.freeze_has_unportable_lines(body):
                self._note(job, self._t("pkg.freeze_warn"))
            self._start("venv-clone-create", packages.venv_create_argv(base, target),
                        "pkg.create_venv", on_done=self._chain(target, "venv", then=install),
                        on_finally=drop)
            handed.add(job.id)

        try:
            job = self._start("venv-clone-freeze", packages.pip_freeze_argv(base),
                              "pkg.export_req", on_done=frozen, on_finally=drop)
        except UserError:
            _remove(tmp)
            raise
        return {"job": job.to_dict()}

    # ------------------------------------------------------------------ export
    def export(self, env_id, path, *, from_history=False, no_builds=True) -> dict:
        """Start the export now (read-only, no plan); the cleaned body is written atomically."""
        src = self._env(env_id)
        if not path:
            raise UserError(self._t("envs.need_path"))
        warnings: list[str] = []
        if src.kind.startswith("conda"):
            if not src.conda_exe:
                raise UserError(self._t("pkg.no_conda"))
            kind, extract = "conda-export", packages.extract_yaml_body
            argv = packages.conda_env_export_argv(src.conda_exe, name=src.name, prefix=src.prefix,
                                                  from_history=from_history, no_builds=no_builds)
            if from_history:
                warnings.append(self._t("pkg.from_history_warn"))
        else:
            kind, extract = "venv-export", packages.extract_freeze_body
            argv = packages.pip_freeze_argv(src.python_exe)

        def done(job: Job) -> None:
            if job.rc != 0:                          # never overwrite a file with a partial export
                self._fail(job, self._t("pkg.op_failed"))
                return
            body = extract(job.text)                 # before any note joins the captured text
            for w in warnings:
                self._note(job, w)
            if not body.strip():
                self._fail(job, self._t("pkg.req_empty"))
                return
            try:
                _atomic_write_text(path, body)
            except OSError as e:
                self._fail(job, f"error: {e}")
                return
            job.result = path
            self._note(job, self._t("pkg.req_saved", path=path))

        job = self._start(kind, argv, "pkg.export_env", on_done=done)
        return {"job": job.to_dict(), "warnings": warnings}

    # ------------------------------------------------------------------ import
    def plan_import(self, path, *, name="", target_dir="", into_id=None, prune=False) -> dict:
        if not path or not os.path.isfile(path):
            raise UserError(self._t("envs.file_missing", path=path or ""))
        if path.lower().endswith((".yml", ".yaml")):
            return self._plan_import_yaml(path, (name or "").strip(), prune)
        if into_id:
            return self._plan_import_into(path, self._env(into_id))
        return self._plan_import_venv(path, name, target_dir)

    def _plan_import_yaml(self, path: str, name: str, prune: bool) -> dict:
        """environment.yml -> update the named env when it exists (optionally --prune), else
        create it (the YAML's own name is used when no name is given)."""
        exe = self.session.conda_exe
        if not exe:
            raise UserError(self._t("pkg.no_conda"))
        if name and not packages.valid_env_name(name):
            raise UserError(self._t("pkg.bad_env_name"))
        prefix = envtype.conda_prefix_for_name(exe, name) if name else None
        existing = {os.path.basename(p).lower() for p in self._lister()} if name else set()
        if not (prefix and (name.lower() in existing or os.path.isdir(prefix))):
            argv = packages.conda_env_create_file_argv(exe, path, name=name or None)
            steps = [self._step("pkg.import_env", argv)]
            if prefix:
                steps.append(self._validate_step(prefix, "conda"))
            return self._plan("pkg.import_env", steps,
                              self._run("conda-import", argv, "pkg.import_env",
                                        on_done=self._conda_import_done(prefix, offer=True)))
        argv = packages.conda_env_update_argv(exe, path, name=name, prune=prune)
        steps = [self._step("pkg.import_env", argv), self._validate_step(prefix, "conda")]
        # the env existed before: a failed validate must not offer to delete it as "partial"
        return self._plan("pkg.import_env", steps,
                          self._run("conda-import-update", argv, "pkg.import_env",
                                    on_done=self._conda_import_done(prefix, offer=False)),
                          warnings=[self._t("pkg.prune_warn")] if prune else [], danger=prune)

    def _conda_import_done(self, prefix: str | None, *, offer: bool):
        def done(job: Job) -> None:
            ok = job.rc == 0 or _conda_ok(job)
            if ok and prefix:
                self._validate(prefix, "conda", offer=offer)
                return
            if ok:
                self._note(job, self._t("pkg.create_done"))
            else:
                self._fail(job, self._t("pkg.op_failed"))
            self.refresh()
        return done

    def _plan_import_into(self, path: str, src: envtype.TargetEnv) -> dict:
        if src.is_base or src.is_shared:             # same refusal as package changes
            raise UserError(self._t("pkg.warn_base"))
        if not src.python_exe or not os.path.isfile(src.python_exe):
            raise UserError(self._t("pkg.no_python"))
        argv = packages.pip_install_req_argv(src.python_exe, path)

        def done(job: Job) -> None:
            if job.rc == 0:
                self._note(job, self._t("pkg.create_done"))
            else:
                self._fail(job, self._t("pkg.op_failed"))
            self.refresh()

        return self._plan("pkg.import_env", [self._step("pkg.install_req", argv)],
                          self._run("req-install", argv, "pkg.install_req", on_done=done))

    def _plan_import_venv(self, path: str, name: str, target_dir: str) -> dict:
        """requirements -> a new venv from the session's interpreter, then install into it."""
        base = self.session.install_target() or ""
        target = self._venv_dir(name, target_dir)
        warnings = self._venv_target_guard(base, target)
        create = packages.venv_create_argv(base, target)
        install = packages.pip_install_req_argv(envtype.resolve_new_python(target, "venv"), path)
        steps = [self._step("pkg.create_venv", create), self._step("pkg.install_req", install),
                 self._validate_step(target, "venv")]

        def then_install(job: Job) -> None:
            self._start("venv-import-install", install, "pkg.install_req",
                        on_done=self._chain(target, "venv"))

        return self._plan("pkg.import_env", steps,
                          self._run("venv-import-create", create, "pkg.create_venv",
                                    on_done=self._chain(target, "venv", then=then_install)),
                          warnings=warnings)

    # ------------------------------------------------------------------ delete
    def plan_delete(self, env_id) -> dict:
        t = self._env(env_id)
        conda = t.kind.startswith("conda")
        if conda and not t.conda_exe:                # never argv[0] = None
            raise UserError(self._t("pkg.no_conda"))
        self._delete_guard(t.prefix, t.kind, t.name)
        word = _basename(t.prefix)
        return self._delete_plan(t.prefix, t.conda_exe if conda else None, confirm="type",
                                 confirm_word=word,
                                 note=self._t("pkg.confirm_delete", name=word),
                                 guard=lambda: self._delete_guard(t.prefix, t.kind, t.name))

    def _delete_plan(self, prefix: str, conda_exe: str | None, *, confirm: str, note: str,
                     confirm_word: str = "", guard=None) -> dict:
        """conda envs go through `conda env remove` (never rmtree); a venv folder is removed."""
        if conda_exe:
            argv = packages.conda_env_remove_argv(conda_exe, prefix=prefix)
            steps = [self._step("pkg.delete_env", argv)]
            run = self._run("conda-delete", argv, "pkg.delete_env",
                            on_done=self._conda_delete_done, on_finally=self._refresh_after)
        else:
            steps = [{"label": self._t("pkg.delete_env"), "cmd": prefix}]
            run = lambda _choice: {"job": self._start_rmtree(prefix).to_dict()}   # noqa: E731
        if guard is not None:
            unguarded = run

            def run(choice):                         # the env may be the target by now
                guard()
                return unguarded(choice)
        return self._plan("pkg.delete_env", steps, run, confirm=confirm,
                          confirm_word=confirm_word, danger=True, note=note)

    def _conda_delete_done(self, job: Job) -> None:
        if _conda_ok(job):
            self._note(job, self._t("pkg.delete_done"))
        else:
            self._fail(job, self._t("pkg.op_failed"))

    def _start_rmtree(self, prefix: str) -> Job:
        # rmtree cannot be stopped: a cancel only marks the job, so the list refresh sits in
        # on_finally, which runs either way.
        def done(job: Job) -> None:
            ok, detail = job.result or (False, job.error)
            if ok:
                self._note(job, self._t("pkg.delete_done"))
            else:
                self._fail(job, self._t("pkg.delete_failed", detail=detail))

        try:
            return self.session.jobs.start_call("envs.venv-delete",
                                                lambda job, line: self._deleter(prefix),
                                                title=self._t("pkg.delete_env"), on_done=done,
                                                on_finally=self._refresh_after)
        except Busy:
            raise UserError(self._t("pkg.doctor_busy")) from None
