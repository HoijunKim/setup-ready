"""The Environments dialog: create / clone / export / import / delete conda and venv
environments, with guarded deletes and post-create validation.
"""
from __future__ import annotations

import os
import sys
from typing import ClassVar

from PySide6 import QtWidgets

from . import envtype, packages
from .gui_model import _atomic_write_text, _env_runner
from .gui_widgets import ROLE_TARGET, _btn_icon, _log_action_bar, _WorkerDialogMixin
from .gui_workers import _FsWorker

_MIN_FREE_BYTES = 500 * 1024 * 1024      # 500 MB - a fresh env easily exceeds this

class EnvironmentsDialog(_WorkerDialogMixin, QtWidgets.QDialog):
    """Environment lifecycle manager: create / clone / export / import / delete conda and venv
    environments. Inherits _WorkerDialogMixin (Task 12) for _t/_tr/retranslate/_populate_envs/
    _chan_list/_lock_blocked/_start/_set_busy/set_external_busy/_on_cancel/_log/reject/closeEvent
    - the SAME single-flight + cross-window lock as PackagesDialog, no copy-paste. This class
    adds only env-specific widgets, handlers, and the op-specific _run status. Venv delete runs
    off-thread via _FsWorker; _on_cancel/closeEvent are overridden to also drop the clone temp."""

    def __init__(self, lang="ko", parent=None, runner=None, env_lister=None,
                 auto_refresh=False, deleter=None):
        super().__init__(parent)
        self.lang = lang
        self._busy = False
        self._worker = None
        self._closing = False
        self._cancelled = False
        self._runner = runner            # PkgWorker subprocess seam
        self._deleter = deleter          # _FsWorker rmtree seam
        self._workers = []
        self._btns = []
        self._i18n = []                  # (apply) callables for live retranslation (mixin _tr)
        self._conda_exe = envtype.find_conda()
        self._last_argv = None
        self._clone_tmp = None           # temp requirements file for the venv-clone chain
        self._clone_base = None          # source interpreter for the venv-clone create step
        self._new_prefix = None          # prefix of the env being created (post-op validate)
        self._new_kind = None            # 'conda' | 'venv'
        self._delete_target = None
        self._export_path = None
        self._import_req = None

        self._env_runner = _env_runner     # synchronous env-discovery seam
        # _default_env_lister comes from the mixin
        self._env_lister = env_lister if env_lister is not None else self._default_env_lister
        self._async_env_scan = env_lister is None    # only the real conda lister goes off-thread

        self.resize(620, 720)         # grouped sections stack vertically; give them room
        self._build()
        self._populate_envs()            # mixin

    def _build(self):
        root = QtWidgets.QVBoxLayout(self)
        self._tr(self.setWindowTitle, "pkg.envs")

        erow = QtWidgets.QHBoxLayout()
        elab = QtWidgets.QLabel()
        self._tr(elab.setText, "pkg.source_env", ":")
        erow.addWidget(elab)
        self.env_combo = QtWidgets.QComboBox()
        self.env_combo.setSizeAdjustPolicy(                # do not demand the full python-path width
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.env_combo.setMinimumContentsLength(22)
        erow.addWidget(self.env_combo, 1)
        root.addLayout(erow)

        # --- Create group: fields + venv/conda options + create buttons ---
        create_box = QtWidgets.QGroupBox()
        self._tr(create_box.setTitle, "pkg.group_create")
        cbl = QtWidgets.QVBoxLayout(create_box)
        form = QtWidgets.QGridLayout()
        form.setColumnStretch(1, 1)
        nlab = QtWidgets.QLabel()
        self._tr(nlab.setText, "pkg.env_name", ":")
        self.name_edit = QtWidgets.QLineEdit()
        plab = QtWidgets.QLabel()
        self._tr(plab.setText, "pkg.py_version", ":")
        self.pyver_edit = QtWidgets.QLineEdit("3.12")
        dlab = QtWidgets.QLabel()
        self._tr(dlab.setText, "pkg.target_dir", ":")
        self.dir_edit = QtWidgets.QLineEdit()
        b_dir = QtWidgets.QPushButton()
        self._tr(b_dir.setText, "pkg.browse")
        b_dir.setProperty("secondary", "true")
        b_dir.clicked.connect(self._on_browse_dir)
        self._btns.append(b_dir)
        chan_lab = QtWidgets.QLabel()
        self._tr(chan_lab.setText, "pkg.channels", ":")
        self.channels_edit = QtWidgets.QLineEdit("conda-forge")
        form.addWidget(nlab, 0, 0)
        form.addWidget(self.name_edit, 0, 1, 1, 2)
        form.addWidget(plab, 1, 0)
        form.addWidget(self.pyver_edit, 1, 1, 1, 2)
        form.addWidget(dlab, 2, 0)
        form.addWidget(self.dir_edit, 2, 1)
        form.addWidget(b_dir, 2, 2)
        form.addWidget(chan_lab, 3, 0)
        form.addWidget(self.channels_edit, 3, 1, 1, 2)
        cbl.addLayout(form)
        self.system_site = QtWidgets.QCheckBox()
        self._tr(self.system_site.setText, "pkg.system_site")
        self.upgrade_deps = QtWidgets.QCheckBox()
        self._tr(self.upgrade_deps.setText, "pkg.upgrade_deps")
        self.without_pip = QtWidgets.QCheckBox()          # Task 14: venv --without-pip
        self._tr(self.without_pip.setText, "pkg.without_pip")
        copt = QtWidgets.QGridLayout()                    # 2-col grid so options wrap, not sprawl
        copt.addWidget(self.system_site, 0, 0)
        copt.addWidget(self.upgrade_deps, 0, 1)
        copt.addWidget(self.without_pip, 1, 0)
        copt.setColumnStretch(2, 1)
        cbl.addLayout(copt)
        cbtn = QtWidgets.QHBoxLayout()
        for key, slot in (("pkg.create_venv", self.on_create_venv),
                          ("pkg.create_conda", self.on_create_conda)):
            b = QtWidgets.QPushButton()
            self._tr(b.setText, key)
            b.setIcon(_btn_icon("create"))
            b.clicked.connect(slot)
            self._btns.append(b)
            cbtn.addWidget(b)
        cbtn.addStretch(1)
        cbl.addLayout(cbtn)
        root.addWidget(create_box)

        # --- Transfer group: clone / export / import + their options ---
        xfer_box = QtWidgets.QGroupBox()
        self._tr(xfer_box.setTitle, "pkg.group_transfer")
        xbl = QtWidgets.QVBoxLayout(xfer_box)
        xbtn = QtWidgets.QHBoxLayout()
        for key, slot in (("pkg.clone_env", self.on_clone),
                          ("pkg.export_env", self.on_export),
                          ("pkg.import_env", self.on_import)):
            b = QtWidgets.QPushButton()
            self._tr(b.setText, key)
            b.setIcon(_btn_icon({"pkg.clone_env": "clone", "pkg.export_env": "export",
                                 "pkg.import_env": "import"}[key]))
            b.clicked.connect(slot)
            self._btns.append(b)
            xbtn.addWidget(b)
        xbtn.addStretch(1)
        xbl.addLayout(xbtn)
        self.import_into = QtWidgets.QCheckBox()          # Task 19: pip install req into selected env
        self._tr(self.import_into.setText, "pkg.import_into_current")
        self.from_history = QtWidgets.QCheckBox()
        self._tr(self.from_history.setText, "pkg.from_history")
        self.no_builds = QtWidgets.QCheckBox()
        self._tr(self.no_builds.setText, "pkg.no_builds")
        self.no_builds.setChecked(True)
        self.prune = QtWidgets.QCheckBox()
        self._tr(self.prune.setText, "pkg.prune")
        xopt = QtWidgets.QGridLayout()
        xopt.addWidget(self.import_into, 0, 0)
        xopt.addWidget(self.from_history, 0, 1)
        xopt.addWidget(self.no_builds, 1, 0)
        xopt.addWidget(self.prune, 1, 1)
        xopt.setColumnStretch(2, 1)
        xbl.addLayout(xopt)
        root.addWidget(xfer_box)

        # --- Delete group (danger): typed-name confirm + delete ---
        del_box = QtWidgets.QGroupBox()
        self._tr(del_box.setTitle, "pkg.group_delete")
        dbl = QtWidgets.QVBoxLayout(del_box)
        clab = QtWidgets.QLabel()
        self._tr(clab.setText, "pkg.type_to_confirm_hint")   # static reminder (no name slot)
        clab.setWordWrap(True)
        dbl.addWidget(clab)
        drow = QtWidgets.QHBoxLayout()
        self.confirm_edit = QtWidgets.QLineEdit()
        self.b_delete = QtWidgets.QPushButton()
        self._tr(self.b_delete.setText, "pkg.delete_env")
        self.b_delete.setIcon(_btn_icon("trash"))
        self.b_delete.setProperty("danger", "true")         # theme-aware outlined-red danger button
        self.b_delete.clicked.connect(self.on_delete)
        self._btns.append(self.b_delete)
        drow.addWidget(self.confirm_edit, 1)
        drow.addWidget(self.b_delete)
        dbl.addLayout(drow)
        root.addWidget(del_box)

        self.b_cancel = QtWidgets.QPushButton()
        self._tr(self.b_cancel.setText, "pkg.cancel")
        self.b_cancel.clicked.connect(self._on_cancel)
        self.b_cancel.setEnabled(False)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.progress.setMaximumWidth(160)
        self.status = QtWidgets.QLabel("")
        crow = QtWidgets.QHBoxLayout()               # status | progress | Cancel, one compact row
        crow.addWidget(self.status, 1)
        crow.addWidget(self.progress)
        crow.addWidget(self.b_cancel)
        root.addLayout(crow)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setStyleSheet("font-family:Consolas,Menlo,monospace; font-size:12px;")
        self.log.setMaximumHeight(180)
        self._tr(self.log.setPlaceholderText, "pkg.log_placeholder")
        root.addWidget(self.log, 1)
        root.addWidget(_log_action_bar(self, self.log, "setup-ready-environments-log.txt"))

    # _populate_envs and _chan_list are inherited from _WorkerDialogMixin (Task 12).
    def _source_target(self):
        t = self.env_combo.currentData(ROLE_TARGET)
        if t is not None:
            return t
        py = self.env_combo.currentData()
        if not py:
            return None
        return envtype.classify_target("current", py, conda_exe=self._conda_exe)

    def _active_target_prefix(self):
        """Prefix of the env currently chosen as the install target in the SIBLING
        PackagesDialog (mediated by DoctorWindow._packages_target_prefix), or None when no
        packages dialog is open. Passed as selected_prefix to the delete guards so the env being
        installed into cannot be deleted out from under it (F-safety-3)."""
        p = self.parent()
        getter = getattr(p, "_packages_target_prefix", None)
        return getter() if callable(getter) else None

    def _default_venv_dir(self):
        """Default target folder for a new venv: $WORKON_HOME/<name>, else ~/.virtualenvs/<name>,
        else ./.venv. Prefills dir_edit when Create venv is clicked with a blank target."""
        name = self.name_edit.text().strip()
        workon = os.environ.get("WORKON_HOME")
        if workon and name:
            return os.path.join(workon, name)
        home = os.path.expanduser("~")
        if home and name:
            return os.path.join(home, ".virtualenvs", name)
        return os.path.join(os.getcwd(), ".venv")

    def _conda_root(self):
        if not self._conda_exe:
            return None
        return os.path.dirname(os.path.dirname(self._conda_exe))

    def _venv_roots(self):
        home = os.path.expanduser("~")
        roots = [os.path.join(home, ".virtualenvs"), os.path.join(home, "venvs"),
                 os.path.join(home, ".venvs")]
        if os.environ.get("WORKON_HOME"):
            roots.append(os.environ["WORKON_HOME"])
        return roots

    def _low_disk(self, path):
        import shutil as _sh
        p = os.path.abspath(path)
        while p and not os.path.isdir(p):            # walk up to the nearest existing ancestor
            parent = os.path.dirname(p)
            if parent == p:
                break
            p = parent
        try:
            return _sh.disk_usage(p).free < _MIN_FREE_BYTES
        except OSError:
            return False

    def _confirm_low_disk(self, path):
        return QtWidgets.QMessageBox.question(
            self, self._t("pkg.envs"), self._t("pkg.low_disk")) == QtWidgets.QMessageBox.Yes

    def _on_browse_dir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, self._t("pkg.target_dir"))
        if d:
            self.dir_edit.setText(d)

    def _select_prefix(self, py):
        target = envtype._norm(os.path.realpath(py))
        for i in range(self.env_combo.count()):
            data = self.env_combo.itemData(i)
            if data and envtype._norm(os.path.realpath(data)) == target:
                self.env_combo.setCurrentIndex(i)
                return

    def _cleanup_clone_tmp(self):
        tmp = self._clone_tmp
        self._clone_tmp = None
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass

    # --- feature handlers are added by later tasks; stubs raise nothing here ---
    def on_create_venv(self):
        base_t = self._source_target()
        if base_t is None:
            return
        base_py = base_t.python_exe
        if not base_py or not os.path.isfile(base_py):      # F-B.2: base interpreter must exist
            QtWidgets.QMessageBox.warning(self, self._t("pkg.create_venv"),
                                          self._t("pkg.no_python"))
            return
        target_dir = self.dir_edit.text().strip()
        if not target_dir:                                  # F-B.2: prefill a sane default
            target_dir = self._default_venv_dir()
            self.dir_edit.setText(target_dir)
        if not target_dir:
            QtWidgets.QMessageBox.warning(self, self._t("pkg.create_venv"),
                                          self._t("pkg.need_target_dir"))
            return
        ok, key = envtype.target_dir_ok_for_create(target_dir)
        if not ok:
            QtWidgets.QMessageBox.warning(self, self._t("pkg.create_venv"), self._t(key))
            return
        parent = os.path.dirname(os.path.abspath(target_dir)) or "."
        anc = parent                                        # F-B.2: nearest existing ancestor
        while anc and not os.path.isdir(anc):
            up = os.path.dirname(anc)
            if up == anc:
                break
            anc = up
        if anc and not os.access(anc, os.W_OK):
            QtWidgets.QMessageBox.warning(self, self._t("pkg.create_venv"),
                                          self._t("pkg.dir_not_writable"))
            return
        if envtype._norm(envtype._venv_python(target_dir)) == envtype._norm(base_py):
            QtWidgets.QMessageBox.warning(self, self._t("pkg.create_venv"),
                                          self._t("pkg.same_as_base"))
            return
        if self._low_disk(target_dir) and not self._confirm_low_disk(target_dir):
            return
        self._new_prefix = target_dir
        self._new_kind = "venv"
        self._run("venv-create", packages.venv_create_argv(
            base_py, target_dir,
            system_site=self.system_site.isChecked(),
            upgrade_deps=self.upgrade_deps.isChecked(),
            with_pip=not self.without_pip.isChecked()))

    def on_create_conda(self):
        src = self._source_target()
        conda_exe = (src.conda_exe if src and src.conda_exe else self._conda_exe)
        if not conda_exe:
            QtWidgets.QMessageBox.warning(self, self._t("pkg.create_conda"),
                                          self._t("pkg.no_conda"))
            return
        name = self.name_edit.text().strip()
        pyver = self.pyver_edit.text().strip()
        if not packages.valid_env_name(name):
            QtWidgets.QMessageBox.warning(self, self._t("pkg.create_conda"),
                                          self._t("pkg.bad_env_name"))
            return
        if not packages.valid_python_version(pyver):          # ALWAYS pin python (Task 16 fix)
            QtWidgets.QMessageBox.warning(self, self._t("pkg.create_conda"),
                                          self._t("pkg.bad_py_version"))
            return
        prefix = envtype.conda_prefix_for_name(conda_exe, name)
        existing = {os.path.basename(p).lower() for p in self._env_lister()}
        if name.lower() in existing or os.path.isdir(prefix):
            QtWidgets.QMessageBox.warning(self, self._t("pkg.create_conda"),
                                          self._t("pkg.env_exists"))
            return
        ok, key = envtype.target_dir_ok_for_create(prefix)   # F-safety-4: guard the -p path too
        if not ok:
            QtWidgets.QMessageBox.warning(self, self._t("pkg.create_conda"), self._t(key))
            return
        if self._low_disk(prefix) and not self._confirm_low_disk(prefix):
            return
        self._new_prefix = prefix
        self._new_kind = "conda"
        self._run("conda-create", packages.conda_create_argv(
            conda_exe, name=name, python=pyver, specs=["pip"],
            channels=self._chan_list()))

    def on_clone(self):
        import tempfile
        src = self._source_target()
        if src is None:
            return
        if src.kind.startswith("conda"):
            conda_exe = src.conda_exe or self._conda_exe
            if not conda_exe:
                QtWidgets.QMessageBox.warning(self, self._t("pkg.clone_env"),
                                              self._t("pkg.no_conda"))
                return
            dst = self.name_edit.text().strip()
            if not packages.valid_env_name(dst):
                QtWidgets.QMessageBox.warning(self, self._t("pkg.clone_env"),
                                              self._t("pkg.bad_env_name"))
                return
            prefix = envtype.conda_prefix_for_name(conda_exe, dst)
            existing = {os.path.basename(p).lower() for p in self._env_lister()}
            if dst.lower() in existing or os.path.isdir(prefix):
                QtWidgets.QMessageBox.warning(self, self._t("pkg.clone_env"),
                                              self._t("pkg.env_exists"))
                return
            if self._low_disk(prefix) and not self._confirm_low_disk(prefix):
                return
            self._new_prefix = prefix
            self._new_kind = "conda"
            self._run("conda-clone", packages.conda_create_argv(
                conda_exe, name=dst, clone=(src.name or src.prefix)))
        else:
            target_dir = self.dir_edit.text().strip()
            if not self._target_dir_ok(target_dir, "pkg.clone_env"):
                return
            if self._lock_blocked():               # check BEFORE mkstemp so a refused op leaves
                return                             # no orphaned temp requirements file
            fd, tmp = tempfile.mkstemp(suffix=".txt", prefix="kl-clone-")
            os.close(fd)
            self._clone_tmp = tmp
            self._clone_base = src.python_exe
            self._new_prefix = target_dir
            self._new_kind = "venv"
            self._run("venv-clone-freeze", packages.pip_freeze_argv(src.python_exe))

    def on_export(self):
        if self._busy:
            return
        src = self._source_target()
        if src is None:
            return
        default = "environment.yml" if src.kind.startswith("conda") else "requirements.txt"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, self._t("pkg.export_env"), default)
        if not path:
            return
        self._export_path = path
        if src.kind.startswith("conda"):
            if self.from_history.isChecked():
                self._log(self._t("pkg.from_history_warn"))   # pkg.from_history drops pip
            self._run("conda-export", packages.conda_env_export_argv(
                src.conda_exe, name=src.name, prefix=src.prefix,
                from_history=self.from_history.isChecked(),
                no_builds=self.no_builds.isChecked()), status="pkg.exporting")
        else:
            self._run("venv-export", packages.pip_freeze_argv(src.python_exe),
                      status="pkg.exporting")

    def on_import(self):
        if self._busy:
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, self._t("pkg.import_env"))
        if not path or not os.path.isfile(path):
            return
        if path.lower().endswith((".yml", ".yaml")):
            self._import_conda_file(path)
        else:
            self._import_requirements(path)

    def _import_conda_file(self, path):
        """environment.yml -> update the named env when it exists (optionally --prune), else
        create it (the YAML's own name is used when the name field is blank)."""
        conda_exe = self._conda_exe
        if not conda_exe:
            QtWidgets.QMessageBox.warning(self, self._t("pkg.import_env"),
                                          self._t("pkg.no_conda"))
            return
        name = self.name_edit.text().strip()
        existing = {os.path.basename(p).lower() for p in self._env_lister()}
        prefix = envtype.conda_prefix_for_name(conda_exe, name) if name else None
        self._new_prefix = prefix               # may be None when the YAML names the env
        self._new_kind = "conda"
        if not (name and (name.lower() in existing or (prefix and os.path.isdir(prefix)))):
            self._run("conda-import", packages.conda_env_create_file_argv(
                conda_exe, path, name=(name or None)))
            return
        if self.prune.isChecked() and QtWidgets.QMessageBox.question(
                self, self._t("pkg.import_env"),
                self._t("pkg.prune_warn")) != QtWidgets.QMessageBox.Yes:
            return
        self._run("conda-import-update", packages.conda_env_update_argv(
            conda_exe, path, name=name, prune=self.prune.isChecked()))

    def _import_requirements(self, path):
        """requirements.txt -> install into the SELECTED env, or create a new venv from it."""
        src = self._source_target()
        if src is None:
            return
        if self.import_into.isChecked():        # F-B.2: install req into the SELECTED env
            if src.is_base or src.is_shared:    # same refusal as PackagesDialog mutations
                QtWidgets.QMessageBox.warning(self, self._t("pkg.import_env"),
                                              self._t("pkg.warn_base"))
                return
            if not src.python_exe or not os.path.isfile(src.python_exe):
                QtWidgets.QMessageBox.warning(self, self._t("pkg.import_env"),
                                              self._t("pkg.no_python"))
                return
            self._import_req = path
            self._run("req-install", packages.pip_install_req_argv(src.python_exe, path))
            return
        target_dir = self.dir_edit.text().strip()
        if not self._target_dir_ok(target_dir, "pkg.import_env"):
            return
        self._import_req = path
        self._new_prefix = target_dir
        self._new_kind = "venv"
        self._run("venv-import-create", packages.venv_create_argv(
            src.python_exe, target_dir))

    def _target_dir_ok(self, target_dir, title_key):
        """A new-env folder must be given, be a safe place to create, and (after a confirm)
        may sit on a low-disk volume. Warns and returns False otherwise."""
        if not target_dir:
            QtWidgets.QMessageBox.warning(self, self._t(title_key),
                                          self._t("pkg.need_target_dir"))
            return False
        ok, key = envtype.target_dir_ok_for_create(target_dir)
        if not ok:
            QtWidgets.QMessageBox.warning(self, self._t(title_key), self._t(key))
            return False
        return not (self._low_disk(target_dir) and not self._confirm_low_disk(target_dir))

    def on_delete(self):
        t = self._source_target()
        if t is None:
            return
        if t.kind.startswith("conda"):
            if not t.conda_exe:                         # F-safety-2: never argv[0]=None on delete
                QtWidgets.QMessageBox.warning(self, self._t("pkg.delete_env"),
                                              self._t("pkg.no_conda"))
                return
            ok, key = envtype.can_delete_conda(
                t.prefix, t.name, conda_root=self._conda_root(),
                running_prefix=sys.prefix, selected_prefix=self._active_target_prefix())
        else:
            ok, key = envtype.can_delete_venv(
                t.prefix, running_prefix=sys.prefix, base_prefix=sys.base_prefix,
                selected_prefix=self._active_target_prefix(), venv_roots=self._venv_roots(),
                project_dir=os.getcwd())
        if not ok:
            QtWidgets.QMessageBox.warning(self, self._t("pkg.delete_env"), self._t(key))
            return
        basename = os.path.basename((t.prefix or "").rstrip("/\\"))
        typed = self.confirm_edit.text()
        if os.name == "nt":
            match = bool(typed) and envtype._norm(typed) == envtype._norm(basename)
        else:
            match = bool(typed) and typed == basename
        if not match:
            QtWidgets.QMessageBox.warning(self, self._t("pkg.delete_env"),
                                          self._t("pkg.type_to_confirm", name=basename))
            return
        if QtWidgets.QMessageBox.question(
                self, self._t("pkg.delete_env"),
                self._t("pkg.confirm_delete", name=basename)) != QtWidgets.QMessageBox.Yes:
            return
        if t.kind.startswith("conda"):
            self._run("conda-delete", packages.conda_env_remove_argv(
                t.conda_exe, name=t.name, prefix=t.prefix), status="pkg.deleting")
        else:
            self._start_delete(t.prefix)

    # --- op dispatch; _start/_set_busy/set_external_busy/_log/reject come from the mixin ---
    def _run(self, kind, argv, status="pkg.creating"):
        # single-flight + cross-window lock live in the mixin (_lock_blocked); status is
        # op-specific (pkg.creating / pkg.exporting / pkg.deleting) so the label is honest.
        if self._lock_blocked():
            return
        self._cancelled = False
        self._last_argv = argv
        self.status.setText(self._t(status))
        self._set_busy(True)
        self._start(kind, argv)

    def _on_done(self, res):
        if self._closing:
            return
        if self._cancelled:
            self._cleanup_clone_tmp()
            self._set_busy(False)
            return
        kind, rc, text = res
        handler = self._DONE_HANDLERS.get(kind)
        if handler is None:
            # a lifecycle kind with no handler must NOT silently pass; log + release.
            self._log(f"{kind}: rc={rc}")
            self._set_busy(False)
            return
        handler(self, rc, text)

    # --- op completion steps (each one either chains the next _start or releases the lock) ---
    def _validate_new(self):
        """Last step of every create/clone/import: prove the new interpreter actually runs."""
        self._start("validate", envtype.verify_python_argv(
            envtype.resolve_new_python(self._new_prefix, self._new_kind)))

    def _fail_create(self):
        """F-B.2 create-failure recovery: log, release the lock, offer to delete the half-built
        env through the same guarded delete path."""
        self._log(self._t("pkg.op_failed"))
        self._set_busy(False)
        self._offer_delete_partial()

    def _done_validate(self, rc, text):
        new_py = envtype.resolve_new_python(self._new_prefix, self._new_kind)
        if rc == 0 and os.path.isfile(new_py):
            self._log(self._t("pkg.create_done"))
            self._populate_envs()
            self._select_prefix(new_py)
            self._sync_parent_picker()          # push the new env to the main-window picker
            self._set_busy(False)
        else:
            self._log(self._t("pkg.validate_failed"))
            self._log(text)
            self._set_busy(False)
            self._offer_delete_partial()        # F-B.2: validation failed -> offer cleanup

    def _done_venv_create(self, rc, text):
        if rc == 0:
            self._validate_new()
        else:
            self._fail_create()

    def _done_conda_create(self, rc, text):
        if packages.conda_result_ok(packages.parse_conda_result(text)):   # NOT rc
            self._validate_new()
        else:
            self._fail_create()

    def _done_conda_delete(self, rc, text):
        ok = packages.conda_result_ok(packages.parse_conda_result(text))
        self._log(self._t("pkg.delete_done") if ok else self._t("pkg.op_failed"))
        self._populate_envs()
        if self.env_combo.count():
            self.env_combo.setCurrentIndex(0)     # fall back to 'current'
        self._set_busy(False)

    def _done_clone_freeze(self, rc, text):
        if rc != 0:
            self._cleanup_clone_tmp()
            self._log(self._t("pkg.op_failed"))
            self._set_busy(False)
            return
        body = packages.extract_freeze_body(text)   # F-critical-1: drop "$ cmd" echo/banner
        try:
            _atomic_write_text(self._clone_tmp, body)
        except OSError as e:
            self._cleanup_clone_tmp()
            self._log(f"error: {e}")
            self._set_busy(False)
            return
        if packages.freeze_has_unportable_lines(body):
            self._log(self._t("pkg.freeze_warn"))
        self._start("venv-clone-create", packages.venv_create_argv(
            self._clone_base, self._new_prefix))

    def _done_clone_create(self, rc, text):
        if rc != 0:
            self._cleanup_clone_tmp()
            self._fail_create()
            return
        new_py = envtype.resolve_new_python(self._new_prefix, "venv")
        self._start("venv-clone-install", packages.pip_install_req_argv(
            new_py, self._clone_tmp))

    def _done_clone_install(self, rc, text):
        self._cleanup_clone_tmp()
        if rc == 0:
            self._validate_new()
        else:
            self._fail_create()

    def _done_export(self, body):
        if not body.strip():
            self._log(self._t("pkg.req_empty"))
            self._set_busy(False)
            return
        try:
            _atomic_write_text(self._export_path, body)
            self._log(self._t("pkg.req_saved", path=self._export_path))
        except OSError as e:
            self._log(f"error: {e}")
        self._set_busy(False)

    def _done_conda_export(self, rc, text):
        self._done_export(packages.extract_yaml_body(text))   # F-critical-1: strip echo/banner

    def _done_venv_export(self, rc, text):
        self._done_export(packages.extract_freeze_body(text))

    def _done_conda_import(self, rc, text):
        ok = rc == 0 or packages.conda_result_ok(packages.parse_conda_result(text))
        if ok and self._new_prefix:
            self._validate_new()
            return
        self._log(self._t("pkg.create_done") if ok else self._t("pkg.op_failed"))
        self._populate_envs()
        self._set_busy(False)

    def _done_venv_import_create(self, rc, text):
        if rc != 0:
            self._fail_create()
            return
        new_py = envtype.resolve_new_python(self._new_prefix, "venv")
        self._start("venv-import-install", packages.pip_install_req_argv(
            new_py, self._import_req))

    def _done_venv_import_install(self, rc, text):
        if rc == 0:
            self._validate_new()
        else:
            self._fail_create()

    def _done_req_install(self, rc, text):          # F-B.2: installed into the SELECTED env
        self._log(self._t("pkg.create_done") if rc == 0 else self._t("pkg.op_failed"))
        self._populate_envs()
        self._sync_parent_picker()
        self._set_busy(False)

    _DONE_HANDLERS: ClassVar[dict] = {
        "validate": _done_validate,
        "venv-create": _done_venv_create,
        "conda-create": _done_conda_create,
        "conda-clone": _done_conda_create,
        "conda-delete": _done_conda_delete,
        "venv-clone-freeze": _done_clone_freeze,
        "venv-clone-create": _done_clone_create,
        "venv-clone-install": _done_clone_install,
        "conda-export": _done_conda_export,
        "venv-export": _done_venv_export,
        "conda-import": _done_conda_import,
        "conda-import-update": _done_conda_import,
        "venv-import-create": _done_venv_import_create,
        "venv-import-install": _done_venv_import_install,
        "req-install": _done_req_install,
    }

    def _offer_delete_partial(self):
        """F-B.2 create-failure recovery: after a failed create/clone/import (or a failed
        post-op validate), offer the SAME guarded delete for the half-built env. Uses the
        delete guards (can_delete_venv/can_delete_conda), so a base/active/unsafe target is
        still refused. Called only when not busy (the failing branch already released the lock)."""
        prefix = self._new_prefix
        if not prefix:
            return
        if QtWidgets.QMessageBox.question(
                self, self._t("pkg.delete_env"),
                self._t("pkg.offer_delete_partial")) != QtWidgets.QMessageBox.Yes:
            return
        if self._new_kind == "conda":
            if not self._conda_exe:
                return
            ok, _key = envtype.can_delete_conda(
                prefix, os.path.basename(prefix.rstrip("/\\")), conda_root=self._conda_root(),
                running_prefix=sys.prefix, selected_prefix=self._active_target_prefix())
            if ok:
                self._run("conda-delete", packages.conda_env_remove_argv(
                    self._conda_exe, prefix=prefix), status="pkg.deleting")
        else:
            ok, _key = envtype.can_delete_venv(
                prefix, running_prefix=sys.prefix, base_prefix=sys.base_prefix,
                selected_prefix=self._active_target_prefix(), venv_roots=self._venv_roots(),
                project_dir=os.getcwd())
            if ok:
                self._start_delete(prefix)

    # --- venv-delete worker plumbing (used by _offer_delete_partial AND on_delete in Task 16) ---
    def _start_delete(self, target):
        # venv delete runs off-thread via _FsWorker (shutil.rmtree). rmtree is UNCANCELLABLE, so
        # b_cancel is force-disabled here (F-safety-4) - the UI must not pretend it can stop it.
        if self._lock_blocked():
            return
        self._cancelled = False                    # reset like _run: a stale True from a prior
                                                    # cancelled op must not swallow this result
        self._delete_target = target
        self._last_argv = ["rmtree", target]
        self.status.setText(self._t("pkg.deleting"))
        self._set_busy(True)
        self.b_cancel.setEnabled(False)            # rmtree cannot be cancelled - keep it disabled
        self._workers = [w for w in self._workers if w.isRunning()]
        w = _FsWorker(target, deleter=self._deleter)
        self._workers.append(w)
        w.done.connect(self._on_delete_done)
        w.start()

    def _sync_parent_picker(self):
        """Tell the main window to refresh its env picker (and mirror the current target) after a
        create/clone/import/delete, so a newly made env shows up there without a reopen."""
        fn = getattr(self.parent(), "_sync_env_picker", None)
        if callable(fn):
            fn(self.env_combo.currentData())

    def _on_delete_done(self, res):
        if self._closing:
            return
        if self._cancelled:                        # defensive: mirror _on_done (Task 16 fix)
            self._set_busy(False)                  # rmtree already ran - never strand the lock
            return
        ok, detail = res
        self._log(self._t("pkg.delete_done") if ok
                  else self._t("pkg.delete_failed", detail=detail))
        self._populate_envs()                      # mixin
        if self.env_combo.count():
            self.env_combo.setCurrentIndex(0)      # never leave the picker on a deleted prefix
        self._sync_parent_picker()                 # the deleted env must leave the main picker too
        self._set_busy(False)

    def _enable_controls(self, enabled):
        for w in (self.env_combo, self.name_edit, self.pyver_edit, self.dir_edit,
                  self.confirm_edit, self.system_site, self.upgrade_deps, self.without_pip,
                  self.import_into, self.from_history, self.no_builds, self.prune,
                  self.channels_edit):
            w.setEnabled(enabled)
        for b in self._btns:
            b.setEnabled(enabled)
        self.b_cancel.setEnabled(not enabled)
        self.progress.setVisible(not enabled)

    def _on_cancel(self):
        # the mixin sets _cancelled, cancels the PkgWorker (tree-kill), and logs pkg.cancelled;
        # the venv-delete _FsWorker is uncancellable and its b_cancel is kept disabled (Task 16).
        super()._on_cancel()
        self._cleanup_clone_tmp()             # drop the venv-clone temp requirements file

    def closeEvent(self, event):
        super().closeEvent(event)             # mixin: cancel/wait workers + release the lock
        self._cleanup_clone_tmp()             # then drop the venv-clone temp
