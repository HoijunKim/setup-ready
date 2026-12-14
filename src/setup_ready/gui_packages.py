"""The Packages dialog: pick a target environment and list / install / upgrade / uninstall
packages with pip or conda.
"""
from __future__ import annotations

import os
import sys
from typing import ClassVar

from PySide6 import QtCore, QtGui, QtWidgets

from . import envtype, packages, theme, winproc
from .gui_model import _atomic_write_text, _env_runner
from .gui_widgets import ROLE_TARGET, _btn_icon, _log_action_bar, _theme_mode, _WorkerDialogMixin
from .gui_workers import FetchWorker


class PackagesDialog(_WorkerDialogMixin, QtWidgets.QDialog):
    """General package manager: pick a target env and install / list / upgrade / uninstall
    pip packages. Reuses the streaming PkgWorker (tree-kill cancel, utf-8)."""

    table: QtWidgets.QTableWidget

    def __init__(self, lang="ko", parent=None, runner=None, auto_refresh=True, fetcher=None,
                 env_lister=None):
        super().__init__(parent)
        self.lang = lang
        self._busy = False
        self._worker = None
        self._closing = False
        self._runner = runner            # test seam for PkgWorker's subprocess
        self._fetcher = fetcher          # test seam for FetchWorker's HTTP GET
        self._workers = []               # retain workers so a finishing QThread is not GC'd
        self._pkg_btns = []
        self._curated = []
        self._i18n = []                  # (apply) callables for live retranslation
        self._conda_exe = envtype.find_conda()     # conda path (may be off-PATH), or None
        self._cancelled = False          # set by _on_cancel (b_cancel button)
        self._pending_argv = None        # REAL conda argv awaiting confirmation (dry-run preview)

        self._env_runner = _env_runner     # synchronous env-discovery seam
        # test seam for env discovery (list_registered_conda_envs): avoids a real, blocking
        # subprocess call on __init__ / every dialog reopen unless the caller opts in.
        self._env_lister = env_lister if env_lister is not None else self._default_env_lister
        self._async_env_scan = env_lister is None    # only the real conda lister goes off-thread

        self.resize(820, 780)              # room for the curated list AND the installed table
        self._build()
        self._populate_envs()
        if auto_refresh:
            self.refresh_installed()

    def _build(self):
        root = QtWidgets.QVBoxLayout(self)
        self._tr(self.setWindowTitle, "pkg.title")

        trow = QtWidgets.QHBoxLayout()
        tlab = QtWidgets.QLabel()
        self._tr(tlab.setText, "pkg.target", ":")
        trow.addWidget(tlab)
        self.env_combo = QtWidgets.QComboBox()
        self.env_combo.setSizeAdjustPolicy(                # do not demand the full python-path width
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.env_combo.setMinimumContentsLength(22)
        self.env_combo.currentIndexChanged.connect(lambda _=0: self.refresh_installed())
        trow.addWidget(self.env_combo, 1)
        b_browse = QtWidgets.QPushButton()
        self._tr(b_browse.setText, "pkg.browse")
        b_browse.clicked.connect(self.on_browse_python)
        b_browse.setProperty("secondary", "true")
        self._pkg_btns.append(b_browse)
        trow.addWidget(b_browse)
        root.addLayout(trow)

        # --- backend toolbar: force-pip override, conda channels, dry-run preview, Cancel ---
        brow = QtWidgets.QHBoxLayout()
        self.force_pip = QtWidgets.QCheckBox()
        self._tr(self.force_pip.setText, "pkg.force_pip")
        chan_lab = QtWidgets.QLabel()
        self._tr(chan_lab.setText, "pkg.channels", ":")
        self.channels_edit = QtWidgets.QLineEdit("conda-forge")
        self.dry_run = QtWidgets.QCheckBox()
        self._tr(self.dry_run.setText, "pkg.dry_run")
        self.dry_run.setChecked(True)
        self.b_cancel = QtWidgets.QPushButton()
        self._tr(self.b_cancel.setText, "pkg.cancel")
        self.b_cancel.clicked.connect(self._on_cancel)
        self.b_cancel.setEnabled(False)               # live only while an op is in flight
        brow.addWidget(self.force_pip)
        brow.addSpacing(12)                           # 'force pip' and 'channels' are separate
        for w in (chan_lab, self.channels_edit, self.dry_run, self.b_cancel):
            brow.addWidget(w)
        brow.addStretch(1)
        root.addLayout(brow)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)                  # indeterminate (pip/conda give no %)
        self.progress.setVisible(False)
        self.progress.setMaximumWidth(160)
        self.status = QtWidgets.QLabel("")            # placed in the bottom row, beside the log

        # restore persisted prefs (same QSettings the doctor window uses for its language)
        st = QtCore.QSettings("setup-ready", "setup-ready")
        self.channels_edit.setText(st.value("pkg/channels", "conda-forge", str))
        self.force_pip.setChecked(st.value("pkg/force_pip", False, bool))
        self.dry_run.setChecked(st.value("pkg/dry_run", True, bool))
        self.channels_edit.editingFinished.connect(self._save_prefs)
        self.force_pip.toggled.connect(lambda _=False: self._save_prefs())
        self.dry_run.toggled.connect(lambda _=False: self._save_prefs())

        irow = QtWidgets.QHBoxLayout()
        ilab = QtWidgets.QLabel()
        self._tr(ilab.setText, "pkg.install_label", ":")
        irow.addWidget(ilab)
        self.spec_edit = QtWidgets.QLineEdit()
        self._tr(self.spec_edit.setPlaceholderText, "pkg.install_placeholder")
        self.spec_edit.returnPressed.connect(self.on_install_spec)
        irow.addWidget(self.spec_edit, 1)
        b_inst = QtWidgets.QPushButton()
        self._tr(b_inst.setText, "pkg.install_btn")
        b_inst.setIcon(_btn_icon("install"))
        b_inst.clicked.connect(self.on_install_spec)
        self._pkg_btns.append(b_inst)
        irow.addWidget(b_inst)
        root.addLayout(irow)

        # --- PyPI search (exact-name info + web fallback) ---
        srow = QtWidgets.QHBoxLayout()
        slab = QtWidgets.QLabel()
        self._tr(slab.setText, "pkg.search_label", ":")
        srow.addWidget(slab)
        self.search_edit = QtWidgets.QLineEdit()
        self._tr(self.search_edit.setPlaceholderText, "pkg.search_placeholder")
        self.search_edit.returnPressed.connect(self.on_search_pypi)
        srow.addWidget(self.search_edit, 1)
        b_search = QtWidgets.QPushButton()
        self._tr(b_search.setText, "pkg.search_btn")
        b_search.setIcon(_btn_icon("probe"))
        b_search.clicked.connect(self.on_search_pypi)
        self._pkg_btns.append(b_search)
        srow.addWidget(b_search)
        b_searchweb = QtWidgets.QPushButton()
        self._tr(b_searchweb.setText, "pkg.search_web")
        b_searchweb.clicked.connect(self.on_search_web)
        b_searchweb.setProperty("secondary", "true")
        srow.addWidget(b_searchweb)                  # opens a browser - never blocked by _busy
        self.b_search_install = QtWidgets.QPushButton()   # installs the search hit; live on a hit
        self._tr(self.b_search_install.setText, "pkg.install_btn")
        self.b_search_install.setIcon(_btn_icon("install"))
        self.b_search_install.clicked.connect(self.on_install_search_hit)
        self.b_search_install.setEnabled(False)
        srow.addWidget(self.b_search_install)
        root.addLayout(srow)

        self.search_result = QtWidgets.QLabel("")    # shown once a search has a result to report
        self.search_result.setWordWrap(True)
        self.search_result.setProperty("muted", "true")
        self.search_result.setVisible(False)
        self._search_hit = None                      # the last parsed PyPI info dict
        root.addWidget(self.search_result)

        # --- requirements + cache + conflict-check toolbar ---
        toolrow = QtWidgets.QHBoxLayout()
        for key, slot in (("pkg.export_req", self.on_export_requirements),
                          ("pkg.install_req", self.on_install_requirements),
                          ("pkg.check", self.on_check),
                          ("pkg.cache_info", self.on_cache_info),
                          ("pkg.cache_purge", self.on_cache_purge),
                          ("pkg.copy_cmd", self.on_copy_command)):
            b = QtWidgets.QPushButton()
            self._tr(b.setText, key)
            b.setProperty("danger" if key == "pkg.cache_purge" else "secondary", "true")
            _ico = {"pkg.export_req": "export", "pkg.install_req": "import"}.get(key)
            if _ico:
                b.setIcon(_btn_icon(_ico))
            b.clicked.connect(slot)
            if key != "pkg.copy_cmd":                # copy works even mid-op (reads last argv)
                self._pkg_btns.append(b)
            toolrow.addWidget(b)
        toolrow.addStretch(1)
        root.addLayout(toolrow)
        self._last_argv = None                       # for "copy last command"

        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        cbox = QtWidgets.QGroupBox()
        self._tr(cbox.setTitle, "pkg.common")
        cl = QtWidgets.QVBoxLayout(cbox)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumHeight(120)                 # several curated rows, never a single line
        inner = QtWidgets.QWidget()
        il = QtWidgets.QVBoxLayout(inner)
        for cat_key, items in packages.CURATED_CATEGORIES:
            hdr = QtWidgets.QLabel()
            self._tr(hdr.setText, cat_key)
            hdr.setProperty("heading", "true")
            il.addWidget(hdr)
            for name, desc in items:
                r = QtWidgets.QHBoxLayout()
                cb = QtWidgets.QCheckBox(name)
                dlab = QtWidgets.QLabel(desc)
                dlab.setProperty("muted", "true")
                vlab = QtWidgets.QLabel("")
                vlab.setProperty("tone", "pass")       # installed version, in the pass color
                r.addWidget(cb)
                r.addWidget(dlab, 1)
                r.addWidget(vlab)
                il.addLayout(r)
                self._curated.append((name, cb, vlab))
        il.addStretch(1)
        scroll.setWidget(inner)
        cl.addWidget(scroll)
        b_sel = QtWidgets.QPushButton()
        self._tr(b_sel.setText, "pkg.install_selected")
        b_sel.clicked.connect(self.on_install_curated)
        self._pkg_btns.append(b_sel)
        cl.addWidget(b_sel)
        split.addWidget(cbox)

        ibox = QtWidgets.QGroupBox()
        self._tr(ibox.setTitle, "pkg.installed")
        ily = QtWidgets.QVBoxLayout(ibox)

        frow = QtWidgets.QHBoxLayout()
        self.filter_edit = QtWidgets.QLineEdit()
        self._tr(self.filter_edit.setPlaceholderText, "pkg.filter_placeholder")
        self.filter_edit.textChanged.connect(lambda _="": self._render_table())
        frow.addWidget(self.filter_edit, 1)
        b_all = QtWidgets.QPushButton()
        self._tr(b_all.setText, "pkg.select_all")
        b_all.clicked.connect(lambda: self.table.selectAll())
        b_all.setProperty("secondary", "true")
        frow.addWidget(b_all)
        ily.addLayout(frow)

        self.table = QtWidgets.QTableWidget(0, 3)
        self._i18n.append(self._set_headers)          # translated column titles, live
        self._set_headers()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(140)
        ily.addWidget(self.table)

        ihr = QtWidgets.QHBoxLayout()
        b_ref = QtWidgets.QPushButton()
        self._tr(b_ref.setText, "pkg.refresh")
        b_ref.setIcon(_btn_icon("rescan"))
        b_ref.clicked.connect(self.refresh_installed)
        b_out = QtWidgets.QPushButton()
        self._tr(b_out.setText, "pkg.outdated")
        b_out.clicked.connect(self.on_show_outdated)
        b_upout = QtWidgets.QPushButton()
        self._tr(b_upout.setText, "pkg.upgrade_outdated")
        b_upout.setIcon(_btn_icon("upgrade"))
        b_upout.clicked.connect(self.on_upgrade_outdated)
        b_det = QtWidgets.QPushButton()
        self._tr(b_det.setText, "pkg.details")
        b_det.clicked.connect(self.on_details)
        b_up = QtWidgets.QPushButton()
        self._tr(b_up.setText, "pkg.upgrade")
        b_up.setIcon(_btn_icon("upgrade"))
        b_up.clicked.connect(self.on_upgrade)
        b_un = QtWidgets.QPushButton()
        self._tr(b_un.setText, "pkg.uninstall")
        b_un.setIcon(_btn_icon("trash"))
        b_un.clicked.connect(self.on_uninstall)
        for b in (b_ref, b_out, b_upout, b_det, b_up, b_un):
            self._pkg_btns.append(b)
        for b in (b_ref, b_out, b_upout, b_det):
            b.setProperty("secondary", "true")
        b_un.setProperty("danger", "true")
        for b in (b_ref, b_out, b_upout, b_det):
            ihr.addWidget(b)
        ihr.addStretch(1)
        ihr.addWidget(b_up)
        ihr.addWidget(b_un)
        ily.addLayout(ihr)

        self.detail = QtWidgets.QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMaximumHeight(96)
        self._tr(self.detail.setPlaceholderText, "pkg.detail_placeholder")
        self.detail.setStyleSheet("font-family:Consolas,Menlo,monospace; font-size:11px;")
        ily.addWidget(self.detail)
        split.addWidget(ibox)
        split.setStretchFactor(0, 2)                 # the curated list gets real room, not one row
        split.setStretchFactor(1, 3)

        self._rows = []                              # last pip-list rows (for filter re-render)
        self._outdated = {}                          # name.lower() -> latest version
        root.addWidget(split, 1)

        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setStyleSheet("font-family:Consolas,Menlo,monospace; font-size:12px;")
        self.log.setMaximumHeight(150)
        self._tr(self.log.setPlaceholderText, "pkg.log_placeholder")
        root.addWidget(self.log)
        bottom = QtWidgets.QHBoxLayout()
        bottom.addWidget(self.status, 1)
        bottom.addWidget(self.progress)
        bottom.addWidget(_log_action_bar(self, self.log, "setup-ready-packages-log.txt"))
        root.addLayout(bottom)

    def _set_headers(self):
        self.table.setHorizontalHeaderLabels(
            [self._t(k) for k in ("pkg.col_name", "pkg.col_version", "pkg.col_latest")])

    def _python(self):
        return self.env_combo.currentData() or sys.executable

    def _target(self):
        t = self.env_combo.currentData(ROLE_TARGET)
        return t or envtype.classify_target("current", self._python(), conda_exe=self._conda_exe)

    def _backend(self):
        t = self._target()
        if getattr(self, "force_pip", None) is not None and self.force_pip.isChecked():
            return "pip"
        if t.backend != "pip" and t.conda_exe is None:      # fix F5: conda kind, no exe -> pip fallback
            return "pip"
        return t.backend

    def _save_prefs(self):
        st = QtCore.QSettings("setup-ready", "setup-ready")
        st.setValue("pkg/channels", self.channels_edit.text())
        st.setValue("pkg/force_pip", self.force_pip.isChecked())
        st.setValue("pkg/dry_run", self.dry_run.isChecked())

    # --- operations ---
    def _guard_mutating(self):
        """Hard-refuse a mutation against a base/shared env (conda base, system Python): a pip
        or conda install/uninstall/update there can break the environment itself, not just the
        packages in it. Returns False (and warns) when the CURRENT target must be refused."""
        t = self._target()
        if t.is_base or t.is_shared:
            QtWidgets.QMessageBox.warning(self, self._t("pkg.title"), self._t("pkg.warn_base"))
            return False
        return True

    def _confirm_pip_into_conda(self):
        """Ask before pip-installing into a conda-kind target (force-pip, or a conda env with
        no resolved conda/mamba exe): pip does not know about conda's package DB, so it can
        clobber conda-managed files and confuse the solver. Non-conda targets need no confirm."""
        t = self._target()
        if not t.kind.startswith("conda"):
            return True
        return QtWidgets.QMessageBox.question(
            self, self._t("pkg.title"),
            self._t("pkg.warn_pip_in_conda")) == QtWidgets.QMessageBox.Yes

    def _conda_mutate(self, kind, real_argv):
        """Dispatch a conda mutation (install/remove/update). If the dry-run preview toggle is
        on, run a "--dry-run --json" preview first and stash the REAL argv for a later
        confirm-then-apply; else apply directly. Regardless of the semantic op, the DISPATCH
        always goes out under one of two fixed kind names so ``_on_done`` can key off them:
        "conda-preview" for the preview run, and "conda-apply" for the real mutation (whether
        reached directly here or after the user confirms a rendered preview)."""
        self._pending_argv = real_argv
        if self.dry_run.isChecked():
            preview_argv = list(real_argv)
            if "--dry-run" not in preview_argv:
                preview_argv.append("--dry-run")
            self._run("conda-preview", preview_argv)
        else:
            self._run("conda-apply", real_argv)

    def on_install_spec(self):
        t, b = self._target(), self._backend()
        spec = self.spec_edit.text().strip()
        if not self._guard_mutating():
            return
        if b == "pip":
            if not packages.valid_spec(spec):
                QtWidgets.QMessageBox.warning(self, self._t("pkg.title"),
                                              self._t("pkg.invalid_spec"))
                return
            if t.kind.startswith("conda") and not self._confirm_pip_into_conda():
                return
            self._run("install", packages.pip_install_argv(self._python(), [spec], upgrade=True))
        else:
            if not packages.valid_conda_spec(spec):
                QtWidgets.QMessageBox.warning(self, self._t("pkg.title"),
                                              self._t("pkg.invalid_spec"))
                return
            self._conda_mutate("install", packages.conda_install_argv(
                t.conda_exe, [spec], name=t.name, prefix=t.prefix,
                channels=self._chan_list()))

    def on_install_curated(self):
        t, b = self._target(), self._backend()
        names = [n for (n, cb, _v) in self._curated if cb.isChecked()]
        if not self._require(names):
            return
        if not self._guard_mutating():
            return
        if b == "pip":
            if t.kind.startswith("conda") and not self._confirm_pip_into_conda():
                return
            self._run("install", packages.pip_install_argv(self._python(), names, upgrade=True))
        else:
            self._conda_mutate("install", packages.conda_install_argv(
                t.conda_exe, names, name=t.name, prefix=t.prefix,
                channels=self._chan_list()))

    def on_upgrade(self):
        t, b = self._target(), self._backend()
        names = self._selected_names()
        if not self._require(names):
            return
        if not self._guard_mutating():
            return
        if b == "pip":
            if t.kind.startswith("conda") and not self._confirm_pip_into_conda():
                return
            self._run("install", packages.pip_install_argv(self._python(), names, upgrade=True))
        else:
            self._conda_mutate("update", packages.conda_update_argv(
                t.conda_exe, names, name=t.name, prefix=t.prefix,
                channels=self._chan_list()))

    def on_uninstall(self):
        t, b = self._target(), self._backend()
        names = self._selected_names()
        if not self._require(names):
            return
        if not self._guard_mutating():
            return
        ok = QtWidgets.QMessageBox.question(
            self, self._t("pkg.uninstall"),
            self._t("pkg.confirm_uninstall", names=", ".join(names)))
        if ok != QtWidgets.QMessageBox.Yes:
            return
        if b == "pip":
            self._run("uninstall", packages.pip_uninstall_argv(self._python(), names))
        else:
            self._conda_mutate("uninstall", packages.conda_remove_argv(
                t.conda_exe, names, name=t.name, prefix=t.prefix))

    def refresh_installed(self):
        t, b = self._target(), self._backend()
        if b == "pip":
            self._run("list", packages.pip_list_argv(t.python_exe))
        else:
            self._run("conda-list", packages.conda_list_argv(
                t.conda_exe, name=t.name, prefix=t.prefix))

    # --- env picker: browse for any interpreter ---
    def on_browse_python(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, self._t("pkg.browse_python"))
        if not path:
            return
        base = os.path.basename(path).lower()
        if not (os.path.isfile(path) and base.startswith("python")):
            QtWidgets.QMessageBox.warning(self, self._t("pkg.title"),
                                          self._t("pkg.bad_python"))
            return
        for i in range(self.env_combo.count()):      # already listed -> just select it
            if self.env_combo.itemData(i) == path:
                self.env_combo.setCurrentIndex(i)
                return
        self.env_combo.addItem(f"custom: {path}  ({path})", path)
        self.env_combo.setCurrentIndex(self.env_combo.count() - 1)   # fires refresh_installed

    # --- PyPI search (exact-name info + web fallback) ---
    def on_search_pypi(self):
        q = self.search_edit.text().strip()
        if not q or self._busy:
            return
        t, b = self._target(), self._backend()
        if b != "pip":
            self._search_hit = None
            self.b_search_install.setEnabled(False)
            self._run("conda-search", packages.conda_search_argv(
                t.conda_exe, q, channels=self._chan_list()))
            return
        parent = self.parent()
        if parent is not None and getattr(parent, "_busy", False):
            self._log(self._t("pkg.doctor_busy"))
            return
        self._search_hit = None
        self.b_search_install.setEnabled(False)
        self._set_busy(True)
        self._log("$ GET " + packages.pypi_info_url(q))
        self._start_fetch(packages.pypi_info_url(q))

    def on_search_web(self):
        QtGui.QDesktopServices.openUrl(
            QtCore.QUrl(packages.pypi_search_url(self.search_edit.text())))

    def _guard_pip_mutation(self):
        """Gate for installs that always go through pip: the base/shared-env refusal plus the
        pip-into-conda confirmation, exactly as the other install paths apply them."""
        return self._guard_mutating() and self._confirm_pip_into_conda()

    def on_install_search_hit(self):
        if not self._search_hit or not self._guard_pip_mutation():
            return
        self._run("install", packages.pip_install_argv(
            self._python(), [self._search_hit["name"]], upgrade=True))

    def _start_fetch(self, url):
        self._workers = [w for w in self._workers if w.isRunning()]
        w = FetchWorker(url, fetcher=self._fetcher)
        self._workers.append(w)
        w.done.connect(self._on_fetch_done)
        w.start()

    def _on_fetch_done(self, res):
        if self._closing:
            return
        ok, text = res
        info = packages.parse_pypi_info(text) if ok else None
        self.search_result.setVisible(True)
        if info and info["name"]:
            self._search_hit = info
            self.search_result.setText(self._t(
                "pkg.search_hit", name=info["name"], version=info["version"],
                summary=info["summary"]))
        else:
            self._search_hit = None
            self.search_result.setText(
                self._t("pkg.search_miss", q=self.search_edit.text().strip()))
        self._set_busy(False)                        # re-enables Install iff there is a hit

    # --- requirements export / bulk install ---
    def on_export_requirements(self):
        if self._busy:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, self._t("pkg.save_req"), "requirements.txt")
        if not path:
            return
        self._req_path = path
        self._run("freeze", packages.pip_freeze_argv(self._python()))

    def _write_requirements(self, text):
        path = getattr(self, "_req_path", None)
        if not path:
            return
        if not text.strip():
            self._log(self._t("pkg.req_empty"))
            return
        try:
            _atomic_write_text(path, text)
            self._log(self._t("pkg.req_saved", path=path))
        except OSError as e:
            self._log(f"error: {e}")

    def on_install_requirements(self):
        if self._busy:
            return
        if not self._guard_pip_mutation():
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, self._t("pkg.open_req"))
        if not path or not os.path.isfile(path):
            return
        self._run("install", packages.pip_install_req_argv(self._python(), path))

    # --- conflict check / cache / copy ---
    def on_check(self):
        self._run("check", packages.pip_check_argv(self._python()))

    def on_cache_info(self):
        t, b = self._target(), self._backend()
        if b == "pip":
            self._run("cache", packages.pip_cache_info_argv(self._python()))
        else:
            self._run("cache", packages.conda_clean_argv(t.conda_exe, dry_run=True))

    def on_cache_purge(self):
        t, b = self._target(), self._backend()
        ok = QtWidgets.QMessageBox.question(self, self._t("pkg.cache_purge"),
                                            self._t("pkg.confirm_purge"))
        if ok != QtWidgets.QMessageBox.Yes:
            return
        if b == "pip":
            self._run("cache", packages.pip_cache_purge_argv(self._python()))
        else:
            self._run("cache", packages.conda_clean_argv(t.conda_exe))

    def on_copy_command(self):
        if not self._last_argv:
            return
        QtWidgets.QApplication.clipboard().setText(winproc.cmd_text(self._last_argv))
        self._log(self._t("pkg.copied"))

    # --- outdated + details ---
    def on_show_outdated(self):
        self._run("outdated", packages.pip_outdated_argv(self._python()))

    def on_upgrade_outdated(self):
        t, b = self._target(), self._backend()
        if not self._outdated:
            self._log(self._t("pkg.no_outdated"))
            return
        names = sorted(self._outdated.keys())
        if not self._guard_mutating():
            return
        if b == "pip":
            if t.kind.startswith("conda") and not self._confirm_pip_into_conda():
                return
            self._run("install", packages.pip_install_argv(self._python(), names, upgrade=True))
        else:
            self._conda_mutate("update", packages.conda_update_argv(
                t.conda_exe, name=t.name, prefix=t.prefix,
                channels=self._chan_list(), all=True))

    def on_details(self):
        names = self._selected_names()
        if not names:
            return
        self._run("show", packages.pip_show_argv(self._python(), names[0]))

    def _show_details(self, text):
        show = packages.parse_pip_show(text)
        if not show:
            self.detail.setPlainText((text or "").strip())
            return
        reqs = ", ".join(packages.show_requires(show)) or "-"
        lines = [
            f"{show.get('name', '')} {show.get('version', '')}".strip(),
            show.get("summary", ""),
            f"requires: {reqs}",
            f"required-by: {show.get('required-by', '') or '-'}",
            f"location: {show.get('location', '')}",
            f"home-page: {show.get('home-page', '')}",
        ]
        self.detail.setPlainText("\n".join(ln for ln in lines if ln.strip()))

    def _require(self, names):
        if not names:
            QtWidgets.QMessageBox.information(self, self._t("pkg.title"),
                                             self._t("pkg.none_selected"))
            return False
        return True

    def _selected_names(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.table.item(r, 0).text() for r in rows if self.table.item(r, 0)]

    def _run(self, kind, argv):
        if self._lock_blocked():
            return
        self._cancelled = False              # each op starts fresh (Task 10 cancel handling)
        self._last_argv = argv               # remember for "copy last command"
        self.status.setText(self._t("pkg.solving") if str(kind).startswith("conda") else "")
        self._set_busy(True)
        self._start(kind, argv)

    def _on_done(self, res):
        if self._closing:
            return
        if self._cancelled:
            self._set_busy(False)
            return
        kind, rc, text = res
        # install/uninstall (and any unlisted mutation) -> report, then refresh the list
        self._DONE_HANDLERS.get(kind, PackagesDialog._done_mutation)(self, rc, text)

    def _done_list(self, rc, text):
        self._populate_installed(text)
        self._set_busy(False)

    def _done_conda_list(self, rc, text):
        rows = packages.parse_conda_list(text)
        self._rows = packages.conda_list_to_pip_rows(rows)
        self._show_curated_versions(packages.installed_versions(self._rows))
        if packages.has_pip_packages(rows):
            self._log(self._t("pkg.mixed_env"))
        self._render_table()
        self._set_busy(False)

    def _done_conda_preview(self, rc, text):
        links, unlinks = packages.parse_conda_dry_run(packages.parse_conda_result(text))
        msg = "{}\n{}".format(
            self._t("pkg.preview_install", items=", ".join(links) or "-"),
            self._t("pkg.preview_remove", items=", ".join(unlinks) or "-"))
        argv, self._pending_argv = self._pending_argv, None
        if (QtWidgets.QMessageBox.question(self, self._t("pkg.preview_plan"), msg)
                == QtWidgets.QMessageBox.Yes and argv is not None):
            self._start("conda-apply", argv)      # keep _busy; apply for real
        else:
            self._set_busy(False)

    def _done_conda_apply(self, rc, text):
        ok = packages.conda_result_ok(packages.parse_conda_result(text))
        self._log(self._t("remedy.done") if ok else self._t("pkg.op_failed"))
        t = self._target()
        self._start("conda-list", packages.conda_list_argv(
            t.conda_exe, name=t.name, prefix=t.prefix))

    def _done_conda_search(self, rc, text):
        hits = packages.parse_conda_search(text)
        self.search_result.setVisible(True)
        if hits:
            name = next(iter(hits))
            latest = hits[name][0]["version"] if hits[name] else "?"
            self.search_result.setText(f"{name} {latest} (conda)")
        else:
            self.search_result.setText(self._t("pkg.not_on_conda"))
        self._set_busy(False)

    def _done_outdated(self, rc, text):
        out = packages.parse_pip_list(text)      # [{name,version(latest)}]
        self._outdated = {p["name"].lower(): p["version"] for p in out}
        if not self._outdated:
            self._log(self._t("pkg.no_outdated"))
        self._render_table()
        self._set_busy(False)

    def _done_show(self, rc, text):
        self._show_details(text)
        self._set_busy(False)

    def _done_log(self, rc, text):
        self._log(text.strip() or f"(rc={rc})")
        self._set_busy(False)

    def _done_freeze(self, rc, text):
        self._write_requirements(text)
        self._set_busy(False)

    def _done_mutation(self, rc, text):
        self._log(self._t("remedy.done") if rc == 0 else self._t("remedy.failed", rc=rc))
        self._start("list", packages.pip_list_argv(self._python()))

    _DONE_HANDLERS: ClassVar[dict] = {
        "list": _done_list,
        "conda-list": _done_conda_list,
        "conda-preview": _done_conda_preview,
        "conda-apply": _done_conda_apply,
        "conda-search": _done_conda_search,
        "outdated": _done_outdated,
        "show": _done_show,
        "check": _done_log,
        "cache": _done_log,
        "freeze": _done_freeze,
    }

    def _show_curated_versions(self, inst):
        for name, _cb, vlab in self._curated:
            vlab.setText(inst.get(name.lower(), ""))

    def _populate_installed(self, text):
        self._rows = packages.parse_pip_list(text)   # keep for filter re-render
        self._show_curated_versions(packages.installed_versions(self._rows))
        self._render_table()

    def _render_table(self):
        rows = packages.filter_rows(self._rows, self.filter_edit.text())
        self.table.setRowCount(len(rows))
        app = QtWidgets.QApplication.instance()
        stale = QtGui.QColor(theme.status_color("warn", _theme_mode(app) if app else "light"))
        for i, p in enumerate(rows):
            latest = self._outdated.get(p["name"].lower(), "")
            cells = [p["name"], p["version"], latest]
            for c, val in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(val)
                if latest:                           # highlight outdated rows
                    it.setForeground(QtGui.QBrush(stale))
                self.table.setItem(i, c, it)

    def _enable_controls(self, enabled):
        for w in (self.env_combo, self.spec_edit, self.search_edit, self.filter_edit,
                  self.force_pip, self.channels_edit, self.dry_run):
            w.setEnabled(enabled)
        for b in self._pkg_btns:
            b.setEnabled(enabled)
        for _n, cb, _v in self._curated:
            cb.setEnabled(enabled)
        # the search-hit Install button is only enabled when there is a hit AND we are idle
        self.b_search_install.setEnabled(enabled and self._search_hit is not None)
        self.b_cancel.setEnabled(not enabled)          # Cancel is live only while busy
        self.progress.setVisible(not enabled)
