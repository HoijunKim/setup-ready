"""Desktop GUI (PySide6) for ``setup-ready`` - a view + remediation shell over the engine.

The health checks are not reimplemented: ``doctor.build_report()`` returns the same
``HealthReport`` the CLI renders. This module holds the main window and the entry point; it turns
the report into a multi-pane Qt window, offers per-check remediation actions (from
:mod:`setup_ready.remedies`), and speaks Korean or English (from :mod:`setup_ready.i18n`).

Layout of the GUI package modules:

  * :mod:`setup_ready.gui_model`    - pure view-model + process helpers (no PySide6)
  * :mod:`setup_ready.gui_workers`  - QThread workers (scan, streamed subprocess, fetch, delete)
  * :mod:`setup_ready.gui_widgets`  - shared dialog mixin, log actions, badges, theme/icons
  * :mod:`setup_ready.gui_packages` - the Packages dialog
  * :mod:`setup_ready.gui_envs`     - the Environments dialog

The pure helpers are re-exported here and import without a display; the Qt classes exist only
when PySide6 is installed, and ``main()`` degrades cleanly with an install hint otherwise.
"""
from __future__ import annotations

import json
import os
import sys

from . import i18n, profiles, remedies
from .gui_model import (  # noqa: F401 - re-exported: the GUI's public pure API
    STATUS_SEV,
    STATUS_TAG,
    _atomic_write_text,
    _env_runner,
    _find_py312,
    _rmtree_venv,
    _terminate_tree,
    feature_badges,
    fix_plan,
    missing_dist_names,
    remedy_cmd_text,
    report_rows,
    row_detail,
    row_hint,
    row_title,
    rows_by_category,
    summary_counts,
    summary_line,
    verdict_key,
    verdict_text,
)
from .health import Status

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    _HAVE_QT = True
except ImportError:  # pragma: no cover - exercised only where PySide6 is absent
    _HAVE_QT = False


if _HAVE_QT:

    from . import envtype, packages  # noqa: F401 - module seams patched by the tests
    from .gui_envs import EnvironmentsDialog
    from .gui_packages import PackagesDialog
    from .gui_widgets import (  # noqa: F401 - re-exported
        ROLE_LABEL,
        ROLE_TARGET,
        _app_icon,
        _apply_theme,
        _badge,
        _btn_icon,
        _BusyOverlay,
        _check_by_name,
        _clear_layout,
        _esc,
        _log_action_bar,
        _log_clear,
        _log_copy,
        _log_save,
        _now,
        _render_svg,
        _StatTile,
        _status_pixmap,
        _svg_icon,
        _theme_mode,
        _WorkerDialogMixin,
        env_label,
    )
    from .gui_workers import (  # noqa: F401 - re-exported
        CheckWorker,
        FetchWorker,
        PkgWorker,
        RemedyWorker,
        TestWorker,
        _EnvScanWorker,
        _FsWorker,
    )

    class DoctorWindow(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.report = None
            self._worker = None
            self._remedy = None
            self._test = None
            self._closing = False
            self._busy = False
            self._scan_state = "idle"       # idle | scanning | working (drives lbl_scan)
            self._scan_failed = False       # last scan raised -> keep a failure banner
            self._last_scan_t = None
            self._sev_filter = None         # a stat-tile filters rows to one Status; None = show all
            self._remedy_btns = []          # remedy + test buttons, disabled while busy
            self._test_results = {}         # test id -> (ok_or_none, detail), persist across scans
            self._test_queue = []           # pending self-tests (Run all runs them serially)
            self._pkg_dialog = None         # the general package-manager dialog (kept referenced)
            self._env_dialog = None         # the environment-lifecycle dialog (kept referenced)
            self._retain = []               # keep finished workers referenced (no mid-finish GC)
            self._settings = QtCore.QSettings("setup-ready", "setup-ready")
            self.lang = self._settings.value("lang", "ko")
            if self.lang not in i18n.LANGS:
                self.lang = "ko"
            self._env = envtype.detect_environment()   # where installs land (conda/venv/system)
            self._conda_exe = envtype.find_conda()     # conda path (may be off-PATH), or None
            self._profile = profiles.get(              # use-case lens over the scan + tests
                QtCore.QSettings("setup-ready", "setup-ready").value("ui/profile", profiles.DEFAULT))
            self.resize(1040, 680)
            self.setMinimumSize(900, 600)              # keep both panes usable, never crushed
            geo = self._settings.value("ui/geometry")
            if isinstance(geo, (QtCore.QByteArray, bytes)):   # a corrupt value must not block start
                self.restoreGeometry(geo)              # reopen where the user left the window

            self._build_actions()
            self._build_menu()
            self._build_toolbar()
            self._build_central()
            self._build_statusbar()
            self._retranslate()
            self._apply_action_icons()
            self._connect_os_theme()

        _ACTION_ICONS = (("act_rescan", "rescan"), ("act_probe", "probe"), ("act_fixall", "fix"),
                         ("act_packages", "packages"), ("act_environments", "environments"),
                         ("act_export", "export"), ("act_problems", "problems"), ("act_about", "about"),
                         ("act_theme_auto", "auto"), ("act_theme_light", "sun"),
                         ("act_theme_dark", "moon"))

        def _apply_action_icons(self):
            """(Re)color the toolbar action icons with the current mode's text color. Called at build
            and on an OS light/dark switch so the vector icons stay legible in both themes."""
            from . import icons, theme
            app = QtWidgets.QApplication.instance()
            col = theme.token("text", _theme_mode(app) if app is not None else "light")
            for attr, name in self._ACTION_ICONS:
                getattr(self, attr).setIcon(_svg_icon(name, col))
            self._lang_btn.setIcon(_svg_icon("language", col))
            # the theme button shows the CURRENT mode (sun=light, moon=dark); recolored on every switch
            self._theme_btn.setIcon(_svg_icon("moon" if _theme_mode(app) == "dark" else "sun", col))
            self._env_pick_icon.setPixmap(_render_svg(icons.svg("environments", col), 16))

        def _connect_os_theme(self):
            # re-apply the theme when the OS flips light/dark. Uses the styleHints signal (OS-level),
            # not changeEvent, so our own setPalette does not re-trigger it into a loop.
            app = QtWidgets.QApplication.instance()
            if app is None:
                return

            def _retheme(_s=None):
                _apply_theme(app)
                self._apply_action_icons()
                self._retint()                           # rows + tiles + dialog tables too

            try:
                app.styleHints().colorSchemeChanged.connect(_retheme)
            except (AttributeError, RuntimeError):
                pass                                     # older Qt: no live switch, still themed once

        # --- construction ---
        def _t(self, key, **fmt):
            return i18n.tr(key, self.lang, **fmt)

        def _build_actions(self):
            def mk():
                return QtGui.QAction(self)

            self.act_rescan = mk()
            self.act_rescan.setShortcut(QtGui.QKeySequence("F5"))
            self.act_rescan.triggered.connect(self.rescan)
            self.act_probe = mk()
            self.act_probe.setCheckable(True)
            self.act_probe.toggled.connect(lambda _=False: self.rescan())
            self.act_fixall = mk()
            self.act_fixall.triggered.connect(self.on_fix_all)
            self.act_export = mk()
            self.act_export.setShortcut(QtGui.QKeySequence("Ctrl+S"))
            self.act_export.triggered.connect(self.on_export)
            self.act_problems = mk()
            self.act_problems.setCheckable(True)
            self.act_problems.toggled.connect(self._on_problems_toggled)
            self.act_packages = mk()
            self.act_packages.triggered.connect(self._open_packages)
            self.act_environments = mk()
            self.act_environments.triggered.connect(self._open_environments)
            self.act_quit = mk()
            self.act_quit.setShortcut(QtGui.QKeySequence("Ctrl+Q"))
            self.act_quit.triggered.connect(self.close)
            self.act_about = mk()
            self.act_about.triggered.connect(self.on_about)
            self.act_lang_en = mk()
            self.act_lang_en.setCheckable(True)
            self.act_lang_en.triggered.connect(lambda: self.set_lang("en"))
            self.act_lang_ko = mk()
            self.act_lang_ko.setCheckable(True)
            self.act_lang_ko.triggered.connect(lambda: self.set_lang("ko"))
            grp = QtGui.QActionGroup(self)
            grp.addAction(self.act_lang_en)
            grp.addAction(self.act_lang_ko)
            (self.act_lang_ko if self.lang == "ko" else self.act_lang_en).setChecked(True)

            # Theme override (auto / light / dark), persisted; 'auto' follows the OS color scheme.
            self.act_theme_auto = mk()
            self.act_theme_light = mk()
            self.act_theme_dark = mk()
            self._theme_acts = {"auto": self.act_theme_auto, "light": self.act_theme_light,
                                "dark": self.act_theme_dark}
            tgrp = QtGui.QActionGroup(self)
            for _k, _a in self._theme_acts.items():
                _a.setCheckable(True)
                tgrp.addAction(_a)
                _a.triggered.connect(lambda _=False, k=_k: self._set_theme(k))
            _cur = QtCore.QSettings("setup-ready", "setup-ready").value("ui/theme", "auto")
            self._theme_acts.get(_cur, self.act_theme_auto).setChecked(True)

        def _build_menu(self):
            mb = self.menuBar()
            self.menu_file = mb.addMenu("")
            self.menu_file.addAction(self.act_export)
            self.menu_file.addAction(self.act_packages)
            self.menu_file.addAction(self.act_environments)
            self.menu_file.addSeparator()
            self.menu_file.addAction(self.act_quit)
            self.menu_view = mb.addMenu("")
            self.menu_view.addAction(self.act_rescan)
            self.menu_view.addAction(self.act_probe)
            self.menu_view.addAction(self.act_problems)
            self.menu_view.addSeparator()
            self.menu_theme = self.menu_view.addMenu("")
            for _a in (self.act_theme_auto, self.act_theme_light, self.act_theme_dark):
                self.menu_theme.addAction(_a)
            self.menu_lang = mb.addMenu("")
            self.menu_lang.addAction(self.act_lang_en)
            self.menu_lang.addAction(self.act_lang_ko)
            self.menu_help = mb.addMenu("")
            self.menu_help.addAction(self.act_about)

        def _build_toolbar(self):
            tb = QtWidgets.QToolBar()
            tb.setMovable(False)
            tb.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly)   # icon toolbar (text -> tooltip); the
            tb.setIconSize(QtCore.QSize(20, 20))                  # verbose labels would crowd the picker
            self.addToolBar(tb)
            tb.addAction(self.act_rescan)
            tb.addAction(self.act_probe)
            tb.addSeparator()
            tb.addAction(self.act_fixall)
            tb.addAction(self.act_packages)
            tb.addAction(self.act_environments)
            tb.addAction(self.act_export)
            tb.addSeparator()
            tb.addAction(self.act_problems)
            _pb = tb.widgetForAction(self.act_problems)
            if _pb is not None:                          # a labeled toggle, not the picker's caption
                _pb.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
            tb.addSeparator()
            self.profile_picker = QtWidgets.QComboBox()  # use-case lens: AI/training/labeling/...
            self.profile_picker.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
            self.profile_picker.setMaximumWidth(170)
            for _p in profiles.PROFILES:
                self.profile_picker.addItem(self._t(_p.label_key), _p.id)
            i = self.profile_picker.findData(self._profile.id)
            if i >= 0:
                self.profile_picker.setCurrentIndex(i)
            self.profile_picker.currentIndexChanged.connect(self._on_profile_picked)
            tb.addWidget(self.profile_picker)
            spacer = QtWidgets.QWidget()                 # push the env picker + language to the right
            spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
            tb.addWidget(spacer)
            self._env_pick_icon = QtWidgets.QLabel()     # signals the combo is an environment picker
            self._env_pick_icon.setFixedSize(18, 18)
            tb.addWidget(self._env_pick_icon)
            self.env_picker = QtWidgets.QComboBox()      # choose the target env from the top bar
            self.env_picker.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            self.env_picker.setMinimumContentsLength(12)
            self.env_picker.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
            self.env_picker.setMaximumWidth(230)         # never let it expand across the toolbar
            self.env_picker.currentIndexChanged.connect(self._on_env_picked)
            tb.addWidget(self.env_picker)
            tb.addSeparator()
            self._theme_btn = QtWidgets.QToolButton()    # the theme menu (auto/light/dark) on the top bar
            self._theme_btn.setMenu(self.menu_theme)     # the menubar is hidden, so surface it here
            self._theme_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
            self._theme_btn.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly)   # sun/moon by current mode
            tb.addWidget(self._theme_btn)
            self._lang_btn = QtWidgets.QToolButton()     # the language menu, on the single top bar
            self._lang_btn.setMenu(self.menu_lang)
            self._lang_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
            self._lang_btn.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly)   # globe; name in tooltip
            tb.addWidget(self._lang_btn)
            tb.addAction(self.act_about)
            self._toolbar = tb
            # single top bar: the toolbar IS the header, so the separate menubar row is hidden (its
            # menus stay populated for retranslate + as the language button's dropdown).
            self.menuBar().setVisible(False)
            # the hidden menubar no longer carries the menu-only actions' shortcuts; the window does
            self.addActions([self.act_quit, self.act_export])
            self._populate_env_picker()

        _TILE_SPECS = (("pass", "ok", "stat.pass", Status.OK),
                       ("warn", "warn", "stat.warn", Status.WARN),
                       ("fail", "fail", "stat.fail", Status.FAIL),
                       ("info", "info", "stat.info", Status.INFO))

        def _mode(self):
            app = QtWidgets.QApplication.instance()
            return _theme_mode(app) if app is not None else "light"

        def _set_theme(self, mode):
            """Apply a theme override (auto/light/dark), persist it, and repaint the whole view."""
            QtCore.QSettings("setup-ready", "setup-ready").setValue("ui/theme", mode)
            self._theme_acts.get(mode, self.act_theme_auto).setChecked(True)   # keep the menu in sync
            app = QtWidgets.QApplication.instance()
            if app is not None:
                _apply_theme(app)                        # app-wide palette + qss for the new mode
            self._apply_action_icons()                   # recolor the vector icons for the new mode
            self._apply_status_icons()
            self._retint()

        def _retint(self):
            """Redraw the mode-specific DRAWN pixmaps (stat-tile icons) and re-render the rows, so a
            theme switch fully repaints - not just the qss-styled chrome."""
            from . import theme
            m = self._mode()
            for _sev, _tile in getattr(self, "_tiles", {}).items():
                _tile.icon.setPixmap(_status_pixmap(_sev, theme.status_color(_sev, m), 16))
            self._rerender()
            if self._pkg_dialog is not None:             # its outdated-row color is mode-specific
                self._pkg_dialog._render_table()

        def _populate_env_picker(self):
            """Fill the top-bar env picker with the available target envs, preserving the selection.
            The default role holds the python-exe (same contract as the dialog pickers)."""
            prev = self.env_picker.currentData() if self.env_picker.count() else None
            self.env_picker.blockSignals(True)
            self.env_picker.clear()
            for label, py in envtype.list_target_pythons():
                self.env_picker.addItem(env_label(label, self.lang), py)
                self.env_picker.setItemData(self.env_picker.count() - 1, py, QtCore.Qt.ToolTipRole)
                self.env_picker.setItemData(self.env_picker.count() - 1, label, ROLE_LABEL)
            if prev is not None:
                for i in range(self.env_picker.count()):
                    if self.env_picker.itemData(i) == prev:
                        self.env_picker.setCurrentIndex(i)
                        break
            self.env_picker.blockSignals(False)

        def _selected_python(self):
            return (self.env_picker.currentData() if self.env_picker.count() else None) or sys.executable

        def _scan_target(self):
            """The interpreter the health scan probes: the top-bar selection, or None to let
            doctor.build_report auto-resolve (frozen) / probe the running interpreter (source).
            Never returns the frozen app itself (build_report also coerces sys.executable to None)."""
            py = self.env_picker.currentData() if self.env_picker.count() else None
            return None if py == sys.executable else py

        def _install_target(self):
            """The interpreter pip remedies install INTO: the scanned/picked target, else the
            running interpreter - but NEVER the frozen app binary (not a Python; installing there
            would relaunch the app instead of installing). None -> remedies suppress pip actions."""
            return self._scan_target() or (None if getattr(sys, "frozen", False) else sys.executable)

        def _sync_env_picker(self, py=None):
            """Refresh the top-bar picker after the Environments dialog created/deleted an env, and
            mirror its current target. blockSignals so mirroring does not loop back into the dialogs."""
            self._populate_env_picker()
            if py:
                self.env_picker.blockSignals(True)
                for i in range(self.env_picker.count()):
                    if self.env_picker.itemData(i) == py:
                        self.env_picker.setCurrentIndex(i)
                        break
                self.env_picker.blockSignals(False)

        def _on_env_picked(self, _i):
            py = self._selected_python()
            for d in self._dialogs():                    # keep an open dialog's target in sync
                if d.isVisible():
                    d.select_python(py)
            self._update_target_label()
            self.rescan()                                # re-scan the newly chosen interpreter

        def _on_profile_picked(self, _i):
            pid = self.profile_picker.currentData() or profiles.DEFAULT
            self._profile = profiles.get(pid)
            QtCore.QSettings("setup-ready", "setup-ready").setValue("ui/profile", pid)
            self._rerender()                             # re-view: narrow rows + tests to the use case

        def _update_target_label(self):
            """Status-bar target reflects the interpreter the scan probes (the top-bar pick), not
            the frozen app's own sys.executable."""
            if hasattr(self, "lbl_target"):
                exe = self._scan_target() or sys.executable
                full = self._t("status.target", exe=exe)
                self.lbl_target.setText(self.lbl_target.fontMetrics().elidedText(
                    full, QtCore.Qt.ElideMiddle, 380))   # long paths must not crowd the bar
                self.lbl_target.setToolTip(exe)

        def _build_dashboard(self, root):
            from . import theme
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(10)
            self._tiles = {}
            mode = self._mode()
            for sev, _ck, cap_key, status in self._TILE_SPECS:
                tile = _StatTile(sev, self._t(cap_key),
                                 lambda s=status: self._toggle_sev_filter(s))   # every tile filters
                tile.icon.setPixmap(_status_pixmap(sev, theme.status_color(sev, mode), 16))
                self._tiles[sev] = tile
                row.addWidget(tile)
            root.addLayout(row)

        def _on_problems_toggled(self, checked):
            if checked:
                self._sev_filter = None                  # 'problems only' clears a per-severity filter
            self._rerender()

        def _toggle_sev_filter(self, status):
            """Click a stat tile to show ONLY that severity's rows; click the active tile again to
            clear. Mutually exclusive with the 'problems only' toolbar toggle."""
            self._sev_filter = None if self._sev_filter == status else status
            if self._sev_filter is not None and self.act_problems.isChecked():
                self.act_problems.setChecked(False)      # fires toggled -> render; else render below
                return
            self._rerender()

        def _refresh_tile_active(self):
            for sev, _ck, _cap, status in self._TILE_SPECS:
                tile = self._tiles[sev]
                tile.setProperty("active", "true" if self._sev_filter == status else "false")
                tile.style().unpolish(tile)
                tile.style().polish(tile)

        def _apply_status_icons(self):
            from . import theme
            mode = self._mode()
            for sev, tile in getattr(self, "_tiles", {}).items():
                tile.icon.setPixmap(_status_pixmap(sev, theme.status_color(sev, mode), 16))

        def _set_verdict_sev(self, sev):
            self.verdict_card.setProperty("sev", sev)
            self.verdict_card.style().unpolish(self.verdict_card)
            self.verdict_card.style().polish(self.verdict_card)

        def _update_dashboard(self):
            if not getattr(self, "_tiles", None) or self.report is None:
                return
            c = summary_counts(self.report)
            for sev, ck, _cap, _st in self._TILE_SPECS:
                self._tiles[sev].set_count(c[ck])
            self._refresh_tile_active()

        def _build_central(self):
            central = QtWidgets.QWidget()
            self.setCentralWidget(central)
            root = QtWidgets.QVBoxLayout(central)

            self.verdict_card = QtWidgets.QFrame()
            self.verdict_card.setObjectName("verdictCard")
            vlay = QtWidgets.QHBoxLayout(self.verdict_card)
            vlay.setContentsMargins(14, 6, 8, 6)
            vlay.setSpacing(8)
            self.verdict = QtWidgets.QLabel("")
            self.verdict.setStyleSheet("font-size:15px; font-weight:bold; background:transparent;")
            self.verdict.setWordWrap(True)
            vlay.addWidget(self.verdict, 1)
            # one header row: verdict, then the per-feature readiness badges, then the fix-all CTA
            self.lbl_features = QtWidgets.QLabel("")
            self.lbl_features.setProperty("muted", "true")
            vlay.addWidget(self.lbl_features)
            self._feat_box = QtWidgets.QHBoxLayout()   # badges only; the label persists
            self._feat_box.setSpacing(6)
            vlay.addLayout(self._feat_box)
            self.btn_fixall = QtWidgets.QPushButton()  # labeled twin of the toolbar wrench
            self.btn_fixall.clicked.connect(self.on_fix_all)
            self.btn_fixall.setVisible(False)          # only while something needs fixing
            vlay.addWidget(self.btn_fixall)
            root.addWidget(self.verdict_card)
            self._set_verdict_sev("scanning")

            self._build_dashboard(root)

            split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
            split.setChildrenCollapsible(False)        # neither pane can be dragged shut
            self.scroll = QtWidgets.QScrollArea()
            self.scroll.setWidgetResizable(True)
            self.scroll.setMinimumWidth(460)
            self._body = QtWidgets.QWidget()
            self._body_lay = QtWidgets.QVBoxLayout(self._body)
            self._body_lay.addStretch(1)
            self.scroll.setWidget(self._body)
            self._busy_overlay = _BusyOverlay(self.scroll)   # spinner over the report pane while scanning
            split.addWidget(self.scroll)

            self.activity_box = QtWidgets.QGroupBox("")
            self.activity_box.setMinimumWidth(320)
            act_lay = QtWidgets.QVBoxLayout(self.activity_box)
            self.log = QtWidgets.QPlainTextEdit()
            self.log.setReadOnly(True)
            self.log.setStyleSheet("font-family:Consolas,Menlo,monospace; font-size:12px;")
            act_lay.addWidget(self.log)
            act_lay.addWidget(_log_action_bar(self, self.log, "setup-ready-log.txt"))
            split.addWidget(self.activity_box)
            split.setStretchFactor(0, 3)
            split.setStretchFactor(1, 2)
            split.setSizes([560, 360])
            root.addWidget(split, 1)

        def _build_statusbar(self):
            self.lbl_scan = QtWidgets.QLabel("")
            self.statusBar().addWidget(self.lbl_scan)
            self.lbl_env = QtWidgets.QLabel("")        # active environment (conda/venv/system)
            self.lbl_env.setToolTip(self._env.prefix)
            self.statusBar().addPermanentWidget(self.lbl_env)
            self.lbl_target = QtWidgets.QLabel("")
            self._update_target_label()
            self.statusBar().addPermanentWidget(self.lbl_target)
            self.lbl_credit = QtWidgets.QLabel(i18n.tr("app.credit", self.lang))
            self.lbl_credit.setProperty("muted", "true")
            self.lbl_credit.setStyleSheet("padding:0 6px;")
            self.statusBar().addPermanentWidget(self.lbl_credit)

        # --- i18n ---
        def set_lang(self, lang):
            if lang not in i18n.LANGS or lang == self.lang:
                return
            self.lang = lang
            self._settings.setValue("lang", lang)
            (self.act_lang_ko if lang == "ko" else self.act_lang_en).setChecked(True)
            self._retranslate()

        def _retranslate(self):
            self.setWindowTitle(self._t("app.title"))
            self.menu_file.setTitle(self._t("menu.file"))
            self.menu_view.setTitle(self._t("menu.view"))
            self.menu_lang.setTitle(self._t("menu.language"))
            self.menu_help.setTitle(self._t("menu.help"))
            self._lang_btn.setText(self._t("menu.language"))   # language button on the single top bar
            self._lang_btn.setToolTip(self._t("menu.language"))
            self._theme_btn.setToolTip(self._t("menu.theme"))  # icon-only theme button on the top bar
            self.env_picker.setToolTip(self._t("env.target_tip"))
            self._env_pick_icon.setToolTip(self._t("env.target_tip"))
            self.profile_picker.setToolTip(self._t("profile.tip"))
            for _i in range(self.profile_picker.count()):
                self.profile_picker.setItemText(
                    _i, self._t(profiles.get(self.profile_picker.itemData(_i)).label_key))
            for _sev, _ck, _cap, _st in self._TILE_SPECS:
                self._tiles[_sev].set_caption(self._t(_cap))
                self._tiles[_sev].setToolTip(self._t("stat.tip"))
            self.btn_fixall.setText(self._t("action.fixall"))
            for _b, _key in getattr(self, "_log_action_btns", []):
                _b.setText(self._t(_key))
            self.act_rescan.setText(self._t("action.rescan"))
            self.act_probe.setText(self._t("action.probe"))
            self.act_fixall.setText(self._t("action.fixall"))
            self.act_export.setText(self._t("action.export"))
            self.act_problems.setText(self._t("action.problems"))
            self.act_quit.setText(self._t("action.quit"))
            self.act_about.setText(self._t("action.about"))
            self.act_packages.setText(self._t("action.packages"))
            self.act_environments.setText(self._t("action.environments"))
            self.act_lang_en.setText(self._t("lang.en"))
            self.act_lang_ko.setText(self._t("lang.ko"))
            self.menu_theme.setTitle(self._t("menu.theme"))
            self.act_theme_auto.setText(self._t("theme.auto"))
            self.act_theme_light.setText(self._t("theme.light"))
            self.act_theme_dark.setText(self._t("theme.dark"))
            for _a in (self.act_rescan, self.act_probe, self.act_fixall, self.act_export,
                       self.act_problems, self.act_packages, self.act_environments, self.act_about):
                _sc = _a.shortcut().toString(QtGui.QKeySequence.NativeText)
                _a.setToolTip(f"{_a.text()} ({_sc})" if _sc else _a.text())   # icon-only: say it
            self.lbl_features.setText(self._t("features.title") + ":")
            self.activity_box.setTitle(self._t("activity.title"))
            self.log.setPlaceholderText(self._t("log.placeholder"))
            _m, _k = self._env.manager, self._env.kind
            self.lbl_env.setText(self._t("status.env", name=_m if _m == _k else f"{_m} ({_k})"))
            self._update_target_label()
            for _i in range(self.env_picker.count()):    # relabel only: no re-scan, same pick
                _raw = self.env_picker.itemData(_i, ROLE_LABEL)
                if _raw:
                    self.env_picker.setItemText(_i, env_label(_raw, self.lang))
            self.lbl_credit.setText(self._t("app.credit"))
            self._update_scan_label()
            for d in self._dialogs():
                if d.isVisible():
                    d.retranslate(self.lang)             # keep every open dialog in sync
            if self.report is not None:
                self.render()
            elif self._scan_failed:                      # first-scan failure has no report to render
                self.verdict.setText(self._t("verdict.scan_failed"))

        # --- scanning ---
        def rescan(self):
            # refuse while the Packages dialog is pip-mutating this interpreter: an in-process
            # scan (imports numpy/cv2, reads dist-info) racing pip could crash or misreport.
            if (self._worker is not None and self._worker.isRunning()) or self._dialog_busy():
                return
            self._scan_state = "scanning"
            self.verdict.setText(self._t("status.scanning"))
            self._set_verdict_sev("scanning")
            self._set_busy(True)
            self._busy_overlay.start(self._t("status.scanning"))   # spinner over the report pane
            self._worker = CheckWorker(probe=self.act_probe.isChecked(),
                                       target_python=self._scan_target())
            self._retain_worker(self._worker)
            self._worker.done.connect(self._on_report)
            self._worker.failed.connect(self._on_fail)
            self._worker.start()

        def _on_report(self, report):
            if self._closing:
                return
            self._busy_overlay.stop()
            self.report = report
            self._last_scan_t = _now()
            self._scan_state = "idle"
            self._scan_failed = False
            self.render()
            self._set_busy(False)

        def _on_fail(self, msg):
            if self._closing:
                return
            self._busy_overlay.stop()
            self._log(f"scan error: {msg}")
            self._scan_state = "idle"
            self._scan_failed = True         # persisted so a re-render keeps the failure banner
            if self.report is not None:
                self.render()                # verdict + rows reflect the failure, translated
            else:
                self.verdict.setText(self._t("verdict.scan_failed"))
            self._set_busy(False)

        def _set_busy(self, busy):
            # a single persisted flag: render() re-applies it to freshly-built remedy buttons,
            # and the language actions are disabled too, so a language switch mid-scan cannot
            # re-enable a remedy button and let a RemedyWorker start next to the CheckWorker.
            self._busy = busy
            for a in (self.act_rescan, self.act_probe, self.act_fixall, self.act_export,
                      self.act_problems, self.act_lang_en, self.act_lang_ko, self.act_packages,
                      self.act_environments):
                a.setEnabled(not busy)
            # keep every open dialog's controls in lockstep, so a dialog pip/conda op cannot run
            # concurrently with a remedy pip install into the same interpreter (env corruption).
            for d in self._dialogs():
                if d.isVisible():
                    d.set_external_busy(busy)
            for b in self._remedy_btns:
                b.setEnabled(not busy)
            self.btn_fixall.setEnabled(not busy)
            self._update_scan_label()

        def _update_scan_label(self):
            if self._scan_state == "scanning":
                self.lbl_scan.setText(self._t("status.scanning"))
            elif self._scan_state == "working":
                self.lbl_scan.setText(self._t("status.working"))
            elif self._scan_failed:
                self.lbl_scan.setText(self._t("verdict.scan_failed"))
            elif self._last_scan_t:
                self.lbl_scan.setText(self._t("status.lastscan", t=self._last_scan_t))
            else:
                self.lbl_scan.setText("")

        # --- rendering ---
        def _rerender(self):
            if self.report is not None:
                self.render()

        def render(self):
            if self.report is None:
                return
            self._render_badges()
            _clear_layout(self._body_lay)
            self._remedy_btns = []
            problems_only = self.act_problems.isChecked()
            if not problems_only and self._sev_filter is None:   # self-tests only in the full view
                vbox = self._verify_group()
                if vbox is not None:
                    self._body_lay.addWidget(vbox)
            shown_any = self._render_rows(problems_only, self._sev_filter)
            if not shown_any and not self._scan_failed:  # friendly empty state (problems-only)
                from . import theme
                ok = QtWidgets.QLabel(self._t("empty.noproblems"))
                ok.setStyleSheet(f"color:{theme.status_color('pass', self._mode())}; "
                                 "padding:12px; font-weight:bold;")
                self._body_lay.addWidget(ok)
            self._body_lay.addStretch(1)                 # trailing stretch -> boxes top-align
            self._update_dashboard()
            self._render_verdict()
            # the CTA follows the profile, like on_fix_all's plan: only rows this use case shows
            self.btn_fixall.setVisible(not self._scan_failed and any(
                r["status"] in (Status.WARN, Status.FAIL)
                for cat, rows in rows_by_category(self.report).items() for r in rows
                if profiles.shows(self._profile, cat, r.get("feature"))))

        def _render_badges(self):
            _clear_layout(self._feat_box)                # only the badges, never the label
            for feat, status in feature_badges(self.report):
                if not profiles.shows(self._profile, "dependencies", feat):
                    continue                             # only the current use case's feature badges
                tag = "READY" if status is Status.OK else STATUS_TAG[status]
                self._feat_box.addWidget(_badge(f"{feat} {tag}", STATUS_SEV[status]))
            self.lbl_features.setVisible(self._feat_box.count() > 0)

        def _visible_rows(self, cat, rows, problems_only, sev):
            """Rows of one category shown under the current profile and filter."""
            rows = [r for r in rows if profiles.shows(self._profile, cat, r.get("feature"))]
            if sev is not None:                          # a specific-severity tile filter
                return [r for r in rows if r["status"] == sev]
            return [r for r in rows
                    if not (problems_only and r["status"] in (Status.OK, Status.INFO))]

        def _render_rows(self, problems_only, sev):
            """One group box per category with visible rows; returns True if any row was shown."""
            shown_any = False
            for cat, rows in rows_by_category(self.report).items():
                shown = self._visible_rows(cat, rows, problems_only, sev)
                if not shown:
                    continue
                shown_any = True
                box = QtWidgets.QGroupBox(self._t("cat." + cat))
                box.setObjectName(cat)                   # raw category (order/tests, not display)
                lay = QtWidgets.QVBoxLayout(box)
                for r in shown:
                    lay.addWidget(self._row_widget(r))
                self._body_lay.addWidget(box)            # append in category order
            return shown_any

        def _render_verdict(self):
            if self._scan_failed or self.report is None:   # keep the failure banner on re-render
                self.verdict.setText(self._t("verdict.scan_failed"))
                self._set_verdict_sev("fail")
                return
            # the counts live in the tiles; the verdict card carries only the overall word
            self.verdict.setText(self._t(verdict_key(self.report)))
            self._set_verdict_sev(
                {Status.OK: "ready", Status.INFO: "ready", Status.WARN: "warn",
                 Status.FAIL: "fail"}[self.report.worst()])

        def _verify_group(self):
            from . import selftest
            # run the self-tests in the PICKED interpreter, never the frozen app (which would just
            # relaunch the GUI instead of running the workload).
            tests = selftest.available_tests(self.report, python_exe=self._install_target())
            allowed = set(profiles.test_ids(self._profile))       # only this use case's tests
            tests = [t for t in tests if t.id in allowed]
            if not tests:
                return None
            box = QtWidgets.QGroupBox(self._t("verify.title"))
            box.setObjectName("_verify")
            lay = QtWidgets.QVBoxLayout(box)
            header = QtWidgets.QHBoxLayout()
            desc = QtWidgets.QLabel(self._t("verify.desc"))
            desc.setProperty("muted", "true")
            desc.setWordWrap(True)
            header.addWidget(desc, 1)
            run_all = QtWidgets.QPushButton(self._t("test.runall"))
            run_all.clicked.connect(lambda _=False, ts=list(tests): self.run_tests(ts))
            run_all.setEnabled(not self._busy)
            self._remedy_btns.append(run_all)
            header.addWidget(run_all)
            lay.addLayout(header)
            for t in tests:
                lay.addWidget(self._test_row(t))
            return box

        def _test_row(self, test):
            w = QtWidgets.QWidget()
            hb = QtWidgets.QHBoxLayout(w)
            hb.setContentsMargins(0, 0, 0, 0)
            name = QtWidgets.QLabel(f'<b>{_esc(self._t(test.label_key))}</b>')
            name.setTextFormat(QtCore.Qt.RichText)
            hb.addWidget(name)
            hb.addWidget(self._test_result_label(test.id), 1)
            btn = QtWidgets.QPushButton(self._t("test.run"))
            btn.setProperty("secondary", "true")
            btn.setEnabled(not self._busy)
            btn.clicked.connect(lambda _=False, t=test: self.run_tests([t]))
            self._remedy_btns.append(btn)
            hb.addWidget(btn)
            return w

        def _test_result_label(self, test_id):
            from . import theme
            res = self._test_results.get(test_id)
            lab = QtWidgets.QLabel()
            if res is None:
                lab.setText(self._t("test.pending"))
                lab.setProperty("muted", "true")
            else:
                ok, detail = res
                sev = "pass" if ok else ("fail" if ok is False else "warn")
                tag = "PASS" if ok else ("FAIL" if ok is False else "?")
                lab.setText(f'<b style="color:{theme.status_color(sev, self._mode())};">{tag}</b> '
                            f'{_esc(detail)}')
            lab.setTextFormat(QtCore.Qt.RichText)
            lab.setWordWrap(True)
            return lab

        def _row_widget(self, row):
            from . import theme
            w = QtWidgets.QWidget()
            hb = QtWidgets.QHBoxLayout(w)
            hb.setContentsMargins(2, 4, 2, 4)
            hb.setSpacing(9)
            mode = self._mode()
            sev = STATUS_SEV[row["status"]]
            ic = QtWidgets.QLabel()                       # a real vector status icon, not a glyph dot
            ic.setPixmap(_status_pixmap(sev, theme.status_color(sev, mode), 16))
            ic.setFixedWidth(18)
            ic.setToolTip(self._t("stat." + sev))         # the icon's meaning, in words
            ic.setAccessibleName(self._t("stat." + sev))
            hb.addWidget(ic, 0, QtCore.Qt.AlignTop)
            muted = theme.token("text_muted", mode)
            line = f'<b>{_esc(row_title(row, self.lang))}</b> {_esc(row_detail(row, self.lang))}'
            if row["hint"]:
                line += (f'<br><span style="color:{muted};">'
                         f'{_esc(row_hint(row, self.lang))}</span>')
            lab = QtWidgets.QLabel(line)
            lab.setTextFormat(QtCore.Qt.RichText)
            lab.setWordWrap(True)
            lab.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)   # copy a hint command
            lab.setToolTip(row["name"])                  # the raw check id, for bug reports
            hb.addWidget(lab, 1)
            for rem in self._remedies_for_row(row):
                hb.addWidget(self._remedy_button(rem))
            return w

        def _remedies_for_row(self, row):
            check = _check_by_name(self.report, row["name"])
            if check is None:
                return []
            return remedies.remedies_for(check, self.report, env=self._env,
                                         conda_exe=self._conda_exe,
                                         python_exe=self._install_target())

        def _remedy_button(self, rem):
            btn = QtWidgets.QPushButton(self._t(rem.label_key, **rem.fmt))
            btn.setEnabled(not self._busy)          # re-apply busy state to rebuilt buttons
            btn.setProperty("danger" if rem.danger else "secondary", "true")
            tips = []
            if rem.note_key:
                tips.append(self._t(rem.note_key, **rem.fmt))
            cmd = remedy_cmd_text(rem)
            if cmd:
                tips.append(cmd)
            if tips:
                btn.setToolTip("\n".join(tips))
            btn.clicked.connect(lambda _=False, r=rem: self.run_remedy(r))
            self._remedy_btns.append(btn)
            return btn

        # --- remediation ---
        def run_remedy(self, rem):
            if rem.kind == remedies.PYTHON_PICK:
                picked = self._pick_python_remedy()      # version dropdown -> a concrete remedy
                if picked is not None:
                    self.run_remedy(picked)              # run winget/brew (or copy the apt command)
                return
            if rem.kind in remedies.INSTANT_KINDS:
                self._run_instant(rem)
                return
            # refuse any subprocess remedy while a scan OR another remedy is in flight
            if self._busy or self._dialog_busy() or \
                    (self._remedy is not None and self._remedy.isRunning()):
                return
            cmd = remedy_cmd_text(rem)
            if rem.danger:
                ok = QtWidgets.QMessageBox.question(
                    self, self._t(rem.label_key, **rem.fmt),
                    self._t("remedy.confirm", detail=cmd))
                if ok != QtWidgets.QMessageBox.Yes:
                    return
            self._scan_state = "working"
            self._set_busy(True)
            self._log(f"# {self._t(rem.label_key, **rem.fmt)}")
            self._remedy = RemedyWorker(rem, lang=self.lang)
            self._retain_worker(self._remedy)
            self._remedy.line.connect(self._log)
            self._remedy.finished_rc.connect(self._on_remedy_done)
            self._remedy.start()

        def _pick_python_remedy(self):
            """Ask which CPython version to install, then build the concrete OS remedy for it.
            Returns None if cancelled. mediapipe's 3.12 autolabel env is a separate, version-locked
            remedy - this is the general 'no Python / want a different version' install."""
            import platform
            ver, ok = QtWidgets.QInputDialog.getItem(
                self, self._t("python.pick_title"), self._t("python.pick_label"),
                list(remedies.PYTHON_VERSIONS), 0, False)
            if not ok or not ver:
                return None
            minor = int(ver.split(".")[1])
            kind, argv, copy = remedies.python_install_command(platform.system(), minor)
            if kind == remedies.COPY:
                return remedies.Remedy(f"py-install-{minor}", remedies.COPY,
                                       "remedy.install_python_ver", danger=True,
                                       note_key="remedy.note_manual", copy_text=copy,
                                       fmt={"ver": ver})
            return remedies.Remedy(f"py-install-{minor}", kind, "remedy.install_python_ver",
                                   danger=True, argv=argv, fmt={"ver": ver})

        def _run_instant(self, rem):
            try:
                if rem.kind == remedies.OPEN_URL and rem.url:
                    QtGui.QDesktopServices.openUrl(QtCore.QUrl(rem.url))
                    self._log(f"opened {rem.url}")
                elif rem.kind == remedies.OPEN_SETTINGS and rem.settings_uri:
                    QtGui.QDesktopServices.openUrl(QtCore.QUrl(rem.settings_uri))
                    self._log(f"opened {rem.settings_uri}")
                elif rem.kind == remedies.COPY and rem.copy_text:
                    QtWidgets.QApplication.clipboard().setText(rem.copy_text)
                    self._log(self._t("remedy.copied") + f": {rem.copy_text}")
            except Exception as e:                       # never let a slot raise
                self._log(f"error: {e}")

        def _on_remedy_done(self, rc):
            if self._closing:              # window closed mid-action: do NOT start a new scan
                return
            self._log(self._t("remedy.done") if rc == 0 else self._t("remedy.failed", rc=rc))
            self.rescan()                  # re-scan so the report reflects the new state

        # --- self-tests ---
        def run_tests(self, tests):
            # single-flight: refuse while a scan/remedy/test is in flight; run the list serially
            if self._busy or self._dialog_busy() or not tests:
                return
            self._test_queue = list(tests)
            self._start_next_test()

        def _start_next_test(self):
            if self._closing or not getattr(self, "_test_queue", None):
                if not self._closing:
                    self._set_busy(False)
                return
            test = self._test_queue.pop(0)
            self._scan_state = "working"
            self._set_busy(True)
            self._log(f"# {self._t(test.label_key)}")
            self._test = TestWorker(test)
            self._retain_worker(self._test)
            self._test.line.connect(self._log)
            self._test.result.connect(self._on_test_result)
            self._test.start()

        def _on_test_result(self, res):
            if self._closing:
                return
            test_id, ok, detail = res
            self._test_results[test_id] = (ok, detail)
            tag = "PASS" if ok else ("FAIL" if ok is False else "?")
            self._log(f"{test_id}: {tag} - {detail}")
            self.render()                  # refresh the result label (keeps other results)
            if self._test_queue:
                self._start_next_test()    # busy stays set across the queue
            else:
                self._scan_state = "idle"  # tests do not rescan -> clear the 'working' label
                self._set_busy(False)

        # --- toolbar actions ---
        def _label_env_remedy(self):
            """The first available 'create a Python 3.12 autolabel env' remedy (conda or venv), or
            None. This is the REAL fix for a dep with no wheel for this Python (e.g. mediapipe on 3.13),
            which fix_all_safe deliberately excludes (creating an env is not a silent auto-fix)."""
            if self.report is None:
                return None
            for check in self.report.checks:
                for rem in remedies.remedies_for(check, self.report, env=self._env,
                                                 conda_exe=self._conda_exe,
                                                 python_exe=self._install_target()):
                    if rem.kind in (remedies.CONDA_ENV, remedies.VENV_LABEL):
                        return rem
            return None

        def on_fix_all(self):
            if self.report is None:
                return
            feats = None if self._profile.id == profiles.DEFAULT else self._profile.features
            plan = remedies.fix_all_safe(self.report, python_exe=self._install_target(), features=feats)
            if not plan:
                _, note = fix_plan(self.report)              # richer blocked/torch message
                env_rem = self._label_env_remedy()
                if env_rem is not None:                      # no 3.12 env yet - offer to create one
                    if QtWidgets.QMessageBox.question(
                            self, self._t("action.fixall"),
                            note + "\n\n" + self._t("fixall.offer_env")) == QtWidgets.QMessageBox.Yes:
                        self.run_remedy(env_rem)
                    return
                if remedies.autolabel_env_ready(self.report):   # env made -> reassure, not "Blocked"
                    QtWidgets.QMessageBox.information(self, self._t("action.fixall"),
                                                      self._t("fixall.env_ready"))
                    return
                QtWidgets.QMessageBox.information(self, self._t("action.fixall"),
                                                  note or self._t("remedy.nothing"))
                return
            self.run_remedy(plan[0])

        def on_export(self):
            if self.report is None:
                return
            from . import health
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, self._t("action.export"), "doctor-report.json", "JSON (*.json)")
            if not path:
                return
            try:
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(health.to_dict(self.report), fh, indent=2, ensure_ascii=True)
                self._log(self._t("export.done", path=path))
            except OSError as e:                             # unwritable / locked / bad path
                self._log(f"export failed: {e}")
                QtWidgets.QMessageBox.warning(self, self._t("export.failed"), str(e))

        def _dialogs(self):
            return [d for d in (self._pkg_dialog, self._env_dialog) if d is not None]

        def _dialog_busy(self):
            return any(d.isVisible() and getattr(d, "_busy", False) for d in self._dialogs())

        def _other_dialog_busy(self, exclude):
            """True iff a dialog OTHER than `exclude` is open and running an op. Consumed by
            _WorkerDialogMixin._lock_blocked so the two dialogs never mutate the same interpreter
            at once (e.g. a Packages pip install while Environments clones a venv)."""
            return any(d is not exclude and d.isVisible() and getattr(d, "_busy", False)
                       for d in self._dialogs())

        def _packages_target_prefix(self):
            """The env currently selected as the install target in the Packages dialog (or None).
            EnvironmentsDialog reads this (via _active_target_prefix) and passes it as selected_prefix
            to the delete guards, so the env being installed into cannot be deleted (F-safety-3)."""
            d = self._pkg_dialog
            if d is None or not d.isVisible():
                return None
            # no try/except: if the target cannot be resolved the error propagates and the
            # delete that asked for it is aborted (fail closed), never treated as "no target".
            return d._target().prefix

        def _set_actions_for_dialog(self, busy):
            """Disable the doctor's own actions while a dialog runs an op (mutual exclusion + clear
            UI), without touching self._busy."""
            for a in (self.act_rescan, self.act_probe, self.act_fixall, self.act_export,
                      self.act_problems, self.act_lang_en, self.act_lang_ko,
                      self.act_environments):
                a.setEnabled(not busy)
            for b in self._remedy_btns:
                b.setEnabled(not busy)

        def _open_packages(self):
            d = self._pkg_dialog
            if d is not None:
                # reuse the single tracked dialog whether it is still visible OR was closed
                # (Escape/X only HIDES a parented QDialog); creating a fresh one each reopen would
                # leak the previous hidden dialog + its retained workers as permanent DoctorWindow
                # children. A second visible dialog would also be untracked -> its worker orphaned.
                # Reset unconditionally (isVisible() is unreliable on the offscreen platform): the
                # dialog is reused, not reconstructed, so closeEvent's _closing=True must be cleared
                # or the refresh's _on_done early-returns and freezes the UI. refresh_installed()
                # self-guards on _busy, so re-running it on an idle visible dialog is harmless.
                d._closing = False
                d.retranslate(self.lang)              # sync a language switched while it was closed
                d._populate_envs()                    # re-enumerate: pick up envs created since open
                d.select_python(self._selected_python())   # honor the top-bar env picker
                d.refresh_installed()                 # reflect the current env's packages on reopen
                d.show()
                d.raise_()
                d.activateWindow()
                return
            self._pkg_dialog = PackagesDialog(self.lang, self)   # modeless; keep a reference
            self._pkg_dialog.select_python(self._selected_python())
            self._pkg_dialog.show()

        def _open_environments(self):
            d = self._env_dialog
            if d is not None:                        # reuse the single tracked dialog (see _open_packages)
                d._closing = False
                d.retranslate(self.lang)
                d._populate_envs()                   # re-enumerate: pick up envs changed since open
                d.select_python(self._selected_python())   # honor the top-bar env picker
                d.show()
                d.raise_()
                d.activateWindow()
                self._populate_env_picker()          # env lifecycle may have changed the env list
                return
            self._env_dialog = EnvironmentsDialog(self.lang, self)   # modeless; keep a reference
            self._env_dialog.select_python(self._selected_python())
            self._env_dialog.show()

        def on_about(self):
            QtWidgets.QMessageBox.information(self, self._t("action.about"),
                                             self._t("about.text"))

        # --- lifecycle ---
        def closeEvent(self, event):
            # a QThread destroyed while still running qFatal()s the process; cancel the running
            # subprocess and wait for both workers before teardown. _closing stops a worker's
            # queued completion callback from starting a NEW worker during teardown.
            self._closing = True
            self._settings.setValue("ui/geometry", self.saveGeometry())
            for d in self._dialogs():             # each dialog's own worker is not among ours; its
                d.close()                          # closeEvent cancels+waits its worker/_FsWorker
            for w in (self._test, self._remedy, self._worker):
                if w is not None and w.isRunning():
                    if hasattr(w, "cancel"):
                        w.cancel()
                    w.wait()
            super().closeEvent(event)

        def _log(self, text):
            self.log.appendPlainText(text)

        def _retain_worker(self, w):
            # keep a finished worker referenced (no mid-finish GC / qFatal), but prune ones that have
            # already stopped so the list can't grow without bound over a long session (many
            # rescans/remedies/tests). Mirrors PackagesDialog._start's prune.
            self._retain = [x for x in self._retain if x.isRunning()]
            self._retain.append(w)


def _install_excepthook(win):
    """Show an exception escaping a Qt slot in the window's log and a message box. The windowed
    binary has no console, so the default stderr traceback would be invisible."""
    import traceback

    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb)).rstrip()
        if sys.__stderr__ is not None:
            sys.__stderr__.write(text + "\n")
        win._log(text)
        QtWidgets.QMessageBox.critical(win, "setup-ready", f"{exc_type.__name__}: {exc}")

    sys.excepthook = hook
    return hook


def main(argv=None):
    """Console-script / ``--gui`` entry. Returns a process exit code.

    ``--self-check`` builds the QApplication + main window offscreen and exits 0 without
    entering the event loop or starting a scan - a headless smoke test that a frozen bundle
    can actually load Qt/shiboken and construct its UI (used by the release build's CI)."""
    if not _HAVE_QT:
        print("the doctor GUI needs PySide6: pip install 'setup-ready[gui]'", file=sys.stderr)
        return 1
    args = sys.argv[1:] if argv is None else list(argv)
    self_check = "--self-check" in args
    if self_check:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if QtWidgets.QApplication.instance() is None:        # rounding policy must precede the app
        QtGui.QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
        [sys.argv[0]] if self_check else sys.argv)   # keep Qt from parsing --self-check
    app.setStyle("Fusion")
    app.setWindowIcon(_app_icon())
    _apply_theme(app)
    win = DoctorWindow()
    _install_excepthook(win)
    if self_check:                # constructed Qt + window with no display and no scan thread:
        win.close()               # the bundle loads and the UI builds - that is the smoke test
        return 0
    win.show()
    win.rescan()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
