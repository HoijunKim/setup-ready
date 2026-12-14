"""Shared Qt building blocks for the GUI windows: the worker/lock dialog mixin, log-pane actions,
status badges, the busy overlay, KPI tiles, and theme/icon helpers.
"""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from collections.abc import Callable
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from . import envtype, i18n
from .gui_model import _atomic_write_text
from .gui_workers import PkgWorker, _EnvScanWorker

# parallel combo-item role: the structured TargetEnv (the default role stays the python path string)
ROLE_TARGET = QtCore.Qt.UserRole + 1
# the raw list_target_pythons label of a top-bar env-picker item (relabelled on a language switch)
ROLE_LABEL = QtCore.Qt.UserRole + 2


def env_label(label, lang):
    """Display text for an envtype.list_target_pythons label: the internal 'current' key reads
    as a translated 'Current interpreter'; conda/venv names are shown as-is."""
    return i18n.tr("env.current", lang) if label == "current" else label

class _WorkerDialogMixin(QtWidgets.QDialog):
    """Shared worker/lock plumbing for the dialogs that drive a PkgWorker (PackagesDialog and
    EnvironmentsDialog). Holds the load-bearing pieces so single-flight and the cross-window
    lock CANNOT drift between the two dialogs: _t/_tr/retranslate, _default_env_lister,
    _populate_envs, _chan_list, the _lock_blocked() single-flight + cross-window hook, _start,
    _set_busy, set_external_busy, _on_cancel, _log, reject, closeEvent. Each dialog supplies its
    own __init__ (state), _build (widgets), _enable_controls (widget set), _run (op-specific
    status) and _on_done (op routing). It defines no __init__, so super().__init__(parent) in each
    dialog still reaches QDialog."""

    # State and widgets every concrete dialog creates in its __init__/_build.
    lang: str
    env_combo: QtWidgets.QComboBox
    channels_edit: QtWidgets.QLineEdit
    status: QtWidgets.QLabel
    log: QtWidgets.QPlainTextEdit
    _busy: bool
    _closing: bool
    _cancelled: bool
    _worker: PkgWorker | None
    _workers: list[QtCore.QThread]
    _runner: Callable[..., int] | None
    _conda_exe: str | None
    _env_lister: Callable[[], Any]
    _env_runner: Callable[[list[str]], tuple[int, str]]
    _i18n: list[Callable[[], None]]

    def _on_done(self, res) -> None:
        raise NotImplementedError        # each dialog routes its own finished ops

    def _enable_controls(self, enabled) -> None:
        raise NotImplementedError        # each dialog owns its widget set

    def _t(self, key, **fmt):
        return i18n.tr(key, self.lang, **fmt)

    def _tr(self, setter, key, suffix=""):
        """Register a widget's text setter for live retranslation, and apply it now."""
        def apply():
            setter(self._t(key) + suffix)
        self._i18n.append(apply)
        apply()

    def retranslate(self, lang):
        self.lang = lang
        for apply in self._i18n:
            apply()
        for i in range(self.env_combo.count()):             # the translated 'current' entry
            t = self.env_combo.itemData(i, ROLE_TARGET)
            if t is not None:
                self.env_combo.setItemText(i, f"{env_label(t.label, lang)}  ({t.python_exe})")

    def select_python(self, py):
        """Select the combo item whose target python matches `py` (the DEFAULT-role contract), so
        the main window's env picker can drive this dialog's target. No-op if not present."""
        if py:
            # remember it: an async conda-env scan may merge the wanted env in AFTER this runs,
            # so _on_env_scan re-applies _wanted_py once the full list is present.
            self._wanted_py = py
        if not py:
            return
        for i in range(self.env_combo.count()):
            if self.env_combo.itemData(i) == py:
                self.env_combo.setCurrentIndex(i)
                return

    def _default_env_lister(self):
        return envtype.list_registered_conda_envs(self._conda_exe, runner=self._env_runner)

    def _populate_envs(self):
        # re-enumerable: called on __init__ AND on every reopen, so an env created after first
        # open (e.g. by the doctor's own conda/venv remedy) shows up. Preserve the current
        # selection across the rebuild so a reopen doesn't silently switch the install target.
        #
        # The fixed-root interpreter scan (list_target_pythons) is filesystem-only and fast, so
        # it fills the combo synchronously. Merging REGISTERED conda envs needs `conda env list`,
        # a subprocess that can block ~5s - so in production (the real default lister) that runs
        # off-thread and merges when it returns, keeping the dialog from freezing on open/reopen.
        # An injected (test) lister is cheap, so it enumerates inline: behavior stays synchronous
        # and deterministic, identical to the pre-async single-pass fill.
        prev = self.env_combo.currentData() if self.env_combo.count() else None
        pys = list(envtype.list_target_pythons())
        # NB: distinguish the real default lister from an injected one via an explicit flag, NOT
        # `self._env_lister is self._default_env_lister` - a bound method is a fresh object on
        # every attribute access, so that identity test is ALWAYS False (would never go async).
        if getattr(self, "_async_env_scan", False):
            self._fill_env_combo(pys, prev)          # show fixed-root pythons immediately
            self._start_env_scan(prev)               # merge conda envs off-thread
        else:
            self._fill_env_combo(self._with_conda_prefixes(pys, self._env_lister()), prev)

    def _with_conda_prefixes(self, pys, prefixes):
        """Append registered conda envs (arbitrary -p prefixes) that fixed-root scanning missed."""
        pys = list(pys)
        seen = {envtype._norm(py) for _lbl, py in pys}
        for prefix in prefixes:
            py = envtype._env_python(prefix)
            if envtype._norm(py) not in seen and os.path.isfile(py):
                pys.append(("conda: " + os.path.basename(prefix), py))
                seen.add(envtype._norm(py))
        return pys

    def _fill_env_combo(self, pys, prev):
        """Rebuild the env combo from a (label, py) list, restoring the `prev` selection."""
        keep = 0
        self.env_combo.blockSignals(True)
        self.env_combo.clear()
        for i, (label, py) in enumerate(pys):
            self.env_combo.addItem(f"{env_label(label, self.lang)}  ({py})", py)   # DEFAULT == py
            t = envtype.classify_target(label, py, conda_exe=self._conda_exe)
            self.env_combo.setItemData(i, t, ROLE_TARGET)                # structured identity
            if py == prev:
                keep = i
        self.env_combo.setCurrentIndex(keep)
        self.env_combo.blockSignals(False)

    def _start_env_scan(self, prev):
        """Spawn the off-thread conda-env enumeration; _on_env_scan merges the result."""
        self._workers = [w for w in self._workers if w.isRunning()]      # drop finished ones
        w = _EnvScanWorker(self._env_lister)
        self._workers.append(w)                      # retain so the finishing QThread is not GC'd
        w.result.connect(lambda prefixes, prev=prev: self._on_env_scan(prefixes, prev))
        w.start()

    def _on_env_scan(self, prefixes, prev):
        if self._closing:                            # dialog tore down while the scan ran
            return
        # honor an env picked (or requested via select_python) while the scan was in flight, so
        # a conda target merged in only now still gets selected rather than silently reset to 0.
        want = (getattr(self, "_wanted_py", None)
                or (self.env_combo.currentData() if self.env_combo.count() else prev))
        pys = self._with_conda_prefixes(list(envtype.list_target_pythons()), prefixes)
        self._fill_env_combo(pys, want)

    def _chan_list(self):
        chans = tuple(c.strip() for c in self.channels_edit.text().split(",") if c.strip())
        return chans if chans else ("conda-forge",)

    def _lock_blocked(self):
        """Single-flight + cross-window lock, shared by both dialogs' _run (and the venv-delete
        _start_delete). Returns True (blocked) if this dialog is already busy, the parent doctor
        is busy, or a SIBLING dialog is busy; logs pkg.doctor_busy in the cross-window cases
        (self-busy returns silently, matching the pre-mixin PackagesDialog behavior)."""
        if self._busy:
            return True
        parent = self.parent()               # the doctor may be pip-installing into this env
        if parent is not None and getattr(parent, "_busy", False):
            self._log(self._t("pkg.doctor_busy"))
            return True
        if (parent is not None and hasattr(parent, "_other_dialog_busy")
                and parent._other_dialog_busy(self)):
            self._log(self._t("pkg.doctor_busy"))
            return True
        return False

    def _start(self, kind, argv):
        # Never spawn a child against the frozen app itself: sys.executable is the .exe, not a
        # Python, so [<app>.exe, "-m", "pip", ...] makes the PyInstaller bootloader ignore the
        # args and relaunch the GUI. Only reachable when no real interpreter is available/picked
        # (frozen build, empty env combo) - refuse and tell the user to pick/create one. This is
        # the single choke point for every pip op in both dialogs (each _run routes through it).
        if getattr(sys, "frozen", False) and argv and argv[0] == sys.executable:
            self._log(self._t("pkg.no_target_frozen"))
            self._set_busy(False)
            return
        # the worker's _stream emits the "$ <cmd>" header itself; don't log it twice
        self._workers = [w for w in self._workers if w.isRunning()]  # drop finished ones:
        self._worker = PkgWorker(kind, argv, runner=self._runner)    # this dialog is reused
        self._workers.append(self._worker)   # keep a ref: _on_done reassigns _worker mid-finish
        self._worker.line.connect(self._log)
        self._worker.done.connect(self._on_done_safe)
        self._worker.start()

    def _on_done_safe(self, res):
        """Route a finished op to the dialog's _on_done. An exception there would otherwise leave
        the dialog busy (every control disabled, the cross-window lock held): log it, release."""
        try:
            self._on_done(res)
        except Exception as e:
            self._log(f"error: {type(e).__name__}: {e}")
            self._set_busy(False)

    def set_external_busy(self, busy):
        """Disable the dialog's controls while the main window runs a (pip) op, so the two do
        not install into the same interpreter at once."""
        if not busy and self._busy:
            return                           # a dialog op is in flight - keep it disabled
        self._enable_controls(not busy)

    def _set_busy(self, busy):
        self._busy = busy
        self._enable_controls(not busy)
        if not busy:
            self.status.setText("")
        p = self.parent()                    # disable the doctor's actions while we run
        if p is not None and hasattr(p, "_set_actions_for_dialog"):
            p._set_actions_for_dialog(busy)

    def _on_cancel(self):
        self._cancelled = True
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.cancel()                           # existing tree-kill
        self._log(self._t("pkg.cancelled"))

    def _log(self, text):
        self.log.appendPlainText(text)

    def reject(self):
        # Escape/reject goes hide()->done() and does NOT post a QCloseEvent, so route it
        # through close() to guarantee our cancel/wait/lock-release teardown runs.
        self.close()

    def closeEvent(self, event):
        self._closing = True
        for w in self._workers:              # wait every retained worker still running
            if w is not None and w.isRunning():
                if hasattr(w, "cancel"):     # PkgWorker/FetchWorker cancel; _FsWorker just waits
                    w.cancel()
                w.wait()
        if self._busy:                       # release the cross-window lock we were holding
            self._busy = False
            p = self.parent()
            if p is not None and hasattr(p, "_set_actions_for_dialog"):
                p._set_actions_for_dialog(False)
        super().closeEvent(event)

def _log_copy(widget):
    QtWidgets.QApplication.clipboard().setText(widget.toPlainText())

def _log_clear(widget):
    widget.clear()

def _log_save(owner, widget, default_name):
    path, _ = QtWidgets.QFileDialog.getSaveFileName(owner, owner._t("log.save"), default_name)
    if path:
        try:
            _atomic_write_text(path, widget.toPlainText())   # temp-then-replace: never truncate
        except OSError as e:
            QtWidgets.QMessageBox.warning(owner, owner._t("log.save"), str(e))
            return ""
    return path

def _log_action_bar(owner, widget, default_name):
    """A right-aligned Copy / Save / Clear row for a log pane. Reused by the main window and both
    dialogs. Buttons retranslate via the owner's mechanism (_tr for dialogs, a tracked list for
    the main window)."""
    bar = QtWidgets.QWidget()
    h = QtWidgets.QHBoxLayout(bar)
    h.setContentsMargins(0, 4, 0, 0)
    h.setSpacing(6)
    h.addStretch(1)
    specs = (("log.copy", lambda: _log_copy(widget)),
             ("log.save", lambda: _log_save(owner, widget, default_name)),
             ("log.clear", lambda: _log_clear(widget)))
    reg = getattr(owner, "_tr", None)
    for key, slot in specs:
        b = QtWidgets.QPushButton(owner._t(key))
        b.setProperty("flat", "true")
        b.clicked.connect(slot)
        h.addWidget(b)
        if callable(reg):
            reg(b.setText, key)                            # dialog retranslate
        else:
            owner.__dict__.setdefault("_log_action_btns", []).append((b, key))
    return bar

def _badge(text, sev, tip=""):
    """A semantic status chip. `sev` in {pass,warn,fail,info}; the theme's QLabel[badge=...] rule
    colors it, so badges stay consistent with the stat tiles + verdict card across light/dark."""
    lab = QtWidgets.QLabel(text)
    lab.setProperty("badge", sev)
    if tip:
        lab.setToolTip(tip)
    return lab

class _BusyOverlay(QtWidgets.QWidget):
    """A translucent 'scanning...' overlay with an animated spinner, drawn over the report pane so
    a scan in progress is obvious in the content area - not only a line in the status bar. It
    covers (and dims) the report and swallows clicks on it, but the window stays responsive."""

    def __init__(self, parent):
        super().__init__(parent)
        self._angle = 0
        self._text = ""
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._tick)
        parent.installEventFilter(self)          # track the parent's size so we always cover it
        self.hide()

    def eventFilter(self, obj, event):
        if obj is self.parent() and event.type() == QtCore.QEvent.Type.Resize and self.isVisible():
            self.setGeometry(self.parent().rect())
        return False

    def _tick(self):
        self._angle = (self._angle + 15) % 360
        self.update()

    def start(self, text):
        self._text = text
        self.setGeometry(self.parent().rect())
        self.show()
        self.raise_()
        if not self._timer.isActive():
            self._timer.start(45)

    def stop(self):
        self._timer.stop()
        self.hide()

    def paintEvent(self, _event):
        from . import theme
        mode = _theme_mode(QtWidgets.QApplication.instance())
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        backdrop = QtGui.QColor(theme.token("bg", mode))
        backdrop.setAlpha(205)                   # dim the stale report behind the spinner
        p.fillRect(self.rect(), backdrop)
        cx, cy = self.width() // 2, self.height() // 2 - 12
        pen = QtGui.QPen(QtGui.QColor(theme.status_color("ready", mode)), 4)
        pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.save()
        p.translate(cx, cy)
        p.rotate(self._angle)
        p.drawArc(-16, -16, 32, 32, 0, 270 * 16)  # a 3/4 arc that rotates = the spinner
        p.restore()
        p.setPen(QtGui.QColor(theme.token("text_muted", mode)))
        p.drawText(QtCore.QRect(0, cy + 30, self.width(), 24),
                   QtCore.Qt.AlignmentFlag.AlignHCenter, self._text)

class _StatTile(QtWidgets.QFrame):
    """A dashboard KPI card on one compact row: status icon + caption, then the count. Severity is
    carried by the 'chip' property (left bar + count color). With on_click the tile is a filter
    button: mouse click, or Space/Enter when it has keyboard focus (Tab reaches it)."""
    def __init__(self, sev, caption, on_click=None):
        super().__init__()
        self.setObjectName("statTile")
        self.setProperty("chip", sev)                 # drives the left severity bar (qss)
        self._sev = sev
        self._on_click = on_click
        if on_click is not None:
            self.setCursor(QtCore.Qt.PointingHandCursor)
            self.setFocusPolicy(QtCore.Qt.StrongFocus)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(12, 6, 12, 6)
        lay.setSpacing(8)
        self.icon = QtWidgets.QLabel()
        self.icon.setObjectName("statIcon")
        self.icon.setFixedSize(16, 16)
        self.caption = QtWidgets.QLabel(caption)
        self.caption.setObjectName("statCaption")
        self.count_label = QtWidgets.QLabel("0")
        self.count_label.setObjectName("statCount")
        self.count_label.setProperty("chip", sev)
        lay.addWidget(self.icon)
        lay.addWidget(self.caption)
        lay.addStretch(1)
        lay.addWidget(self.count_label)
        self._sync_name()

    def _sync_name(self):
        self.setAccessibleName(f"{self.caption.text()}: {self.count_label.text()}")

    def set_caption(self, text):
        self.caption.setText(text)
        self._sync_name()

    def set_count(self, n):
        self.count_label.setText(str(n))
        self._sync_name()

    def mousePressEvent(self, ev):
        if self._on_click is not None:
            self._on_click()
        super().mousePressEvent(ev)

    def keyPressEvent(self, ev):
        if (self._on_click is not None and not ev.isAutoRepeat()      # a held key toggles once
                and ev.key() in (QtCore.Qt.Key_Space, QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter)):
            self._on_click()
            return
        super().keyPressEvent(ev)


def _clear_layout(layout, keep_first=0):
    while layout.count() > keep_first:
        item = layout.takeAt(keep_first)
        w = item.widget()
        if w is not None:
            w.hide()                 # deleteLater runs a loop turn later; never paint a ghost frame
            w.deleteLater()

def _check_by_name(report, name):
    for c in report.checks:
        if c.name == name:
            return c
    return None

def _esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))

def _now():
    import time
    return time.strftime("%H:%M:%S")

def _theme_mode(app):
    """'light' or 'dark'. An explicit user override (View > Theme, persisted as ui/theme) wins;
    otherwise follow the OS color scheme (Qt 6.5+), falling back to window luminance. Read from
    styleHints (OS-level), NOT our overridden palette, so re-applying is stable."""
    from . import theme
    override = QtCore.QSettings("setup-ready", "setup-ready").value("ui/theme", "auto")
    if override in ("light", "dark"):
        return override
    try:
        scheme = app.styleHints().colorScheme()
        if scheme == QtCore.Qt.ColorScheme.Dark:
            return "dark"
        if scheme == QtCore.Qt.ColorScheme.Light:
            return "light"
    except Exception:
        pass
    rgb = app.palette().color(QtGui.QPalette.Window).getRgb()[:3]
    return theme.detect_mode(rgb)

def _apply_theme(app):
    """Apply the app-wide stylesheet + palette for the current OS mode. Idempotent."""
    from . import theme
    mode = _theme_mode(app)
    roles = {
        "Window": QtGui.QPalette.Window, "WindowText": QtGui.QPalette.WindowText,
        "Base": QtGui.QPalette.Base, "AlternateBase": QtGui.QPalette.AlternateBase,
        "Text": QtGui.QPalette.Text, "Button": QtGui.QPalette.Button,
        "ButtonText": QtGui.QPalette.ButtonText, "Highlight": QtGui.QPalette.Highlight,
        "HighlightedText": QtGui.QPalette.HighlightedText,
        "ToolTipBase": QtGui.QPalette.ToolTipBase, "ToolTipText": QtGui.QPalette.ToolTipText,
        "PlaceholderText": QtGui.QPalette.PlaceholderText,
    }
    pal = app.palette()
    for name, hexv in theme.palette(mode).items():
        pal.setColor(roles[name], QtGui.QColor(hexv))
    app.setPalette(pal)
    app.setStyleSheet(theme.qss(mode, _theme_assets(mode)))
    if not _FOCUS_FILTER:
        _FOCUS_FILTER.append(_TabFocusButtons(app))
        app.installEventFilter(_FOCUS_FILTER[0])
    return mode


class _TabFocusButtons(QtCore.QObject):
    """Push buttons take focus from Tab only, never from a click, so the QSS :focus border marks
    keyboard focus (style sheets have no :focus-visible) and a click leaves the typing focus
    where it was."""
    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Polish and isinstance(obj, QtWidgets.QPushButton):
            obj.setFocusPolicy(QtCore.Qt.TabFocus)
        return False


_FOCUS_FILTER: list[_TabFocusButtons] = []


_ASSET_DIR: list[str] = []          # the private per-process dir the QSS images live in


def _theme_assets(mode):
    """{"arrow", "check"} -> PNG paths for the stylesheet, rendered once per mode. A stylesheet can
    only load images from files or compiled resources, so they go to a private mkdtemp dir that
    is removed at exit."""
    from . import icons, theme
    if not _ASSET_DIR:
        _ASSET_DIR.append(tempfile.mkdtemp(prefix="setup-ready-theme-"))
        atexit.register(shutil.rmtree, _ASSET_DIR[0], True)
    out = {}
    for key, name, role in (("arrow", "chevron_down", "text_muted"), ("check", "check", "on_accent")):
        path = os.path.join(_ASSET_DIR[0], f"{key}-{mode}.png")
        if not os.path.exists(path):
            _render_svg(icons.svg(name, theme.token(role, mode)), 16).save(path)
        out[key] = path.replace("\\", "/")      # QSS url() wants forward slashes
    return out

def _render_svg(svg_str, size):
    """Render an SVG string to a crisp QPixmap at `size` px (device-pixel aware)."""
    from PySide6.QtSvg import QSvgRenderer
    data = QtCore.QByteArray(svg_str.encode("utf-8"))
    r = QSvgRenderer(data)
    dpr = 2.0
    px = QtGui.QPixmap(int(size * dpr), int(size * dpr))
    px.setDevicePixelRatio(dpr)
    px.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(px)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    r.render(p, QtCore.QRectF(0, 0, size, size))
    p.end()
    return px

def _svg_icon(name, color, size=20):
    from . import icons
    return QtGui.QIcon(_render_svg(icons.svg(name, color), size))

def _btn_icon(name, size=16):
    """A vector button icon stroked in the current mode's text color (dialogs are opened fresh,
    so binding at build time is enough - no live recolor needed for a transient dialog)."""
    from . import theme
    app = QtWidgets.QApplication.instance()
    col = theme.token("text", _theme_mode(app) if app is not None else "light")
    return _svg_icon(name, col, size)

def _status_pixmap(sev, color, size=16):
    from . import icons
    return _render_svg(icons.svg(sev, color), size)

_ICON_CACHE: dict[str, QtGui.QIcon] = {}

def _app_icon():
    """The window/app icon: an accent rounded square with a white ECG pulse line. Cached."""
    if "icon" in _ICON_CACHE:
        return _ICON_CACHE["icon"]
    from . import icons, theme
    icon = QtGui.QIcon(_render_svg(icons.app_logo_svg(theme.ACCENT["light"]), 64))
    _ICON_CACHE["icon"] = icon
    return icon
