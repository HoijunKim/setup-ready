"""The desktop window: the web UI (``frontend/``, built into ``setup_ready/web/``) in a native
webview. pywebview hosts the page (WebView2 on Windows, WebKit on macOS, Qt WebEngine on Linux).

The page reaches Python through one allowlisted entry point, ``call(method, args, kwargs)``, and
Python pushes events back in small batches through ``window.__srEvents``. Everything the UI does
is a method of ``core_session.Session`` or of its packages / environments services, so the
terminal UI and this window behave the same.
"""
from __future__ import annotations

import argparse
import functools
import hmac
import importlib.util
import json
import logging
import os
import platform
import secrets
import shutil
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import winproc
from .core_envs import EnvService
from .core_jobs import Busy
from .core_packages import PackagesService
from .core_session import Session, UserError
from .gui_model import _atomic_write_text

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).with_name("web")
MIN_SIZE = (960, 640)
DEFAULT_SIZE = (1280, 840)
BACKGROUND = {"light": "#F1F1F1", "dark": "#1B1B1B"}   # the theme's body colour: no white flash
SNAPSHOTS = frozenset({"state", "packages", "envs", "strings"})   # only the newest one matters
FLUSH_DELAY = 0.04                                      # gather a burst into one batch
# The page loads only its own files. 'unsafe-eval' is for pywebview's injected bridge script,
# which builds the API functions with new Function(); no inline or outside script can run.
CSP = ("default-src 'self'; script-src 'self' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data:; font-src 'self' data:; connect-src 'self'; object-src 'none'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")

SESSION_METHODS = frozenset({
    "rescan", "set_theme", "set_python", "set_profile", "set_probe", "refresh_targets",
    "act", "plan_fix_all", "plan_preset", "run_plan", "run_tests", "cancel", "job_log",
    "add_custom_target",
})
PACKAGES_METHODS = frozenset({
    "refresh", "outdated", "details", "check", "cache_info", "search", "export_requirements",
    "install", "install_curated", "install_search_hit", "upgrade", "uninstall",
    "upgrade_outdated", "install_requirements", "cache_purge", "set_option",
    "copy_last_command", "search_web", "install_pip",
})
ENVS_METHODS = frozenset({
    "refresh", "default_venv_dir", "plan_create_venv", "plan_create_conda", "plan_clone",
    "plan_import", "plan_delete", "export",
})
APP_METHODS = frozenset({
    "init", "set_lang", "set_theme", "pick_folder", "pick_open", "pick_save", "pick_project",
    "add_python", "export_report", "save_log", "about", "open_url",
})

# pywebview's file_types format: "Description (*.ext;*.ext2)".
FILE_TYPES: dict[str, tuple[str, ...]] = {
    "requirements": ("Requirements (*.txt)", "All files (*.*)"),
    "json": ("JSON (*.json)",),
    "yaml": ("YAML (*.yml;*.yaml)",),
    "env": ("Environment files (*.yml;*.yaml;*.txt)", "All files (*.*)"),
    "log": ("Text (*.txt;*.log)",),
    "python": ("Python (*.exe)", "All files (*.*)") if os.name == "nt" else ("All files (*.*)",),
}


def system_dark() -> bool:
    """True when the OS uses a dark app theme (Windows and macOS; others read as light)."""
    try:
        if sys.platform == "win32":
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as k:
                return winreg.QueryValueEx(k, "AppsUseLightTheme")[0] == 0
        if sys.platform == "darwin":
            import subprocess
            out = subprocess.run(["defaults", "read", "-g", "AppleInterfaceStyle"],
                                 capture_output=True, text=True, timeout=3)
            return out.stdout.strip().lower() == "dark"
    except Exception:
        pass
    return False


def is_dark(theme: str) -> bool:
    return theme == "dark" or (theme == "auto" and system_dark())


def window_geometry(saved: dict, screens: list[tuple[int, int, int, int]]) -> dict:
    """Size and position for the window: the saved ones when they still fit on a screen."""
    def num(key, default):
        try:
            return int(saved.get(key, default))
        except (TypeError, ValueError):
            return default

    width = max(MIN_SIZE[0], min(num("width", DEFAULT_SIZE[0]), 4000))
    height = max(MIN_SIZE[1], min(num("height", DEFAULT_SIZE[1]), 3000))
    out: dict[str, Any] = {"width": width, "height": height,
                           "maximized": bool(saved.get("maximized"))}
    x, y = saved.get("x"), saved.get("y")
    # keep the title bar on some screen (a monitor may have been unplugged since)
    if isinstance(x, int) and isinstance(y, int) and any(
            sx <= x + 80 <= sx + sw and sy <= y <= sy + sh - 40 for sx, sy, sw, sh in screens):
        out["x"], out["y"] = x, y
    return out


def linux_gui() -> str | None:
    """Qt when GTK's Python binding is absent (``setup-ready[gui]`` brings Qt on Linux): pywebview
    tries GTK first and prints its import traceback, twice. None elsewhere: pywebview's choice."""
    if (platform.system() != "Linux" or os.environ.get("PYWEBVIEW_GUI")
            or importlib.util.find_spec("gi") is not None):
        return None
    return "qt"


USERNS_RESTRICTED = "/proc/sys/kernel/apparmor_restrict_unprivileged_userns"


def userns_restricted(path: str = USERNS_RESTRICTED) -> bool:
    """Ubuntu 24.04+ can forbid the unprivileged user namespaces Chromium's sandbox is built on,
    unless an AppArmor profile allows the program; Qt WebEngine then aborts at start."""
    try:
        with open(path, encoding="ascii") as f:
            return f.read().strip() == "1"
    except OSError:
        return False


def linux_fix() -> str:
    """The command that installs the system libraries the Linux webview needs."""
    if shutil.which("apt"):
        return "sudo apt install libnss3 libnspr4 libasound2t64 libxkbfile1 libxcb-cursor0"
    if shutil.which("dnf"):
        return "sudo dnf install nss nspr alsa-lib libxkbfile xcb-util-cursor"
    if shutil.which("pacman"):
        return "sudo pacman -S nss alsa-lib libxkbfile xcb-util-cursor"
    if shutil.which("zypper"):
        return "sudo zypper install mozilla-nss alsa libxkbfile1 xcb-util-cursor"
    return "install your distribution's nss, alsa and libxkbfile packages"


class _StaticHandler(SimpleHTTPRequestHandler):
    """The built UI, read-only. Fixed types: a Windows registry can map .js to text/plain, and a
    module script served as that does not run."""
    extensions_map = {  # noqa: RUF012 (overrides the base class's attribute of that shape)
        **SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html", ".js": "text/javascript", ".css": "text/css",
        ".svg": "image/svg+xml", ".woff2": "font/woff2", ".json": "application/json",
        ".png": "image/png", ".ico": "image/x-icon"}

    def end_headers(self):
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def list_directory(self, path):                  # files only, never a listing
        self.send_error(404)
        return None

    def log_message(self, format, *args):
        log.debug("ui http: " + format, *args)


class _UiServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # the page went away mid-response (window closed, reload): not worth a traceback
        log.debug("ui http request failed", exc_info=True)


def serve(root: Path) -> tuple[ThreadingHTTPServer, str]:
    """Serve ``root`` on a free 127.0.0.1 port and return the page URL. The socket listens before
    the window opens: pywebview's own server starts in a thread and returns before it listens, so
    the first page load could be refused (seen on Linux)."""
    httpd = _UiServer(("127.0.0.1", 0),
                      functools.partial(_StaticHandler, directory=str(root)))
    threading.Thread(target=httpd.serve_forever, name="ui-http", daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/index.html"


class WebApp:
    """The Python side of the window: dispatches bridge calls and batches events to the page."""

    def __init__(self, session: Session | None = None, *, packages=None, envs=None):
        self.session = session or Session()
        self.packages = packages or PackagesService(self.session)
        self.envs = envs or EnvService(self.session)
        self.window: Any = None
        self.ready = threading.Event()               # the page called init()
        self.dom_bound = threading.Event()           # drag and drop wired (or found unavailable)
        self._pending: list[tuple[str, Any]] = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._closed = threading.Event()
        self._geometry: dict[str, Any] = dict(self.session.settings.get("window") or {})
        self.session.subscribe(self.push)

    # ------------------------------------------------------------------ bridge
    def dispatch(self, method: str, args=None, kwargs=None) -> dict:
        try:
            fn = self._resolve(str(method))
            return {"ok": True, "result": fn(*(args or ()), **(kwargs or {}))}
        except UserError as e:
            return {"ok": False, "error": str(e)}
        except Busy:
            return {"ok": False, "error": self.session.t("pkg.doctor_busy")}
        except Exception as e:                       # never let a UI call take the app down
            log.exception("bridge call %s failed", method)
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def _resolve(self, method: str):
        if method in APP_METHODS:
            return getattr(self, method)
        owner, _, name = method.rpartition(".")
        tables = {"": (self.session, SESSION_METHODS), "packages": (self.packages, PACKAGES_METHODS),
                  "envs": (self.envs, ENVS_METHODS)}
        if owner in tables and name in tables[owner][1]:
            return getattr(tables[owner][0], name)
        raise UserError(f"unknown method: {method}")

    # ------------------------------------------------------------------ events
    def push(self, event: str, data: Any) -> None:
        with self._lock:
            self._pending.append((event, data))
        self._wake.set()

    def take_batch(self) -> list[dict]:
        with self._lock:
            pending, self._pending = self._pending, []
        newest = {event: i for i, (event, _data) in enumerate(pending) if event in SNAPSHOTS}
        return [{"event": e, "data": d} for i, (e, d) in enumerate(pending)
                if e not in SNAPSHOTS or newest[e] == i]

    def flush(self) -> bool:
        if not self.ready.is_set() or self.window is None or self._closed.is_set():
            return False
        batch = self.take_batch()
        if not batch:
            return False
        payload = json.dumps(batch, ensure_ascii=True, default=str)   # ASCII: safe inside JS
        try:
            self.window.run_js(f"window.__srEvents && window.__srEvents({payload})")
        except Exception:                            # the window is closing
            log.debug("event flush failed", exc_info=True)
        return True

    def flush_loop(self) -> None:
        while not self._closed.is_set():
            if self._wake.wait(0.5):
                self._wake.clear()
                time.sleep(FLUSH_DELAY)
                self.flush()

    # ------------------------------------------------------------------ app methods
    def init(self) -> dict:
        """The page loaded: hand it the whole picture (and start the first scan)."""
        with self._lock:
            self._pending.clear()                    # the snapshot below replaces them
        self.ready.set()
        if self.session.report is None and not self.session.jobs.busy():
            self.session.rescan()
        return {"state": self.session.state(), "strings": self.session.strings(),
                "packages": self.packages.state(), "envs": self.envs.state()}

    def set_lang(self, lang: str) -> None:
        self.session.set_lang(lang)
        self.push("strings", self.session.strings())
        self.push("packages", self.packages.state())       # their titles are translated too
        self.push("envs", self.envs.state())

    def set_theme(self, theme: str) -> None:
        self.session.set_theme(theme)
        self.apply_titlebar()

    def _dialog(self, kind: int, **kw) -> str | None:
        if self.window is None:
            return None
        result = self.window.create_file_dialog(kind, **kw)
        if not result:
            return None
        return str(result[0] if isinstance(result, (list, tuple)) else result)

    def pick_folder(self, initial: str | None = None) -> str | None:
        return self._dialog(20, directory=initial or "")           # webview.FileDialog.FOLDER

    def pick_open(self, kind: str) -> str | None:
        return self._dialog(10, file_types=FILE_TYPES.get(kind, ()))   # FileDialog.OPEN

    def pick_save(self, kind: str, filename: str = "") -> str | None:
        return self._dialog(30, save_filename=filename,               # FileDialog.SAVE
                            file_types=FILE_TYPES.get(kind, ()))

    def pick_project(self) -> None:
        path = self.pick_folder(self.session.project_dir or None)
        if path:
            self.session.set_profile("project", path)

    def add_python(self) -> None:
        path = self.pick_open("python")
        if path:
            self.session.add_custom_target(path)

    def export_report(self) -> dict | None:
        path = self.pick_save("json", "setup-ready-report.json")
        return {"message": self.session.export_report(path)} if path else None

    def save_log(self, job_id: int) -> dict | None:
        lines = self.session.job_log(int(job_id))
        path = self.pick_save("log", f"setup-ready-job-{int(job_id)}.txt")
        if not path:
            return None
        _atomic_write_text(path, "\n".join(lines) + "\n")
        return {"message": self.session.t("pkg.req_saved", path=path)}

    def about(self) -> dict:
        return {"message": self.session.t("about.text")}

    def open_url(self, url: str) -> None:
        url = str(url or "")
        if not url.startswith(("https://", "http://")):    # never a local file or program
            raise UserError(f"not a web address: {url}")
        self.session.open_external(url)

    # ------------------------------------------------------------------ window
    def on_drop(self, event: dict) -> None:
        """A folder or requirements file dropped on the window: check that project."""
        files = ((event or {}).get("dataTransfer") or {}).get("files") or []
        path = next((f.get("pywebviewFullPath") for f in files
                     if isinstance(f, dict) and f.get("pywebviewFullPath")), None)
        if not path:
            return
        try:
            self.session.set_profile("project", path)
        except UserError as e:
            self.push("notice", {"text": str(e), "tone": "error"})

    def on_loaded(self, window, home: str) -> None:
        """Every page load. Any page but the app's own (a file or link dropped on the window
        before drag and drop is bound, say) gets no events and is sent back home."""
        current = str(window.get_current_url() or "")
        if current and not current.startswith(home.split("#", 1)[0]):
            log.warning("left the app page for %s: going back", current[:200])
            self.ready.clear()
            window.load_url(home)
            return
        self.bind_dom(window)

    def bind_dom(self, window) -> None:
        try:
            from webview.dom import DOMEventHandler
            window.dom.document.events.dragover += DOMEventHandler(lambda _e: None,
                                                                   prevent_default=True,
                                                                   debounce=200)
            window.dom.document.events.drop += DOMEventHandler(self.on_drop, prevent_default=True)
        except Exception:
            log.debug("drag and drop is not available", exc_info=True)
        finally:
            self.dom_bound.set()

    def remember_geometry(self, window) -> None:
        try:
            if not self._geometry.get("maximized"):
                self._geometry.update(width=int(window.width), height=int(window.height),
                                      x=int(window.x), y=int(window.y))
        except Exception:
            pass

    def on_maximized(self, maximized: bool) -> None:
        self._geometry["maximized"] = maximized

    def on_closing(self) -> None:
        """The window is about to close: stop pushing events and remember where it was."""
        self.close()
        if self.window is not None:                  # never moved or resized: no event came
            self.remember_geometry(self.window)
        self.session.settings.set("window", self._geometry)

    def apply_titlebar(self) -> None:
        """Windows draws the title bar itself: match it to a dark theme (best effort)."""
        if sys.platform != "win32" or self.window is None:
            return
        try:
            import ctypes
            hwnd = int(self.window.native.Handle.ToInt64())
            on = ctypes.c_int(1 if is_dark(self.session.theme) else 0)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(on),   # IMMERSIVE_DARK_MODE
                                                       ctypes.sizeof(on))
        except Exception:
            log.debug("dark title bar not applied", exc_info=True)

    def close(self) -> None:
        self._closed.set()
        self._wake.set()


class Bridge:
    """The page's only entry point. pywebview exposes public methods only, so ``_app`` and
    ``_key`` stay hidden. It hands this object to whatever page the window shows, so a call must
    carry the key that only the app's own page has: it is in that page's URL, made per launch."""

    def __init__(self, app: WebApp, key: str):
        self._app = app
        self._key = key

    def call(self, method: str, args=None, kwargs=None, key=None) -> dict:
        if not hmac.compare_digest(str(key or ""), self._key):
            log.warning("refused a bridge call without the page key: %s", str(method)[:80])
            return {"ok": False, "error": "refused: not the setup-ready page"}
        return self._app.dispatch(method, args or [], kwargs or {})


def _no_console() -> bool:
    """A windowed launch: the frozen app, or the setup-ready-gui launcher (pythonw)."""
    return getattr(sys, "frozen", False) or sys.stderr is None


def tell_user(title: str, text: str) -> None:
    """Show a message even from a windowed launch, where nothing printed is seen."""
    if sys.stderr is not None:
        print(f"{title}\n{text}", file=sys.stderr)
    if sys.platform == "win32" and _no_console():
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)
        except Exception:
            pass


def fallback(reason: str, fix: str, *, report: bool = True) -> int:
    """No webview: say why and how to fix it, then show the report in the terminal instead."""
    tell_user("setup-ready", f"The desktop window could not start: {reason}\nFix: {fix}\n")
    if not report or sys.stdout is None:             # no terminal to show the report in
        return 1
    from . import doctor
    return doctor.main([])


def _screens(webview) -> list[tuple[int, int, int, int]]:
    try:
        return [(int(s.x), int(s.y), int(s.width), int(s.height)) for s in webview.screens]
    except Exception:
        return []


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="setup-ready-gui", description="setup-ready desktop window")
    p.add_argument("--self-check", action="store_true",
                   help="open the window hidden, check the UI loads, exit 0 (CI)")
    p.add_argument("--debug", action="store_true", help="enable the web inspector")
    args = p.parse_args(argv)

    if not (WEB_DIR / "index.html").is_file():
        tell_user("setup-ready", f"The UI files are missing from {WEB_DIR}. Reinstall setup-ready.")
        return 2
    if gui := linux_gui():
        os.environ["PYWEBVIEW_GUI"] = gui            # before webview.screens picks a backend
        winproc.APP_ONLY_ENV.add("PYWEBVIEW_GUI")
    if (platform.system() == "Linux" and userns_restricted()
            and "QTWEBENGINE_DISABLE_SANDBOX" not in os.environ):
        # the page is this app's own local UI, locked to its origin (links open in the browser),
        # so its renderer may run unsandboxed rather than not at all; children never inherit it
        os.environ["QTWEBENGINE_DISABLE_SANDBOX"] = "1"
        winproc.APP_ONLY_ENV.add("QTWEBENGINE_DISABLE_SANDBOX")
    try:
        import webview
    except ImportError as e:
        return fallback(f"pywebview is not installed ({e})", 'pip install "setup-ready[gui]"',
                        report=not args.self_check)

    app = WebApp()
    geo = window_geometry(app.session.settings.get("window") or {}, _screens(webview))
    dark = is_dark(app.session.theme)
    httpd, url = serve(WEB_DIR)
    key = secrets.token_urlsafe(32)
    home = f"{url}#k={key}"                          # the fragment never reaches the server log
    window = webview.create_window(
        "setup-ready", url=home, js_api=Bridge(app, key),
        width=geo["width"], height=geo["height"], x=geo.get("x"), y=geo.get("y"),
        min_size=MIN_SIZE, maximized=geo["maximized"], hidden=args.self_check,
        background_color=BACKGROUND["dark" if dark else "light"], text_select=True)
    if window is None:                               # only for a window made after start()
        raise RuntimeError("pywebview did not create the window")
    app.window = window
    window.events.loaded += lambda: app.on_loaded(window, home)
    window.events.shown += app.apply_titlebar
    window.events.resized += lambda *_: app.remember_geometry(window)
    window.events.moved += lambda *_: app.remember_geometry(window)
    window.events.maximized += lambda *_: app.on_maximized(True)
    window.events.restored += lambda *_: app.on_maximized(False)
    window.events.closing += app.on_closing
    window.events.closed += app.close
    threading.Thread(target=app.flush_loop, name="ui-events", daemon=True).start()

    started = time.monotonic()
    if args.self_check:
        def watch():
            ok = app.ready.wait(60)
            app.dom_bound.wait(10)                   # closing mid-binding makes pywebview log errors
            print(f"self-check: {'ok' if ok else 'FAILED'} "
                  f"(UI {'loaded' if ok else 'did not load'} in {time.monotonic() - started:.1f}s)",
                  flush=True)
            app.close()
            window.destroy()
        threading.Thread(target=watch, name="self-check", daemon=True).start()

    try:
        webview.start(debug=args.debug, private_mode=True,
                      icon=str(WEB_DIR / ("app.ico" if sys.platform == "win32" else "app.png")))
    except Exception as e:
        if platform.system() == "Linux":
            fix = linux_fix()
        elif sys.platform == "win32":
            fix = ("install the Microsoft Edge WebView2 Runtime: "
                   "https://developer.microsoft.com/microsoft-edge/webview2/")
        else:
            fix = 'pip install --upgrade "setup-ready[gui]"'
        return fallback(str(e), fix, report=not args.self_check)
    finally:
        app.close()
        httpd.shutdown()
        app.session.shutdown()
    return 0 if (app.ready.is_set() or not args.self_check) else 1


if __name__ == "__main__":
    raise SystemExit(main())
