"""User preferences in one JSON file, shared by the desktop and terminal UIs.

Stored under the per-user config folder (``%APPDATA%\\setup-ready`` on Windows,
``~/Library/Application Support/setup-ready`` on macOS, ``$XDG_CONFIG_HOME/setup-ready`` or
``~/.config/setup-ready`` elsewhere). ``SETUP_READY_CONFIG_DIR`` overrides the folder (tests).
A missing or unreadable file means defaults; every change is written atomically.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import threading
from typing import Any

from .gui_model import _atomic_write_text

MAX_RECENT = 8

DEFAULTS: dict[str, Any] = {
    "lang": None,                  # None: follow the OS language
    "theme": "auto",               # auto | light | dark
    "profile": "all",
    "project_dir": "",
    "recent_projects": [],
    "python": "",                  # last picked target interpreter ("" = automatic)
    "custom_pythons": [],          # interpreters the user added by path
    "window": {},                  # {width, height, x, y, maximized}
    "pkg.channels": "conda-forge",
    "pkg.force_pip": False,
    "pkg.dry_run": True,
}


def config_dir(environ=None, system=None, home=None) -> str:
    env = os.environ if environ is None else environ
    if env.get("SETUP_READY_CONFIG_DIR"):
        return env["SETUP_READY_CONFIG_DIR"]
    system = system or platform.system()
    home = home or os.path.expanduser("~")
    if system == "Windows":
        base = env.get("APPDATA") or os.path.join(home, "AppData", "Roaming")
    elif system == "Darwin":
        base = os.path.join(home, "Library", "Application Support")
    else:
        base = env.get("XDG_CONFIG_HOME") or os.path.join(home, ".config")
    return os.path.join(base, "setup-ready")


def system_lang(environ=None, system=None, ui_langid=None) -> str:
    """'ko' when the OS user interface is Korean, else 'en'."""
    system = system or platform.system()
    if system == "Windows":
        if ui_langid is None:
            ui_langid = 0
            if sys.platform == "win32":
                try:
                    import ctypes
                    ui_langid = ctypes.windll.kernel32.GetUserDefaultUILanguage()
                except Exception:
                    pass
        return "ko" if (int(ui_langid) & 0x3FF) == 0x12 else "en"   # LANG_KOREAN
    env = os.environ if environ is None else environ
    for var in ("LC_ALL", "LC_MESSAGES", "LANG", "LANGUAGE"):
        if env.get(var):
            return "ko" if env[var].lower().startswith("ko") else "en"
    return "en"


class Settings:
    def __init__(self, path: str | None = None):
        self.path = path or os.path.join(config_dir(), "settings.json")
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {}
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                self._data = data
        except (OSError, ValueError):
            pass                                  # first run, or a damaged file: defaults

    def get(self, key: str) -> Any:
        if key in self._data:
            return self._data[key]
        default = DEFAULTS.get(key)
        return list(default) if isinstance(default, list) else (
            dict(default) if isinstance(default, dict) else default)

    def set(self, key: str, value: Any) -> None:
        self.update({key: value})

    def update(self, values: dict[str, Any]) -> None:
        with self._lock:
            self._data.update(values)
            snapshot = json.dumps(self._data, ensure_ascii=False, indent=2, sort_keys=True)
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            _atomic_write_text(self.path, snapshot)
        except OSError:
            pass                                  # a read-only profile must not break the app

    @property
    def lang(self) -> str:
        stored = self.get("lang")
        return stored if stored in ("en", "ko") else system_lang()

    def add_recent_project(self, path: str) -> list[str]:
        return self._push("recent_projects", path)

    def add_custom_python(self, path: str) -> list[str]:
        return self._push("custom_pythons", path)

    def _push(self, key: str, path: str) -> list[str]:
        """Put ``path`` first in a remembered list (no duplicates, at most MAX_RECENT)."""
        norm = os.path.normcase(os.path.normpath(path))
        items = [p for p in self.get(key)
                 if isinstance(p, str) and os.path.normcase(os.path.normpath(p)) != norm]
        items = [path, *items][:MAX_RECENT]
        self.set(key, items)
        return items
