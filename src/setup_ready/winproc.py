"""Child-process helpers: no console flash, and no imports from the working directory.

Suppress the flashing console window that a subprocess pops from a windowed GUI app.

The doctor GUI ships as a windowed (console=False) binary, so every child process it spawns
(conda/pip, nvidia-smi, interpreter probes, remedies, self-tests) would briefly flash its own
console window on Windows. ``CREATE_NO_WINDOW`` gives the child no console at all. No-op off
Windows, so the same call sites stay correct on macOS/Linux and in a normal interpreter."""
from __future__ import annotations

import os
import subprocess
import sys

# Only defined on Windows; 0 elsewhere so the OR below is a no-op.
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Variables the app set in its own environment for its window (the webview backend, Qt's
# sandbox switch): pip, conda and the checked interpreters must not inherit them.
APP_ONLY_ENV: set[str] = set()


# ``python -c`` / ``-m`` put the working directory first on sys.path, so a numpy.py (or a
# setup_ready/ folder) in the folder being checked would be imported - and run - instead of the
# real package. ``-P`` / PYTHONSAFEPATH fix that only on 3.11+, and the target interpreters can be
# older, so every probe script starts by dropping the working-directory entry itself.
_SAFE_PATH_PRELUDE = "import sys; sys.path[:] = [p for p in sys.path if p not in ('', '.')]\n"


def python_c(exe: str, code: str, *args: str) -> list[str]:
    """argv that runs ``code`` in interpreter ``exe`` without importing from the working dir."""
    return [exe, "-c", _SAFE_PATH_PRELUDE + code, *args]


def python_m(exe: str, module: str, *args: str) -> list[str]:
    """argv equivalent to ``exe -m module *args``, without importing from the working dir."""
    code = f"import runpy; runpy.run_module({module!r}, run_name='__main__', alter_sys=True)"
    return python_c(exe, code, *args)


def no_window_kwargs(extra_flags: int = 0) -> dict:
    """subprocess kwargs that give a child no console window on Windows (no flash); empty on
    other platforms. ``extra_flags`` is OR-ed into creationflags (e.g. CREATE_NEW_PROCESS_GROUP)."""
    if sys.platform == "win32":
        return {"creationflags": CREATE_NO_WINDOW | extra_flags}
    return {"creationflags": extra_flags} if extra_flags else {}


def child_env() -> dict:
    """Environment for a spawned interpreter / pip. A PyInstaller onefile binary prepends
    its extraction dir (_MEIPASS, full of bundled .so/.dylib) to LD_LIBRARY_PATH /
    DYLD_LIBRARY_PATH and saves the original as ``*_ORIG``. A child that inherits the
    polluted path can dlopen the bundle's mismatched libs (libssl/libstdc++/...) and die at
    import, so restore the originals (or drop the var if it was bundle-only). Variables the app set
    for its own window (``APP_ONLY_ENV``) are left out too."""
    env = {k: v for k, v in os.environ.items() if k not in APP_ONLY_ENV}
    if getattr(sys, "frozen", False):
        # PyInstaller only sets/backs up the per-platform loader-path var; it never touches
        # LD_PRELOAD / DYLD_INSERT_LIBRARIES, so those are always user-set - leave them.
        for var in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
            orig = env.get(var + "_ORIG")
            if orig is not None:
                env[var] = orig                 # restore what PyInstaller saved
            elif var in env:
                env.pop(var, None)              # bundle-only (no _ORIG) -> unset it
    return env


_SHELL_SPECIAL = frozenset(' \t<>|&;()^!~=*?"\'$')


def cmd_text(argv) -> str:
    """``argv`` as a command a user can paste into a shell: arguments with spaces or shell
    metacharacters are double-quoted, so ``numpy>=2`` is not read as a redirect. Display only;
    commands are always run from the list itself."""
    def q(arg):
        arg = str(arg)
        if arg and not _SHELL_SPECIAL.intersection(arg):
            return arg
        return '"' + arg.replace('"', '\\"') + '"'
    return " ".join(q(a) for a in argv)
