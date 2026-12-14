"""Child-process helpers: no console flash, and no imports from the working directory.

Suppress the flashing console window that a subprocess pops from a windowed GUI app.

The doctor GUI ships as a windowed (console=False) binary, so every child process it spawns
(conda/pip, nvidia-smi, interpreter probes, remedies, self-tests) would briefly flash its own
console window on Windows. ``CREATE_NO_WINDOW`` gives the child no console at all. No-op off
Windows, so the same call sites stay correct on macOS/Linux and in a normal interpreter."""
from __future__ import annotations

import subprocess
import sys

# Only defined on Windows; 0 elsewhere so the OR below is a no-op.
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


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
