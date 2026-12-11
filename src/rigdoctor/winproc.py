"""Suppress the flashing console window that a subprocess pops from a windowed GUI app.

The doctor GUI ships as a windowed (console=False) binary, so every child process it spawns
(conda/pip, nvidia-smi, interpreter probes, remedies, self-tests) would briefly flash its own
console window on Windows. ``CREATE_NO_WINDOW`` gives the child no console at all. No-op off
Windows, so the same call sites stay correct on macOS/Linux and in a normal interpreter."""
from __future__ import annotations

import subprocess
import sys

# Only defined on Windows; 0 elsewhere so the OR below is a no-op.
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def no_window_kwargs(extra_flags: int = 0) -> dict:
    """subprocess kwargs that give a child no console window on Windows (no flash); empty on
    other platforms. ``extra_flags`` is OR-ed into creationflags (e.g. CREATE_NEW_PROCESS_GROUP)."""
    if sys.platform == "win32":
        return {"creationflags": CREATE_NO_WINDOW | extra_flags}
    return {"creationflags": extra_flags} if extra_flags else {}
