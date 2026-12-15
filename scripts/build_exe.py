"""Build the standalone setup-ready binaries with PyInstaller.

    python scripts/build_exe.py            # console doctor only
    python scripts/build_exe.py --gui      # desktop GUI only
    python scripts/build_exe.py --all      # both (release build)

Prereqs in the build environment (per OS - PyInstaller cannot cross-compile):
    pip install -e ".[build]"              # pyinstaller + opencv + pyserial (console doctor)
    pip install -e ".[build,gui]"          # + pywebview for the desktop GUI (--gui / --all)
    (cd frontend && npm ci && npm run build) # the web UI the GUI binary bundles

Produces dist/setup-ready and/or dist/setup-ready-gui (with .exe on Windows).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "packaging"
SPECS = {
    "console": PKG / "setup-ready.spec",
    "gui": PKG / "setup-ready-gui.spec",
}
ARTIFACTS = {
    "console": "setup-ready",
    "gui": "setup-ready-gui",
}


def _build_one(which: str) -> int:
    spec = SPECS[which]
    if not spec.exists():
        print(f"spec not found: {spec}", file=sys.stderr)
        return 2
    cmd = [sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm", str(spec)]
    print("$ " + " ".join(cmd))
    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        print(f"PyInstaller build failed for {which} ({spec.name}).", file=sys.stderr)
        return rc
    name = ARTIFACTS[which] + (".exe" if os.name == "nt" else "")
    out = ROOT / "dist" / name
    print(f"built: {out}" if out.exists() else f"build finished; check {ROOT / 'dist'}")
    return 0


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if "--all" in args:
        targets = ["console", "gui"]
    elif "--gui" in args:
        targets = ["gui"]
    else:
        targets = ["console"]
    for which in targets:
        rc = _build_one(which)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
