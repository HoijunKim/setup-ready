# PyInstaller spec for the standalone setup-ready-gui desktop binary (onefile, per-OS; a .app
# bundle on macOS).
#
#   pyinstaller packaging/setup-ready-gui.spec   # or: python scripts/build_exe.py --all
#
# Bundles pywebview (the window; WebView2 on Windows, WebKit on macOS, Qt WebEngine on Linux),
# the built web UI (src/setup_ready/web, from `npm run build` in frontend/) and opencv (cv2) +
# pyserial for the native device checks. Does NOT bundle numpy/scipy/torch/mediapipe/etc -
# those are what the doctor CHECKS on the target interpreter. console=False: no console window.
#
# PyInstaller 6 removed the bytecode cipher (block_cipher/cipher=); do not reintroduce it.
import os
import re
import sys

from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.dirname(SPECPATH)                    # repo root (packaging/ lives under it)
ENTRY = os.path.join(SPECPATH, "gui_entry.py")
WEB = os.path.join(ROOT, "src", "setup_ready", "web")
with open(os.path.join(ROOT, "src", "setup_ready", "__init__.py"), encoding="utf-8") as f:
    VERSION = re.search(r'^__version__ = "([^"]+)"', f.read(), re.M).group(1)
if not os.path.isfile(os.path.join(WEB, "index.html")):
    raise SystemExit(f"the web UI is not built: run `npm ci && npm run build` in frontend/ ({WEB})")

hidden = ["serial", "serial.tools", "serial.tools.list_ports", "cv2"]
hidden += collect_submodules("setup_ready")

# Only Linux renders through Qt; elsewhere a Qt found in the build env must not be vendored.
excludes = ["torch", "mediapipe", "matplotlib", "streamlit", "pandas", "sklearn",
            "scipy", "pytest", "IPython", "tkinter", "PyQt5", "PyQt6", "PySide2"]
if sys.platform != "linux":
    excludes += ["PySide6", "shiboken6", "qtpy"]

a = Analysis(
    [ENTRY],
    pathex=[os.path.join(ROOT, "src")],
    binaries=[],
    datas=[(WEB, "setup_ready/web")],
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="setup-ready-gui",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,                    # windowed desktop app (no console window)
    disable_windowed_traceback=False,
    icon=os.path.join(SPECPATH, "setup-ready.ico"),   # the app-logo .exe icon (make_icon.py)
)

if sys.platform == "darwin":
    app = BUNDLE(
        exe,
        name="setup-ready.app",
        bundle_identifier="io.github.hoijunkim.setup-ready",
        info_plist={"NSHighResolutionCapable": True, "CFBundleShortVersionString": VERSION},
    )
