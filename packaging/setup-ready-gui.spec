# PyInstaller spec for the standalone setup-ready-gui desktop binary (onefile, per-OS).
#
#   pyinstaller packaging/setup-ready-gui.spec   # or: python scripts/build_exe.py --all
#
# Bundles PySide6/shiboken (the desktop UI) plus opencv (cv2) + pyserial for the native device
# checks. Does NOT bundle numpy/scipy/torch/mediapipe/etc - those are what the doctor CHECKS on
# the target interpreter, not tools of the binary. console=False: a windowed app, no console.
#
# PyInstaller 6 removed the bytecode cipher (block_cipher/cipher=); do not reintroduce it.
import os

from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.dirname(SPECPATH)                    # repo root (packaging/ lives under it)
ENTRY = os.path.join(SPECPATH, "gui_entry.py")

# PySide6's hooks pull in the Qt runtime; pull the pure-python shims we import explicitly too.
hidden = ["serial", "serial.tools", "serial.tools.list_ports", "cv2"]
hidden += collect_submodules("setup_ready")

a = Analysis(
    [ENTRY],
    pathex=[os.path.join(ROOT, "src")],
    binaries=[],
    datas=[],
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    # Keep the bundle lean: exclude the checked-not-bundled heavies and the other Qt bindings so
    # PyInstaller doesn't accidentally vendor a second toolkit.
    excludes=["torch", "mediapipe", "matplotlib", "streamlit", "pandas", "sklearn",
              "scipy", "pytest", "IPython", "tkinter",
              "PyQt5", "PyQt6", "PySide2"],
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
