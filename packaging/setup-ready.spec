# PyInstaller spec for the standalone setup-ready binary (onefile, per-OS).
#
#   pyinstaller packaging/setup-ready.spec        # or: python scripts/build_exe.py
#
# Bundles opencv (cv2) + pyserial as hardware tools for the native device checks. Does NOT
# bundle numpy/scipy/torch/mediapipe/etc - those are what the doctor CHECKS on the target
# interpreter, not tools of the binary (see the design spec).
import os

# PyInstaller 6 removed the bytecode cipher (block_cipher/cipher=); passing it now raises
# TypeError. Do not reintroduce it.
ROOT = os.path.dirname(SPECPATH)                    # repo root (packaging/ lives under it)
ENTRY = os.path.join(SPECPATH, "cli_entry.py")

a = Analysis(
    [ENTRY],
    pathex=[os.path.join(ROOT, "src")],
    binaries=[],
    datas=[],
    hiddenimports=["serial", "serial.tools", "serial.tools.list_ports", "cv2"],
    hookspath=[],
    runtime_hooks=[],
    excludes=["torch", "mediapipe", "matplotlib", "streamlit", "pandas", "sklearn",
              "scipy", "pytest", "IPython", "tkinter"],
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="setup-ready",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    icon=os.path.join(SPECPATH, "setup-ready.ico"),   # the app-logo .exe icon (make_icon.py)
)
