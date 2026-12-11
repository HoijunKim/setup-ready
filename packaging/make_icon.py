"""Generate the Windows .ico (+ a 256px PNG) for the doctor binaries from the app-logo SVG.

The runtime window icon is drawn programmatically (doctor_gui._app_icon), but the .exe FILE icon
shown in Explorer / the taskbar is a separate embedded resource that PyInstaller only sets when the
spec passes ``icon=``. This renders the same accent ECG-pulse logo to a multi-resolution .ico so the
binary carries the real app icon, not PyInstaller's default.

Run in an env with PySide6 + Pillow (the dev .venv):  python packaging/make_icon.py
Commits packaging/setup-ready.ico, which both specs reference.
"""
import io
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from PIL import Image                                    # noqa: E402
from PySide6 import QtCore, QtGui                        # noqa: E402
from PySide6.QtSvg import QSvgRenderer                   # noqa: E402

from setup_ready import icons, theme                       # noqa: E402

SIZE = 256
ICO_SIZES = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def render_png_bytes(size: int) -> bytes:
    svg = icons.app_logo_svg(theme.ACCENT["light"])      # emerald accent + white pulse glyph
    renderer = QSvgRenderer(QtCore.QByteArray(svg.encode("utf-8")))
    img = QtGui.QImage(size, size, QtGui.QImage.Format.Format_ARGB32)
    img.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(img)
    renderer.render(painter)
    painter.end()
    ba = QtCore.QByteArray()
    buf = QtCore.QBuffer(ba)
    buf.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    buf.close()
    return bytes(ba)


def main():
    if QtGui.QGuiApplication.instance() is None:
        QtGui.QGuiApplication([])                         # QImage/QPainter need an application
    pil = Image.open(io.BytesIO(render_png_bytes(SIZE)))
    ico_path = os.path.join(HERE, "setup-ready.ico")
    png_path = os.path.join(HERE, "setup-ready.png")
    pil.save(ico_path, format="ICO", sizes=ICO_SIZES)    # multi-resolution Windows icon
    pil.save(png_path)                                    # 256px PNG (for docs / a future .icns)
    print(f"wrote {ico_path} ({os.path.getsize(ico_path)} bytes) + {png_path}")


if __name__ == "__main__":
    main()
