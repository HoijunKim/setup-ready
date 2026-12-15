"""Draw the app logo (an emerald rounded square with a white ECG pulse) into every file that
carries it: the .exe icon and PNG the PyInstaller specs use, and the window icon and favicon of
the web UI. The shape is defined once here, so the files cannot drift apart.

Run in any env with Pillow:  python packaging/make_icon.py
Then rebuild the web UI (npm run build in frontend/) and commit the files it lists.
"""
import os

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
PUBLIC = os.path.join(HERE, "..", "frontend", "public")

ACCENT, GLYPH = "#047857", "#FFFFFF"                 # the theme's light-mode accent
BOX = (4, 4, 60, 60)                                 # on a 64-unit canvas
RADIUS, STROKE = 15, 4
PULSE = [(13, 34), (21, 34), (25, 23), (31, 45), (35, 32), (38, 39), (47, 39)]
ICO_SIZES = [(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def svg() -> str:
    path = "M" + " L".join(f"{x} {y}" for x, y in PULSE)
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">'
            f'<rect x="{BOX[0]}" y="{BOX[1]}" width="{BOX[2] - BOX[0]}" height="{BOX[3] - BOX[1]}" '
            f'rx="{RADIUS}" fill="{ACCENT}"/><path d="{path}" fill="none" stroke="{GLYPH}" '
            f'stroke-width="{STROKE}" stroke-linecap="round" stroke-linejoin="round"/></svg>\n')


def render(size: int) -> Image.Image:
    """Draw at 4x and scale down: Pillow does not anti-alias shapes itself."""
    k = size * 4 / 64
    img = Image.new("RGBA", (size * 4, size * 4), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([v * k for v in BOX], radius=RADIUS * k, fill=ACCENT)
    pts = [(x * k, y * k) for x, y in PULSE]
    w = STROKE * k
    d.line(pts, fill=GLYPH, width=round(w), joint="curve")
    for x, y in (pts[0], pts[-1]):                   # round line caps
        d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=GLYPH)
    return img.resize((size, size), Image.Resampling.LANCZOS)


def main():
    big = render(256)
    outputs = []
    for folder, ico, png in ((HERE, "setup-ready.ico", "setup-ready.png"),
                             (PUBLIC, "app.ico", "app.png")):
        big.save(os.path.join(folder, ico), format="ICO", sizes=ICO_SIZES)
        big.save(os.path.join(folder, png))
        outputs += [os.path.join(folder, ico), os.path.join(folder, png)]
    with open(os.path.join(PUBLIC, "favicon.svg"), "w", encoding="utf-8", newline="\n") as f:
        f.write(svg())
    outputs.append(os.path.join(PUBLIC, "favicon.svg"))
    for path in outputs:
        print(f"wrote {os.path.normpath(path)} ({os.path.getsize(path)} bytes)")


if __name__ == "__main__":
    main()
