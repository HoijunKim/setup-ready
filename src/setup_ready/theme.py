"""Central visual theme for the doctor GUI - pure token + stylesheet logic, no Qt.

Accent is emerald on a graphite-neutral surface set; every role resolves for both 'light' and 'dark'.
The doctor computes the mode from the OS window background (detect_mode) and applies qss(mode) +
palette(mode). Keeping this Qt-free makes the whole visual system unit-testable and identical across
the main window and both dialogs. Semantic status colors are fixed: pass=green, warn=amber, fail=red,
info=blue (the accent emerald is a deeper teal-green, kept distinct from the pass status green).
"""

ACCENT = {"light": "#047857", "dark": "#10B981"}          # emerald
ACCENT_HOVER = {"light": "#065F46", "dark": "#34D399"}
# text drawn ON the accent fill: white on the deep light-mode emerald, near-black on the bright
# dark-mode one (white on #10B981 is only 2.5:1). Both clear WCAG AA 4.5:1, hover included.
ON_ACCENT = {"light": "#FFFFFF", "dark": "#052E22"}

STATUS = {                                                # fixed semantic colors, per mode
    "pass": {"light": "#15803D", "dark": "#4ADE80"},
    "warn": {"light": "#B45309", "dark": "#FBBF24"},
    "fail": {"light": "#B91C1C", "dark": "#F87171"},
    "info": {"light": "#1D4ED8", "dark": "#60A5FA"},
}

TOKENS = {                                                # graphite neutrals
    "bg":          {"light": "#F3F4F6", "dark": "#15181C"},
    "surface":     {"light": "#FFFFFF", "dark": "#1E232A"},
    "surface_alt": {"light": "#ECEEF1", "dark": "#262C34"},
    "border":      {"light": "#D7DBE0", "dark": "#333A43"},
    # input / checkbox outlines: 3:1 against every surface (WCAG 1.4.11 non-text contrast)
    "border_strong": {"light": "#7C8591", "dark": "#8B95A1"},
    "text":        {"light": "#111827", "dark": "#E6E9ED"},
    "text_muted":  {"light": "#5F6673", "dark": "#99A2AD"},
    "accent":      ACCENT,
    "accent_hover": ACCENT_HOVER,
    "on_accent": ON_ACCENT,
}


def detect_mode(rgb):
    """'dark' if the (r,g,b) 0-255 window background is dark, else 'light' (relative luminance)."""
    r, g, b = rgb
    lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
    return "dark" if lum < 0.5 else "light"


def token(role, mode):
    """One resolved hex for a token role. Raises KeyError on an unknown role (catches typos)."""
    return TOKENS[role][mode]


def status_color(sev, mode):
    """Resolved hex for a severity. 'ready' aliases the accent (the verdict card reuses one source).
    Raises KeyError on an unknown severity."""
    if sev == "ready":
        return token("accent", mode)
    return STATUS[sev][mode]


def _rgb(hexstr):
    h = hexstr.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _tint(hexstr, alpha):
    r, g, b = _rgb(hexstr)
    return f"rgba({r}, {g}, {b}, {alpha})"


def palette(mode):
    """QPalette role name -> hex, for the caller to apply (keeps Qt out of this module)."""
    return {
        "Window": token("bg", mode),
        "WindowText": token("text", mode),
        "Base": token("surface", mode),
        "AlternateBase": token("surface_alt", mode),
        "Text": token("text", mode),
        "Button": token("surface", mode),
        "ButtonText": token("text", mode),
        "Highlight": token("accent", mode),
        "HighlightedText": token("on_accent", mode),
        "ToolTipBase": token("surface", mode),
        "ToolTipText": token("text", mode),
        "PlaceholderText": token("text_muted", mode),
    }


def _rule(selector, body):
    return f"{selector} {{ {body} }}"


def qss(mode, assets=None):
    """The full app-wide stylesheet for `mode`. Contains the accent hex plus the sev/tile/badge
    selectors the widgets key off. `assets` ({"arrow": path, "check": path}, PNGs the Qt side
    renders) enables the combo-arrow and checkbox-indicator rules; without it those controls stay
    native, which keeps this function pure and file-free for tests."""
    c = {role: token(role, mode) for role in TOKENS}
    a, ah, on = c["accent"], c["accent_hover"], c["on_accent"]
    parts = [
        _rule("QMainWindow, QDialog", "background:{bg};".format(**c)),
        _rule("QWidget", "color:{text}; font-size:10pt;".format(**c)),
        _rule("QLabel", "background:transparent;"),
        _rule("QToolBar",
              "background:{surface}; border:0; border-bottom:1px solid {border}; "
              "padding:5px 8px; spacing:4px;".format(**c)),
        _rule("QToolButton",
              "color:{text}; padding:5px 7px; border-radius:6px; background:transparent;".format(**c)),
        # hover/checked use a soft accent TINT and keep the text+icon dark, so nothing goes invisible
        _rule("QToolButton:hover", "background:{}; color:{};".format(_tint(a, 0.14), c["text"])),
        _rule("QToolButton:pressed", f"background:{_tint(a, 0.22)};"),
        _rule("QToolButton:checked", f"background:{_tint(a, 0.18)}; color:{a};"),
        _rule("QToolButton:focus", f"background:{_tint(a, 0.10)}; outline:0;"),
        # button tiers: primary (solid accent, the main action of a section), secondary (accent
        # outline, per-row / supporting actions), flat (neutral outline), danger (red outline).
        _rule("QPushButton",
              f"background:{a}; color:{on}; border:1px solid {a}; border-radius:6px; padding:5px 14px;"),
        _rule("QPushButton:hover", f"background:{ah}; border-color:{ah}; color:{on};"),
        _rule("QPushButton:disabled",
              "background:{surface_alt}; color:{text_muted}; border-color:{surface_alt};".format(**c)),
        _rule('QPushButton[secondary="true"]',
              f"background:transparent; color:{a}; border:1px solid {a};"),
        _rule('QPushButton[secondary="true"]:hover', f"background:{_tint(a, 0.12)}; color:{a};"),
        _rule('QPushButton[flat="true"]',
              "background:transparent; color:{text}; border:1px solid {border};".format(**c)),
        _rule('QPushButton[flat="true"]:hover', f"border-color:{a}; color:{c['text']};"),
        _rule('QPushButton[danger="true"]',
              "background:transparent; color:{f}; border:1px solid {f};".format(
                  f=status_color("fail", mode))),
        _rule('QPushButton[danger="true"]:hover',
              "background:{}; color:{};".format(_tint(status_color("fail", mode), 0.12),
                                                status_color("fail", mode))),
        _rule('QPushButton[secondary="true"]:disabled, QPushButton[flat="true"]:disabled, '
              'QPushButton[danger="true"]:disabled',
              "background:transparent; color:{text_muted}; border:1px solid {border};".format(**c)),
        # last, so it beats every variant's border at equal specificity: keyboard focus is visible
        _rule("QPushButton:focus", f"border:1px solid {c['text']};"),
        _rule("QLineEdit, QComboBox, QSpinBox",
              "background:{surface}; color:{text}; border:1px solid {border_strong}; "
              "border-radius:6px; padding:4px 8px;".format(**c)),
        _rule("QLineEdit:focus, QComboBox:focus", f"border:1px solid {a};"),
        _rule("QComboBox QAbstractItemView",
              "background:{surface}; color:{text}; border:1px solid {border}; "
              "selection-background-color:{a}; selection-color:{on}; outline:0;".format(a=a, on=on, **c)),
        _rule("QMenu", "background:{surface}; color:{text}; border:1px solid {border}; "
                       "border-radius:8px; padding:4px;".format(**c)),
        _rule("QMenu::item", "padding:5px 22px; border-radius:5px; background:transparent;"),
        _rule("QMenu::item:selected", f"background:{a}; color:{on};"),
        _rule('QLabel[muted="true"]', "color:{text_muted};".format(**c)),
        _rule('QLabel[heading="true"]', "color:{text}; font-weight:600; margin-top:6px;".format(**c)),
        _rule("QToolTip",
              "background:{surface}; color:{text}; border:1px solid {border}; padding:4px 6px;".format(**c)),
        _rule("QPlainTextEdit, QTextEdit",
              "background:{surface_alt}; color:{text}; border:1px solid {border}; "
              "border-radius:8px; font-family:'Cascadia Mono','Consolas',monospace;".format(**c)),
        _rule("QGroupBox",
              "background:{surface}; border:1px solid {border}; border-radius:10px; "
              "margin-top:10px; padding-top:6px;".format(**c)),
        _rule("QGroupBox::title",
              "subcontrol-origin:margin; left:12px; padding:0 4px; color:{text_muted};".format(**c)),
        _rule("QScrollBar:vertical",
              "background:transparent; width:10px; margin:0;"),
        _rule("QScrollBar::handle:vertical",
              "background:{border}; border-radius:5px; min-height:24px;".format(**c)),
        _rule("QScrollBar::add-line, QScrollBar::sub-line", "height:0; width:0;"),
        # verdict card: left accent bar + soft bg tint, keyed by severity
        _rule("QFrame#verdictCard",
              "border-radius:10px; padding:10px 14px; background:{surface};".format(**c)),
    ]
    for sev, col in (("ready", a), ("pass", status_color("pass", mode)),
                     ("warn", status_color("warn", mode)), ("fail", status_color("fail", mode)),
                     ("scanning", c["text_muted"])):
        parts.append(_rule(f'QFrame#verdictCard[sev="{sev}"]',
                           f"border-left:4px solid {col}; background:{_tint(col, 0.10)};"))
    # stat tiles: a compact metric card - caption + icon on top, a big semantic count below, and a
    # thin severity bar down the left edge (severity color lives in the bar + count, calm neutral body)
    parts.append(_rule("QFrame#statTile",
                       "background:{surface}; border:1px solid {border}; border-radius:10px;".format(**c)))
    parts.append(_rule("QLabel#statCount", "font-size:16pt; font-weight:700; background:transparent;"))
    parts.append(_rule("QLabel#statCaption",
                       "color:{text_muted}; background:transparent;".format(**c)))
    parts.append(_rule("QLabel#statIcon", "background:transparent;"))
    for sev in ("pass", "warn", "fail", "info"):
        col = status_color(sev, mode)
        parts.append(_rule(f'QFrame#statTile[chip="{sev}"]',
                           "border-left:3px solid {c}; background:{surface}; border-top:1px solid "
                           "{border}; border-right:1px solid {border}; border-bottom:1px solid "
                           "{border}; border-radius:10px;".format(c=col, **c)))
        parts.append(_rule(f'QFrame#statTile[chip="{sev}"]:hover',
                           f"background:{_tint(col, 0.06)};"))
        parts.append(_rule(f'QFrame#statTile[chip="{sev}"][active="true"]',
                           f"border:1px solid {col}; border-left:3px solid {col}; "
                           f"background:{_tint(col, 0.10)};"))
        parts.append(_rule(f'QFrame#statTile[chip="{sev}"]:focus',     # keyboard focus ring
                           f"border:1px solid {a}; border-left:3px solid {col};"))
        parts.append(_rule(f'QLabel#statCount[chip="{sev}"]', f"color:{col};"))
        parts.append(_rule(f'QLabel[tone="{sev}"]', f"color:{col};"))
        parts.append(_rule(f'QLabel[badge="{sev}"]',
                           f"color:{col}; background:{c['surface']}; border:1px solid {col}; "
                           "border-radius:8px; padding:1px 8px; font-weight:600;"))
    if assets:
        # Under an app stylesheet Fusion's native combo button draws a dark bevel and its checkbox
        # outline all but vanishes on white. Both are drawn here instead, from PNG files (a data:
        # URI tick does not paint reliably on Windows), with a 3:1 outline on every surface.
        bs = c["border_strong"]
        parts += [
            _rule("QComboBox::drop-down", "border:0; width:22px;"),
            _rule("QComboBox::down-arrow", f'image:url("{assets["arrow"]}"); width:10px; height:10px;'),
            _rule("QCheckBox::indicator",
                  f"width:14px; height:14px; border:1px solid {bs}; border-radius:3px; "
                  f"background:{c['surface']};"),
            _rule("QCheckBox::indicator:hover", f"border-color:{a};"),
            _rule("QCheckBox::indicator:checked",
                  f'background:{a}; border-color:{a}; image:url("{assets["check"]}");'),
            _rule("QCheckBox::indicator:disabled",
                  "background:{surface_alt}; border-color:{border};".format(**c)),
            _rule("QCheckBox::indicator:checked:disabled",
                  "background:{text_muted}; border-color:{text_muted};".format(**c)),
        ]
    return "\n".join(parts)
