"""Central visual theme for the doctor GUI - pure token + stylesheet logic, no Qt.

Accent is emerald on a graphite-neutral surface set; every role resolves for both 'light' and 'dark'.
The doctor computes the mode from the OS window background (detect_mode) and applies qss(mode) +
palette(mode). Keeping this Qt-free makes the whole visual system unit-testable and identical across
the main window and both dialogs. Semantic status colors are fixed: pass=green, warn=amber, fail=red,
info=blue (the accent emerald is a deeper teal-green, kept distinct from the pass status green).
"""

ACCENT = {"light": "#059669", "dark": "#10B981"}          # emerald
ACCENT_HOVER = {"light": "#047857", "dark": "#34D399"}

STATUS = {                                                # fixed semantic colors, per mode
    "pass": {"light": "#16A34A", "dark": "#4ADE80"},
    "warn": {"light": "#B45309", "dark": "#FBBF24"},
    "fail": {"light": "#B91C1C", "dark": "#F87171"},
    "info": {"light": "#1D4ED8", "dark": "#60A5FA"},
}

TOKENS = {                                                # graphite neutrals
    "bg":          {"light": "#F3F4F6", "dark": "#15181C"},
    "surface":     {"light": "#FFFFFF", "dark": "#1E232A"},
    "surface_alt": {"light": "#ECEEF1", "dark": "#262C34"},
    "border":      {"light": "#D7DBE0", "dark": "#333A43"},
    "text":        {"light": "#111827", "dark": "#E6E9ED"},
    "text_muted":  {"light": "#6B7280", "dark": "#99A2AD"},
    "accent":      ACCENT,
    "accent_hover": ACCENT_HOVER,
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
    return "rgba({}, {}, {}, {})".format(r, g, b, alpha)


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
        "HighlightedText": "#FFFFFF",
        "ToolTipBase": token("surface", mode),
        "ToolTipText": token("text", mode),
        "PlaceholderText": token("text_muted", mode),
    }


def _rule(selector, body):
    return "{} {{ {} }}".format(selector, body)


def qss(mode):
    """The full app-wide stylesheet for `mode`. Contains the accent hex plus the sev/tile/badge
    selectors the widgets key off."""
    c = {role: token(role, mode) for role in TOKENS}
    a, ah = c["accent"], c["accent_hover"]
    parts = [
        _rule("QMainWindow, QDialog", "background:{bg};".format(**c)),
        _rule("QWidget", "color:{text}; font-size:10pt;".format(**c)),
        _rule("QLabel", "background:transparent;"),
        _rule("QToolBar",
              "background:{surface}; border:0; border-bottom:1px solid {border}; "
              "padding:5px 8px; spacing:4px;".format(**c)),
        _rule("QToolButton",
              "color:{text}; padding:5px 10px; border-radius:6px; background:transparent;".format(**c)),
        # hover/checked use a soft accent TINT and keep the text+icon dark, so nothing goes invisible
        _rule("QToolButton:hover", "background:{}; color:{};".format(_tint(a, 0.14), c["text"])),
        _rule("QToolButton:pressed", "background:{};".format(_tint(a, 0.22))),
        _rule("QToolButton:checked", "background:{}; color:{};".format(_tint(a, 0.18), a)),
        _rule("QToolButton:focus", "background:{}; outline:0;".format(_tint(a, 0.10))),
        _rule("QPushButton",
              "background:{}; color:#FFFFFF; border:0; border-radius:6px; padding:6px 14px;".format(a)),
        _rule("QPushButton:hover", "background:{}; color:#FFFFFF;".format(ah)),
        _rule("QPushButton:disabled",
              "background:{surface_alt}; color:{text_muted};".format(**c)),
        _rule('QPushButton[flat="true"]',
              "background:transparent; color:{text}; border:1px solid {border};".format(**c)),
        _rule('QPushButton[flat="true"]:hover', "border-color:{};".format(a)),
        _rule('QPushButton[danger="true"]',
              "background:transparent; color:{f}; border:1px solid {f};".format(
                  f=status_color("fail", mode))),
        _rule('QPushButton[danger="true"]:hover',
              "background:{};".format(_tint(status_color("fail", mode), 0.12))),
        _rule("QLineEdit, QComboBox, QSpinBox",
              "background:{surface}; color:{text}; border:1px solid {border}; "
              "border-radius:6px; padding:4px 8px;".format(**c)),
        _rule("QLineEdit:focus, QComboBox:focus", "border:1px solid {};".format(a)),
        _rule("QComboBox QAbstractItemView",
              "background:{surface}; color:{text}; border:1px solid {border}; "
              "selection-background-color:{a}; selection-color:#FFFFFF; outline:0;".format(a=a, **c)),
        _rule("QMenu", "background:{surface}; color:{text}; border:1px solid {border}; "
                       "border-radius:8px; padding:4px;".format(**c)),
        _rule("QMenu::item", "padding:5px 22px; border-radius:5px; background:transparent;"),
        _rule("QMenu::item:selected", "background:{}; color:#FFFFFF;".format(a)),
        # NO QCheckBox rule on purpose: any QCheckBox stylesheet makes Qt draw the indicator via the
        # CSS box model, where an unchecked box renders invisible and a data-URI check does not paint
        # reliably on Windows. The native Fusion indicator (driven by the palette) shows both a visible
        # empty box AND a real checkmark, so we leave checkboxes to the style + palette.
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
        parts.append(_rule('QFrame#verdictCard[sev="{}"]'.format(sev),
                           "border-left:4px solid {c}; background:{t};".format(
                               c=col, t=_tint(col, 0.10))))
    # stat tiles: a compact metric card - caption + icon on top, a big semantic count below, and a
    # thin severity bar down the left edge (severity color lives in the bar + count, calm neutral body)
    parts.append(_rule("QFrame#statTile",
                       "background:{surface}; border:1px solid {border}; border-radius:10px;".format(**c)))
    parts.append(_rule("QLabel#statCount", "font-size:22pt; font-weight:700; background:transparent;"))
    parts.append(_rule("QLabel#statCaption",
                       "color:{text_muted}; font-size:9pt; background:transparent;".format(**c)))
    parts.append(_rule("QLabel#statIcon", "background:transparent;"))
    for sev in ("pass", "warn", "fail", "info"):
        col = status_color(sev, mode)
        parts.append(_rule('QFrame#statTile[chip="{}"]'.format(sev),
                           "border-left:3px solid {c}; background:{surface}; border-top:1px solid "
                           "{border}; border-right:1px solid {border}; border-bottom:1px solid "
                           "{border}; border-radius:10px;".format(c=col, **c)))
        parts.append(_rule('QFrame#statTile[chip="{}"]:hover'.format(sev),
                           "background:{};".format(_tint(col, 0.06))))
        parts.append(_rule('QFrame#statTile[chip="{}"][active="true"]'.format(sev),
                           "border:1px solid {c}; border-left:3px solid {c}; "
                           "background:{t};".format(c=col, t=_tint(col, 0.10))))
        parts.append(_rule('QLabel#statCount[chip="{}"]'.format(sev), "color:{};".format(col)))
        parts.append(_rule('QLabel[badge="{}"]'.format(sev),
                           "color:{c}; background:{t}; border-radius:8px; padding:1px 8px; "
                           "font-weight:600;".format(c=col, t=_tint(col, 0.15))))
    return "\n".join(parts)
