"""Hand-authored SVG icon set for the doctor GUI - real vector art, not glyph characters.

Each icon is a 24x24 stroke drawing; `svg(name, color)` returns a complete SVG string with the color
injected. The doctor renders these to QIcon via QtSvg (icons.py itself stays Qt-free and testable).
Status icons (pass/warn/fail/info) replace the old bullet-dot glyphs; toolbar icons give each action a
real image. Repo convention: plain ASCII only - no special dash/dot characters in any string here.
"""

_STROKE = ('<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" '
           'fill="none" stroke="COLOR" stroke-width="1.8" stroke-linecap="round" '
           'stroke-linejoin="round">{}</svg>')

# toolbar / action icons
_PATHS = {
    "rescan": '<path d="M20.5 12a8.5 8.5 0 1 1-2.5-6"/><path d="M20.5 4v5h-5"/>',
    "probe": '<circle cx="11" cy="11" r="6.5"/><path d="M20.5 20.5l-4.2-4.2"/>',
    "fix": ('<path d="M14.8 6.2a3.8 3.8 0 0 0-5.1 5.1l-5.3 5.3v2.4h2.4l5.3-5.3a3.8 3.8 0 0 0 '
            '5.1-5.1l-2.5 2.5-1.9-1.9 2-2z"/>'),
    "packages": ('<path d="M20.5 7.5 12 3 3.5 7.5 12 12l8.5-4.5z"/>'
                 '<path d="M3.5 7.5v9L12 21l8.5-4.5v-9"/><path d="M12 12v9"/>'),
    "environments": ('<path d="M12 3.2 20.4 8 12 12.8 3.6 8 12 3.2z"/>'
                     '<path d="M3.6 12 12 16.8 20.4 12"/><path d="M3.6 16 12 20.8 20.4 16"/>'),
    "export": '<path d="M12 3.5v11"/><path d="M8 10.5l4 4 4-4"/><path d="M4.5 19.5h15"/>',
    "problems": '<path d="M4 5h16l-6.2 7.6v5.9l-3.6 1.8v-7.7L4 5z"/>',
    "about": '<circle cx="12" cy="12" r="8.5"/><path d="M12 11.2v5"/><path d="M12 7.8h.01"/>',
    "language": ('<circle cx="12" cy="12" r="8.5"/><path d="M3.5 12h17"/>'
                 '<path d="M12 3.5c3 3.4 3 13.6 0 17M12 3.5c-3 3.4-3 13.6 0 17"/>'),
    # dialog action-button icons (Packages / Environments)
    "install": ('<path d="M12 3.5v8.5"/><path d="M8.2 8.3 12 12l3.8-3.7"/>'
                '<path d="M4.5 13v5a1.5 1.5 0 0 0 1.5 1.5h12a1.5 1.5 0 0 0 1.5-1.5v-5"/>'),
    "import": ('<path d="M12 3.5v8.5"/><path d="M8.2 7.2 12 3.5l3.8 3.7"/>'
               '<path d="M4.5 13v5a1.5 1.5 0 0 0 1.5 1.5h12a1.5 1.5 0 0 0 1.5-1.5v-5"/>'),
    "trash": ('<path d="M5 7h14"/><path d="M9 7V5h6v2"/><path d="M6.5 7l1 12h9l1-12"/>'
              '<path d="M10 10.5v5M14 10.5v5"/>'),
    "upgrade": '<path d="M12 20V6"/><path d="M6.5 11.5 12 6l5.5 5.5"/><path d="M7 4h10"/>',
    "create": '<rect x="4" y="4" width="16" height="16" rx="4"/><path d="M12 9v6M9 12h6"/>',
    "clone": ('<rect x="8.5" y="8.5" width="11" height="11" rx="2.5"/>'
              '<path d="M15.5 8.5V6A1.5 1.5 0 0 0 14 4.5H6A1.5 1.5 0 0 0 4.5 6v8A1.5 1.5 0 0 0 6 15.5'
              'h2.5"/>'),
    "cancel": '<path d="M6 6l12 12M18 6 6 18"/>',
    # control glyphs rendered to PNG for the stylesheet (combo arrow, checkbox tick)
    "chevron_down": '<path d="M6 9l6 6 6-6"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    # theme-menu icons
    "sun": ('<circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.3M12 19.2v2.3M4.9 4.9l1.6 1.6'
            'M17.5 17.5l1.6 1.6M2.5 12h2.3M19.2 12h2.3M4.9 19.1l1.6-1.6M17.5 6.5l1.6-1.6"/>'),
    "moon": '<path d="M20 14.5A8.5 8.5 0 1 1 9.5 4a6.6 6.6 0 0 0 10.5 10.5z"/>',
    "auto": '<rect x="3.5" y="5" width="17" height="11" rx="2"/><path d="M9 19.5h6M12 16.5v3"/>',
    # status glyphs (recolored per severity; replace the old bullet dots)
    "pass": '<circle cx="12" cy="12" r="8.5"/><path d="M8 12.3l2.7 2.7L16 9.4"/>',
    "warn": '<path d="M12 3.5l8.7 15.5H3.3L12 3.5z"/><path d="M12 10v4.2"/><path d="M12 17.4h.01"/>',
    "fail": '<circle cx="12" cy="12" r="8.5"/><path d="M9.2 9.2l5.6 5.6M14.8 9.2l-5.6 5.6"/>',
    "info": '<circle cx="12" cy="12" r="8.5"/><path d="M12 11.4v5"/><path d="M12 8h.01"/>',
}

STATUS_ICONS = ("pass", "warn", "fail", "info")


def svg(name, color="#000000"):
    """Complete SVG string for an icon, stroked in `color`. Raises KeyError on an unknown name."""
    return _STROKE.format(_PATHS[name]).replace("COLOR", color)


def app_logo_svg(accent="#6366F1", glyph="#FFFFFF"):
    """The app / window icon: an accent rounded square with a white ECG pulse line (health check)."""
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64" viewBox="0 0 64 64">'
            '<rect x="4" y="4" width="56" height="56" rx="15" fill="ACCENT"/>'
            '<path d="M13 34h8l4-11 6 22 4-13 3 7h9" fill="none" stroke="GLYPH" stroke-width="4" '
            'stroke-linecap="round" stroke-linejoin="round"/></svg>'
            ).replace("ACCENT", accent).replace("GLYPH", glyph)


def names():
    return tuple(_PATHS)
