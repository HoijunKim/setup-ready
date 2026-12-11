"""Pure tests for the SVG icon set (no Qt)."""
from xml.dom import minidom

import pytest

from setup_ready import icons


def test_svg_is_wellformed_and_colored():
    for name in icons.names():
        s = icons.svg(name, "#123456")
        minidom.parseString(s)                        # valid XML or raises
        assert s.startswith("<svg") and "#123456" in s
        assert "COLOR" not in s                        # placeholder fully substituted


def test_unknown_icon_raises():
    with pytest.raises(KeyError):
        icons.svg("no_such_icon")


def test_status_icons_present():
    for sev in icons.STATUS_ICONS:
        assert sev in icons.names()


def test_action_and_theme_icons_present():
    # dialog action-button + theme-menu icons the GUI wires by name
    for name in ("install", "import", "trash", "upgrade", "create", "clone", "cancel",
                 "sun", "moon", "auto"):
        assert name in icons.names()


def test_app_logo_is_wellformed_and_uses_accent():
    s = icons.app_logo_svg("#6366F1")
    minidom.parseString(s)
    assert "#6366F1" in s and "ACCENT" not in s and "GLYPH" not in s


def test_no_banned_glyph_chars_in_any_svg():
    banned = set("—–·•●▶◀★")
    for name in icons.names():
        assert not (set(icons.svg(name)) & banned)
    assert not (set(icons.app_logo_svg()) & banned)
