"""Pure tests for the theme token module (no Qt, no subprocess, no network)."""
from setup_ready import theme


def test_detect_mode_by_luminance():
    assert theme.detect_mode((30, 30, 30)) == "dark"
    assert theme.detect_mode((245, 245, 245)) == "light"
    assert theme.detect_mode((0, 0, 0)) == "dark"
    assert theme.detect_mode((255, 255, 255)) == "light"


def test_token_resolves_both_modes():
    for mode in ("light", "dark"):
        for role in ("bg", "surface", "surface_alt", "border", "text", "text_muted",
                     "accent", "accent_hover"):
            v = theme.token(role, mode)
            assert isinstance(v, str) and v.startswith("#") and len(v) == 7


def test_token_unknown_role_raises():
    import pytest
    with pytest.raises(KeyError):
        theme.token("no_such_role", "light")


def test_status_color_semantic_and_ready_alias():
    for mode in ("light", "dark"):
        for sev in ("pass", "warn", "fail", "info"):
            assert theme.status_color(sev, mode).startswith("#")
        # 'ready' aliases the accent so the verdict card reuses one color source
        assert theme.status_color("ready", mode) == theme.token("accent", mode)


def test_status_color_unknown_raises():
    import pytest
    with pytest.raises(KeyError):
        theme.status_color("bogus", "light")


def test_every_token_and_status_role_has_both_modes():
    for role, entry in theme.TOKENS.items():
        assert set(entry) == {"light", "dark"}, role
    for sev, entry in theme.STATUS.items():
        assert set(entry) == {"light", "dark"}, sev


def test_qss_contains_accent_and_key_selectors():
    for mode in ("light", "dark"):
        s = theme.qss(mode)
        assert isinstance(s, str) and len(s) > 200
        assert theme.token("accent", mode).lower() in s.lower()
        assert 'sev=' in s                       # the verdict card selector
        assert 'statTile' in s                   # the stat-tile card selector
        assert 'chip=' in s                      # the stat-icon / count severity selector
        assert 'badge=' in s                     # the badge selector


def test_qss_leaves_checkbox_to_native_style():
    # Any QCheckBox rule flips Qt to the CSS box model, where the empty box is invisible and a data-URI
    # tick does not paint on Windows. We intentionally style NO checkbox rule -> native Fusion indicator.
    for mode in ("light", "dark"):
        assert "QCheckBox" not in theme.qss(mode)


def test_qss_has_no_banned_dash_or_dot_chars():
    banned = set("—–·•‒―－")
    for mode in ("light", "dark"):
        assert not (set(theme.qss(mode)) & banned)


def test_palette_maps_are_hex_for_both_modes():
    for mode in ("light", "dark"):
        pal = theme.palette(mode)
        assert pal and all(str(v).startswith("#") and len(v) == 7 for v in pal.values())
