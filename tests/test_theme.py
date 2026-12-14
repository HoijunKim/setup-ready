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


def test_qss_draws_checkbox_and_combo_arrow_only_with_image_files():
    # without rendered PNGs the controls stay native (a data: URI tick does not paint on Windows);
    # with them, the indicator and arrow come from the files, outlined at 3:1
    for mode in ("light", "dark"):
        assert "QCheckBox" not in theme.qss(mode)
        s = theme.qss(mode, {"arrow": "C:/t/arrow.png", "check": "C:/t/check.png"})
        assert 'url("C:/t/check.png")' in s and 'url("C:/t/arrow.png")' in s
        assert theme.token("border_strong", mode) in s


def test_qss_has_no_banned_dash_or_dot_chars():
    banned = set("—–·•‒―－")
    for mode in ("light", "dark"):
        assert not (set(theme.qss(mode)) & banned)


def test_palette_maps_are_hex_for_both_modes():
    for mode in ("light", "dark"):
        pal = theme.palette(mode)
        assert pal and all(str(v).startswith("#") and len(v) == 7 for v in pal.values())


def _contrast(fg, bg):
    """WCAG 2.x contrast ratio of two #RRGGBB colors."""
    def lum(h):
        r, g, b = (int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4))
        f = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
        return 0.2126 * f[0] + 0.7152 * f[1] + 0.0722 * f[2]
    hi, lo = sorted((lum(fg), lum(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_text_pairs_meet_wcag_aa():
    # every normal-size text/background pairing the theme draws must reach 4.5:1 in both modes
    for mode in ("light", "dark"):
        t = {role: theme.token(role, mode) for role in theme.TOKENS}
        pairs = [(t["on_accent"], t["accent"]), (t["on_accent"], t["accent_hover"]),
                 (t["accent"], t["surface"])]                      # secondary-button text
        for surface in ("bg", "surface", "surface_alt"):
            pairs += [(t["text"], t[surface]), (t["text_muted"], t[surface])]
            # control outlines are non-text UI boundaries: WCAG 1.4.11 asks 3:1
            assert _contrast(t["border_strong"], t[surface]) >= 3.0, (mode, surface)
        for sev in ("pass", "warn", "fail", "info"):               # badges, test results, tones
            pairs.append((theme.status_color(sev, mode), t["surface"]))
        for fg, bg in pairs:
            assert _contrast(fg, bg) >= 4.5, (mode, fg, bg, round(_contrast(fg, bg), 2))
