"""Tests for the doctor GUI translations."""
from setup_ready import i18n


def test_tr_en_ko():
    assert i18n.tr("menu.file", "en") == "File"
    assert i18n.tr("menu.file", "ko") == "파일"


def test_tr_formats_named_fields():
    assert i18n.tr("remedy.install_dist", "en", dist="numpy") == "Install numpy"
    assert "numpy" in i18n.tr("remedy.install_dist", "ko", dist="numpy")


def test_tr_missing_key_returns_key():
    assert i18n.tr("no.such.key", "en") == "no.such.key"


def test_tr_unknown_lang_falls_back_to_en():
    assert i18n.tr("menu.file", "zz") == "File"


def test_every_string_has_both_languages():
    for key, entry in i18n.STRINGS.items():
        assert set(entry) == {"en", "ko"}, key
        assert entry["en"] and entry["ko"], key


def test_no_banned_dash_or_dot_chars():
    # Repo convention: plain ASCII '-' only, never em/en dash, middle dot, or bullet.
    banned = {"—": "em dash", "–": "en dash", "·": "middle dot",
              "•": "bullet", "‒": "figure dash", "―": "horizontal bar",
              "－": "fullwidth hyphen"}
    for key, entry in i18n.STRINGS.items():
        for lang, text in entry.items():
            bad = set(text) & set(banned)
            assert not bad, (key, lang, [banned[c] for c in bad])


def test_new_backend_keys_have_en_ko():
    for key in ("pkg.force_pip", "pkg.channels", "pkg.dry_run", "pkg.cancel",
                "pkg.cancelled", "pkg.solving", "pkg.warn_base", "pkg.warn_pip_in_conda",
                "pkg.mixed_env", "pkg.conda_clean", "pkg.not_on_conda",
                "pkg.preview_plan", "pkg.op_failed"):
        s = i18n.STRINGS[key]
        assert s.get("en") and s.get("ko"), key


def test_env_lifecycle_keys_have_en_ko():
    for key in ("action.environments", "pkg.envs", "pkg.create_venv", "pkg.create_conda",
                "pkg.clone_env", "pkg.export_env", "pkg.import_env", "pkg.delete_env",
                "pkg.env_name", "pkg.py_version", "pkg.target_dir", "pkg.base_python",
                "pkg.source_env", "pkg.from_history", "pkg.no_builds", "pkg.system_site",
                "pkg.upgrade_deps", "pkg.without_pip", "pkg.import_into_current", "pkg.prune",
                "pkg.prune_warn", "pkg.from_history_warn",
                "pkg.confirm_delete", "pkg.type_to_confirm", "pkg.cannot_delete_base",
                "pkg.cannot_delete_active", "pkg.cannot_delete_running", "pkg.not_a_venv",
                "pkg.not_a_conda_env", "pkg.dir_not_empty", "pkg.dir_not_writable",
                "pkg.need_target_dir", "pkg.env_exists", "pkg.bad_env_name",
                "pkg.bad_py_version", "pkg.no_conda", "pkg.no_python", "pkg.low_disk",
                "pkg.creating", "pkg.exporting",
                "pkg.deleting", "pkg.create_done", "pkg.delete_done", "pkg.delete_failed",
                "pkg.validate_failed", "pkg.offer_delete_partial", "pkg.freeze_warn",
                "pkg.same_as_base", "pkg.doctor_busy"):
        s = i18n.STRINGS[key]
        assert s.get("en") and s.get("ko"), key


def test_every_check_in_the_source_has_a_human_row_title():
    import pathlib
    import re

    src = pathlib.Path(i18n.__file__).parent
    names = set()
    for f in src.glob("*.py"):
        text = f.read_text(encoding="utf-8")
        names |= set(re.findall(r'Check\(\s*"([a-z_]+)"', text))
        names |= set(re.findall(r'\bname="([a-z_]+)"', text))
        names |= set(re.findall(r'name=f"([a-z]+):', text))        # dep:<profile>:<dist> family
        names |= set(re.findall(r'Check\(\s*f"([a-z]+):', text))   # profile:/tool:/req: families
    assert {"python_version", "webcam", "dep", "profile", "tool", "req"} <= names
    titled_by_profile = {"profile"}                                # row_title uses the profile label
    missing = sorted(n for n in names - titled_by_profile if "check." + n not in i18n.STRINGS)
    assert not missing, missing
