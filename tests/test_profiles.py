"""Tests for the use-case profile lens (pure)."""
from setup_ready import i18n, profiles


def test_profiles_have_valid_fields_and_i18n():
    ids = {p.id for p in profiles.PROFILES}
    assert {"all", "ai", "training", "labeling", "acquisition"} <= ids
    for p in profiles.PROFILES:
        assert p.label_key in i18n.STRINGS, p.id
        assert p.categories and p.features                 # never empty


def test_get_falls_back_to_all():
    assert profiles.get("ai").id == "ai"
    assert profiles.get("nope").id == "all"
    assert profiles.get("").id == "all"
    assert profiles.get(None).id == "all"


def test_shows_filters_by_category_and_feature():
    ai = profiles.get("ai")
    assert profiles.shows(ai, "gpu/torch")                 # AI cares about GPU/torch
    assert not profiles.shows(ai, "devices")               # ...but not webcam/serial
    assert profiles.shows(ai, "dependencies", "train")     # ...and the train (torch) deps
    assert not profiles.shows(ai, "dependencies", "label")  # ...not the labeling deps

    lab = profiles.get("labeling")
    assert profiles.shows(lab, "devices")                  # labeling needs the camera
    assert profiles.shows(lab, "dependencies", "label")
    assert not profiles.shows(lab, "gpu/torch")

    all_ = profiles.get("all")
    for cat in ("system", "dependencies", "gpu/torch", "devices", "workspace"):
        assert profiles.shows(all_, cat)


def test_test_ids_per_profile():
    assert "gpu" in profiles.test_ids(profiles.get("training"))
    assert "camera" in profiles.test_ids(profiles.get("acquisition"))
    assert "autolabel" in profiles.test_ids(profiles.get("labeling"))
    assert "accelerator" in profiles.test_ids(profiles.get("ai"))
