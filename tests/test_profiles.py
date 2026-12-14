"""Tests for the use-case profiles (pure data)."""
from setup_ready import i18n, profiles


def test_profiles_have_valid_fields_and_i18n():
    ids = profiles.ids()
    assert ids[0] == "all" and ids[-1] == "project"
    assert {"pytorch", "huggingface", "yolo", "comfyui", "whisper", "llm", "vision"} <= set(ids)
    for p in profiles.PROFILES:
        assert p.label_key in i18n.STRINGS, p.id
        assert p.categories and set(p.categories) <= set(profiles.CATEGORIES), p.id
        assert p.tests, p.id
    for p in profiles.PRESETS:
        assert p.packages and any(pkg.required for pkg in p.packages), p.id


def test_get_falls_back_to_the_overview():
    assert profiles.get("yolo").id == "yolo"
    assert profiles.get("nope") is profiles.ALL
    assert profiles.get("") is profiles.ALL
    assert profiles.get(None) is profiles.ALL


def test_presets_follow_upstream_requirements():
    by = {p.id: p for p in profiles.PRESETS}
    yolo = {pkg.dist: pkg for pkg in by["yolo"].packages}
    assert yolo["opencv-python"].import_name == "cv2" and yolo["opencv-python"].min_version == "4.7.0"
    assert "devices" in by["yolo"].categories and "camera" in by["yolo"].tests
    assert by["comfyui"].min_python == (3, 12) and by["comfyui"].min_vram_gb == 4
    assert by["whisper"].tools == ("ffmpeg",)
    assert by["huggingface"].min_python == (3, 11)
    assert "gpu/torch" not in by["vision"].categories


def test_probe_packages_is_the_deduplicated_union():
    pkgs = profiles.probe_packages()
    dists = [d for d, _ in pkgs]
    assert len(dists) == len(set(dists))
    assert ("opencv-python", "cv2") in pkgs and ("llama-cpp-python", "llama_cpp") in pkgs
    assert {pkg.dist for p in profiles.PRESETS for pkg in p.packages} == set(dists)


def test_test_ids_per_profile():
    assert profiles.test_ids(profiles.get("llm")) == ("cpu",)
    assert "camera" in profiles.test_ids(profiles.get("vision"))
    assert "accelerator" in profiles.test_ids(profiles.ALL)
