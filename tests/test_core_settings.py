import json
import os

from setup_ready import core_settings
from setup_ready.core_settings import Settings, config_dir, system_lang


def test_config_dir_per_platform():
    assert config_dir({"SETUP_READY_CONFIG_DIR": "/x"}) == "/x"
    assert config_dir({"APPDATA": "C:/Users/u/AppData/Roaming"}, "Windows", "C:/Users/u") == \
        os.path.join("C:/Users/u/AppData/Roaming", "setup-ready")
    assert config_dir({}, "Darwin", "/Users/u") == \
        os.path.join("/Users/u", "Library", "Application Support", "setup-ready")
    assert config_dir({"XDG_CONFIG_HOME": "/cfg"}, "Linux", "/home/u") == \
        os.path.join("/cfg", "setup-ready")
    assert config_dir({}, "Linux", "/home/u") == os.path.join("/home/u", ".config", "setup-ready")


def test_system_lang_follows_the_os_ui_language():
    assert system_lang(system="Windows", ui_langid=0x0412) == "ko"      # ko-KR
    assert system_lang(system="Windows", ui_langid=0x0409) == "en"      # en-US
    assert system_lang({"LANG": "ko_KR.UTF-8"}, "Linux") == "ko"
    assert system_lang({"LC_ALL": "C.UTF-8", "LANG": "ko_KR.UTF-8"}, "Linux") == "en"
    assert system_lang({}, "Darwin") == "en"


def test_defaults_persistence_and_a_damaged_file(tmp_path, monkeypatch):
    path = tmp_path / "sub" / "settings.json"
    s = Settings(str(path))
    assert s.get("theme") == "auto" and s.get("recent_projects") == []
    s.get("recent_projects").append("mutated")                       # defaults are copies
    assert s.get("recent_projects") == []
    s.update({"theme": "dark", "lang": "ko"})
    assert json.loads(path.read_text(encoding="utf-8"))["theme"] == "dark"
    assert Settings(str(path)).lang == "ko"
    path.write_text("{not json", encoding="utf-8")
    assert Settings(str(path)).get("theme") == "auto"
    monkeypatch.setattr(core_settings, "system_lang", lambda: "en")
    assert Settings(str(tmp_path / "none.json")).lang == "en"        # unset: the OS decides


def test_recent_projects_dedupe_and_cap(tmp_path):
    s = Settings(str(tmp_path / "s.json"))
    for i in range(10):
        s.add_recent_project(f"/p/{i}")
    recent = s.add_recent_project("/p/3")
    assert recent[0] == "/p/3" and len(recent) == core_settings.MAX_RECENT
    assert recent.count("/p/3") == 1


def test_an_unwritable_location_does_not_raise(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    s = Settings(str(blocker / "settings.json"))                     # parent is a file
    s.set("theme", "light")
    assert s.get("theme") == "light"                                 # kept in memory
