"""The desktop window's Python side (gui_web), without a real webview: the bridge allowlist and
error mapping, event batching, dialogs through a fake window, geometry and the static server."""
import json
import sys
import urllib.error
import urllib.request

import pytest

from setup_ready import envtype, gui_web, health
from setup_ready.core_jobs import Busy
from setup_ready.core_session import Session, UserError
from setup_ready.core_settings import Settings


class FakeWindow:
    """The parts of a pywebview window WebApp touches."""

    def __init__(self, dialog=None, fail_js=False):
        self.dialog = dialog
        self.dialogs = []
        self.js = []
        self.fail_js = fail_js
        self.width, self.height, self.x, self.y = 1100, 700, 30, 40

    def create_file_dialog(self, kind, **kw):
        self.dialogs.append((kind, kw))
        return self.dialog

    def run_js(self, script):
        if self.fail_js:
            raise RuntimeError("disposed")
        self.js.append(script)


def _app(tmp_path, **kw):
    opened = []
    s = Session(settings=Settings(str(tmp_path / "s.json")),
                build_report=lambda **k: health.HealthReport(), frozen=False, conda_exe=None,
                targets=lambda: [("current", sys.executable)], opener=lambda k, t: opened.append(t),
                env_info=envtype.EnvInfo("venv", "venv", "x", sys.prefix, False))
    app = gui_web.WebApp(s)
    app.window = kw.get("window")
    return app, s, opened


# ---------------------------------------------------------------- bridge
def test_dispatch_reaches_only_allowlisted_methods(tmp_path):
    app, s, _ = _app(tmp_path)
    assert app.dispatch("about") == {"ok": True, "result": {"message": s.t("about.text")}}
    for name in ("shutdown", "_emit", "packages._changed", "envs._start", "jobs.start_argv",
                 "settings.set", "close", "nope.refresh"):
        out = app.dispatch(name)
        assert out["ok"] is False and out["error"] == f"unknown method: {name}"


def test_the_bridge_answers_only_the_page_holding_the_launch_key(tmp_path):
    app, _s, _ = _app(tmp_path)
    bridge = gui_web.Bridge(app, "k3y")
    assert bridge.call("about", key="k3y")["ok"] is True
    for wrong in (None, "", "k3", "k3yy"):          # any other page the window may show
        assert bridge.call("rescan", key=wrong) == {"ok": False,
                                                    "error": "refused: not the setup-ready page"}
    assert not any(hasattr(bridge, n) for n in ("app", "key"))   # pywebview exposes public names


def test_a_foreign_page_is_sent_back_home_and_gets_no_events(tmp_path):
    app, _s, _ = _app(tmp_path)
    home = "http://127.0.0.1:5/index.html#k=abc"

    class Win(FakeWindow):
        url = "file:///C:/Users/x/Downloads/evil.html"

        def __init__(self):
            super().__init__()
            self.loaded = []

        def get_current_url(self):
            return self.url

        def load_url(self, url):
            self.loaded.append(url)

    win = Win()
    app.ready.set()
    app.on_loaded(win, home)
    assert win.loaded == [home] and not app.ready.is_set() and not app.dom_bound.is_set()
    win.url = "http://127.0.0.1:5/index.html#k=abc"
    app.on_loaded(win, home)                         # the app page: drag and drop gets bound
    assert win.loaded == [home] and app.dom_bound.is_set()


def test_dispatch_maps_errors_to_a_reply_and_never_raises(tmp_path, monkeypatch):
    app, s, _ = _app(tmp_path)
    assert app.dispatch("open_url", ["file:///C:/Windows/notepad.exe"]) == \
        {"ok": False, "error": "not a web address: file:///C:/Windows/notepad.exe"}

    def busy():
        raise Busy("job")
    monkeypatch.setattr(s, "rescan", busy)
    assert app.dispatch("rescan") == {"ok": False, "error": s.t("pkg.doctor_busy")}

    def boom():
        raise KeyError("x")
    monkeypatch.setattr(s, "rescan", boom)
    assert app.dispatch("rescan") == {"ok": False, "error": "KeyError: 'x'"}
    assert app.dispatch("set_lang", [], {"bogus": 1})["ok"] is False   # bad arguments


def test_open_url_opens_web_addresses_only(tmp_path):
    app, _, opened = _app(tmp_path)
    app.open_url("https://pypi.org/project/numpy/")
    assert opened == ["https://pypi.org/project/numpy/"]
    for bad in ("", "javascript:alert(1)", "C:\\x.exe", "ms-settings:privacy"):
        with pytest.raises(UserError):
            app.open_url(bad)


# ---------------------------------------------------------------- events
def test_take_batch_keeps_only_the_newest_snapshot_in_order(tmp_path):
    app, _, _ = _app(tmp_path)
    app.take_batch()
    for e, d in [("state", 1), ("job.line", "a"), ("packages", 1), ("state", 2), ("job.line", "b")]:
        app.push(e, d)
    assert app.take_batch() == [{"event": "job.line", "data": "a"},
                                {"event": "packages", "data": 1},
                                {"event": "state", "data": 2},
                                {"event": "job.line", "data": "b"}]
    assert app.take_batch() == []


def test_flush_sends_ascii_json_once_ready_and_stops_when_closed(tmp_path):
    w = FakeWindow()
    app, _, _ = _app(tmp_path, window=w)
    app.take_batch()
    app.push("notice", {"text": "한글 \u2028"})
    assert app.flush() is False and w.js == []         # the page has not called init yet
    app.ready.set()
    assert app.flush() is True
    script = w.js[0]
    assert script.isascii() and script.startswith("window.__srEvents && window.__srEvents(")
    batch = json.loads(script[script.index("(", 30) + 1:-1])
    assert batch == [{"event": "notice", "data": {"text": "한글 \u2028"}}]
    assert app.flush() is False                        # nothing pending
    app.push("x", 1)
    app.close()
    assert app.flush() is False and len(w.js) == 1


def test_flush_survives_a_closing_window(tmp_path):
    app, _, _ = _app(tmp_path, window=FakeWindow(fail_js=True))
    app.ready.set()
    app.push("x", 1)
    assert app.flush() is True                         # logged, not raised


def test_init_hands_over_everything_and_starts_the_first_scan(tmp_path):
    app, s, _ = _app(tmp_path)
    app.push("stale", 1)
    out = app.init()
    assert app.ready.is_set() and set(out) == {"state", "strings", "packages", "envs"}
    assert out["strings"]["web.nav.dashboard"] == s.t("web.nav.dashboard")
    assert ("stale", 1) not in app._pending
    assert s.jobs.wait_idle(10) and s.report is not None


def test_set_lang_pushes_translated_snapshots(tmp_path):
    app, s, _ = _app(tmp_path)
    app.take_batch()
    app.set_lang("ko")
    events = [e["event"] for e in app.take_batch()]
    assert s.lang == "ko" and {"strings", "packages", "envs"} <= set(events)


# ---------------------------------------------------------------- dialogs
def test_dialogs_go_through_the_window_and_return_one_path(tmp_path):
    w = FakeWindow(dialog=[str(tmp_path)])
    app, _, _ = _app(tmp_path, window=w)
    assert app.pick_folder() == str(tmp_path) and w.dialogs[-1][0] == 20
    assert app.pick_open("requirements") == str(tmp_path)
    assert w.dialogs[-1] == (10, {"file_types": gui_web.FILE_TYPES["requirements"]})
    assert app.pick_save("json", "r.json") == str(tmp_path)
    assert w.dialogs[-1][0] == 30 and w.dialogs[-1][1]["save_filename"] == "r.json"
    w.dialog = str(tmp_path)                           # a plain string from some backends
    assert app.pick_folder() == str(tmp_path)
    w.dialog = None                                    # cancelled
    assert app.pick_folder() is None and app.export_report() is None
    app.window = None
    assert app.pick_open("json") is None


def test_pick_project_checks_the_chosen_folder(tmp_path):
    app, s, _ = _app(tmp_path, window=FakeWindow(dialog=[str(tmp_path)]))
    app.pick_project()
    assert s.profile.id == "project" and s.project_dir == str(tmp_path)


def test_add_python_adds_and_selects_an_interpreter(tmp_path):
    app, s, _ = _app(tmp_path, window=FakeWindow(dialog=[sys.executable]))
    app.add_python()
    assert s.python == sys.executable


def test_export_report_and_save_log_write_the_chosen_file(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    app, s, _ = _app(tmp_path, window=FakeWindow(dialog=[str(out / "r.json")]))
    job_id = s.rescan().id
    assert s.jobs.wait_idle(10)
    assert app.export_report()["message"]
    assert json.loads((out / "r.json").read_text(encoding="utf-8"))
    app.window.dialog = [str(out / "log.txt")]
    assert app.save_log(job_id)["message"] == s.t("pkg.req_saved", path=str(out / "log.txt"))
    assert (out / "log.txt").read_text(encoding="utf-8").endswith("\n")
    app.window.dialog = None
    assert app.save_log(job_id) is None


# ---------------------------------------------------------------- window
def test_on_drop_checks_the_dropped_project(tmp_path):
    app, s, _ = _app(tmp_path)
    app.on_drop({"dataTransfer": {"files": [{"name": "x"}]}})          # no full path: ignored
    app.on_drop({})
    assert s.profile.id != "project"
    app.on_drop({"dataTransfer": {"files": [{"pywebviewFullPath": str(tmp_path)}]}})
    assert s.profile.id == "project" and s.project_dir == str(tmp_path)
    app.take_batch()
    app.on_drop({"dataTransfer": {"files": [{"pywebviewFullPath": str(tmp_path / "gone")}]}})
    assert {"event": "notice", "data": {"text": s.t("profile.project_missing"),
                                        "tone": "error"}} in app.take_batch()


def test_closing_remembers_where_the_window_was(tmp_path):
    app, s, _ = _app(tmp_path, window=FakeWindow())
    app.on_closing()
    assert s.settings.get("window") == {"width": 1100, "height": 700, "x": 30, "y": 40}
    app.on_maximized(True)
    app.window.width = 5000                            # maximized: keep the restored size
    app.on_closing()
    assert s.settings.get("window")["width"] == 1100 and s.settings.get("window")["maximized"]


def test_window_geometry_restores_only_what_still_fits():
    screen = [(0, 0, 1920, 1080)]
    assert gui_web.window_geometry({}, screen) == {"width": 1280, "height": 840, "maximized": False}
    assert gui_web.window_geometry({"width": 100, "height": 99999, "x": 10, "y": 20}, screen) == \
        {"width": 960, "height": 3000, "maximized": False, "x": 10, "y": 20}
    unplugged = gui_web.window_geometry({"x": 3000, "y": 100}, screen)
    assert "x" not in unplugged                        # that monitor is gone: let the OS place it
    assert gui_web.window_geometry({"width": "wide", "x": "1"}, screen)["width"] == 1280


def test_linux_gui_picks_qt_only_without_gtk(monkeypatch):
    monkeypatch.delenv("PYWEBVIEW_GUI", raising=False)
    monkeypatch.setattr(gui_web.platform, "system", lambda: "Linux")
    monkeypatch.setattr(gui_web.importlib.util, "find_spec", lambda name: None)
    assert gui_web.linux_gui() == "qt"
    monkeypatch.setattr(gui_web.importlib.util, "find_spec", lambda name: object())
    assert gui_web.linux_gui() is None
    monkeypatch.setenv("PYWEBVIEW_GUI", "gtk")
    assert gui_web.linux_gui() is None
    monkeypatch.setattr(gui_web.platform, "system", lambda: "Windows")
    assert gui_web.linux_gui() is None


def test_userns_restriction_is_read_from_the_kernel_setting(tmp_path):
    flag = tmp_path / "restrict"
    flag.write_text("1\n", encoding="ascii")
    assert gui_web.userns_restricted(str(flag)) is True
    flag.write_text("0\n", encoding="ascii")
    assert gui_web.userns_restricted(str(flag)) is False
    assert gui_web.userns_restricted(str(tmp_path / "absent")) is False   # not Linux / old kernel


@pytest.mark.parametrize("tool, word", [("apt", "libnss3"), ("dnf", "nss"), ("pacman", "-S"),
                                        ("zypper", "mozilla-nss"), (None, "distribution")])
def test_linux_fix_names_the_package_manager_command(monkeypatch, tool, word):
    monkeypatch.setattr(gui_web.shutil, "which", lambda name: name if name == tool else None)
    assert word in gui_web.linux_fix()


def test_is_dark_follows_the_setting_then_the_system(monkeypatch):
    assert isinstance(gui_web.system_dark(), bool)     # reads this machine, never raises
    monkeypatch.setattr(gui_web, "system_dark", lambda: True)
    assert gui_web.is_dark("dark") and gui_web.is_dark("auto") and not gui_web.is_dark("light")


# ---------------------------------------------------------------- static server
def test_serve_returns_files_with_fixed_types_and_no_listing(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<p>hi</p>", encoding="utf-8")
    (tmp_path / "assets" / "a.js").write_text("export {}", encoding="utf-8")
    (tmp_path.parent / "secret.txt").write_text("no", encoding="utf-8")
    httpd, url = gui_web.serve(tmp_path)
    try:
        assert url.startswith("http://127.0.0.1:") and url.endswith("/index.html")
        with urllib.request.urlopen(url, timeout=5) as r:
            assert r.read() == b"<p>hi</p>" and r.headers["Content-Type"].startswith("text/html")
            assert r.headers["Content-Security-Policy"] == gui_web.CSP
            assert "script-src 'self' 'unsafe-eval';" in gui_web.CSP   # no inline script
        base = url.rsplit("/", 1)[0]
        with urllib.request.urlopen(base + "/assets/a.js", timeout=5) as r:
            assert r.headers["Content-Type"].startswith("text/javascript")
        for path in ("/assets/", "/../secret.txt", "/%2e%2e/secret.txt", "/missing.js"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(base + path, timeout=5)
            assert e.value.code == 404
    finally:
        httpd.shutdown()


# ---------------------------------------------------------------- start-up
def test_main_without_ui_files_says_reinstall(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gui_web, "WEB_DIR", tmp_path)
    assert gui_web.main(["--self-check"]) == 2
    assert "Reinstall setup-ready" in capsys.readouterr().err


def test_main_without_pywebview_explains_and_falls_back(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "webview", None)  # import webview -> ImportError
    assert gui_web.main(["--self-check"]) == 1         # self-check: no report, just fail
    err = capsys.readouterr().err
    assert "pywebview is not installed" in err and 'pip install "setup-ready[gui]"' in err
    called = []
    monkeypatch.setattr("setup_ready.doctor.main", lambda argv: called.append(argv) or 0)
    assert gui_web.main([]) == 0 and called == [[]]    # the terminal report instead
