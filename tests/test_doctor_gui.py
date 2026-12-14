"""Offscreen Qt smoke tests for the doctor GUI (PySide6 required).

The whole module drives PySide6, so it is skipped as a unit on any box without the [gui]
extra - a fresh checkout / headless CI stays GREEN (skips), never 47 hard ModuleNotFoundError
failures from an import that beats the per-test guard. Pure view-model helpers that need no Qt
live in test_doctor_gui_pure.py and still run without PySide6.
"""
import os

import pytest

pytest.importorskip("PySide6")

from setup_ready import doctor_gui
from setup_ready.health import Check, HealthReport, Status


def _report():
    r = HealthReport()
    r.add(Check("python_version", "system", Status.OK, "Python 3.13"))
    r.add(Check("dep:core:numpy", "dependencies", Status.OK, "numpy 2.5", feature="core"))
    r.add(Check("dep:acquire:pyserial", "dependencies", Status.WARN,
                "pyserial not installed", feature="acquire",
                fix_dists=("pyserial",)))
    r.add(Check("webcam", "devices", Status.INFO, "opencv available"))
    return r


# --- offscreen Qt smoke ---------------------------------------------------- #

def _qapp():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_remedy_worker_runner_seam():
    _qapp()
    from setup_ready.remedies import PIP, Remedy
    rem = Remedy("x", PIP, "remedy.install_dist", argv=["pip", "install", "x"])

    def runner(cmd, emit):
        assert cmd == ["pip", "install", "x"]
        emit("hello")
        return 0

    w = doctor_gui.RemedyWorker(rem, runner=runner)
    lines, rc = [], []
    w.line.connect(lines.append)
    w.finished_rc.connect(rc.append)
    w.run()                                          # run synchronously (no thread)
    assert rc == [0] and "hello" in lines


def test_conda_remedy_includes_pip_and_uses_python_m_pip():
    _qapp()
    from setup_ready.remedies import CONDA_ENV, Remedy
    cmds = []

    def runner(cmd, emit):
        cmds.append(cmd)
        return 0

    exe = r"C:\Users\me\anaconda3\Scripts\conda.exe"      # off-PATH conda path from the remedy
    w = doctor_gui.RemedyWorker(
        Remedy("c", CONDA_ENV, "remedy.create_conda_label", conda_exe=exe), runner=runner)
    rc = []
    w.finished_rc.connect(rc.append)
    w.run()
    assert rc == [0]
    create, install = cmds[0], cmds[1]
    assert create[0] == exe and create[1] == "create" and "python=3.12" in create and "pip" in create
    assert install[:5] == [exe, "run", "--no-capture-output", "-n", "label-py312"]
    assert install[5:8] == ["python", "-m", "pip"]        # the new env's own pip, streamed live


def test_conda_remedy_micromamba_omits_no_capture_output():
    _qapp()
    from setup_ready.remedies import CONDA_ENV, Remedy
    cmds = []

    def runner(cmd, emit):
        cmds.append(cmd)
        return 0

    exe = r"C:\Users\me\micromamba.exe"                   # micromamba's run rejects the flag
    w = doctor_gui.RemedyWorker(Remedy("c", CONDA_ENV, "x", conda_exe=exe), runner=runner)
    rc = []
    w.finished_rc.connect(rc.append)
    w.run()
    assert rc == [0]
    install = cmds[1]
    assert install[0] == exe and install[1] == "run" and "--no-capture-output" not in install
    assert install[2:4] == ["-n", "label-py312"] and install[4:7] == ["python", "-m", "pip"]


def test_conda_remedy_is_idempotent_when_env_exists():
    _qapp()
    from setup_ready.remedies import CONDA_ENV, Remedy

    def runner(cmd, emit):
        return 1 if cmd[:2] == ["conda", "create"] else 0   # env already exists -> create fails

    w = doctor_gui.RemedyWorker(Remedy("c", CONDA_ENV, "x"), runner=runner)
    rc = []
    w.finished_rc.connect(rc.append)
    w.run()
    assert rc == [0]                                        # tolerated; install into existing env ok


def test_remedy_worker_no_py312_message_localized(monkeypatch):
    _qapp()
    from setup_ready import gui_workers, remedies
    from setup_ready.remedies import Remedy
    monkeypatch.setattr(gui_workers, "_find_py312", lambda: None)
    w = doctor_gui.RemedyWorker(Remedy("v", remedies.VENV_LABEL, "x"),
                                runner=lambda c, e: 0, lang="ko")
    lines = []
    w.line.connect(lines.append)
    w.run()
    assert doctor_gui.i18n.tr("remedy.no_py312_action", "ko") in lines


def test_remedy_worker_conda_ready_message_localized():
    _qapp()
    from setup_ready import remedies
    from setup_ready.remedies import CONDA_ENV, Remedy
    w = doctor_gui.RemedyWorker(Remedy("c", CONDA_ENV, "x"), runner=lambda c, e: 0, lang="ko")
    lines = []
    w.line.connect(lines.append)
    w.run()
    assert doctor_gui.i18n.tr("remedy.conda_ready", "ko", env=remedies.LABEL_CONDA_ENV) in lines


def test_test_worker_parses_pass_fail_unknown():
    _qapp()
    from setup_ready.selftest import SelfTest

    def make(lines, rc):
        def runner(cmd, emit):
            for ln in lines:
                emit(ln)
            return rc
        return runner

    for lines, rc, expect in [
        (["prep", "SRTEST:OK|4.2 TFLOPS"], 0, (True, "4.2 TFLOPS")),
        (["SRTEST:FAIL|cuda err"], 0, (False, "cuda err")),
        (["crashed"], 1, (None, "")),
    ]:
        w = doctor_gui.TestWorker(SelfTest("gpu", "test.gpu", ["py", "-c", "x"]),
                                  runner=make(lines, rc))
        got = []
        w.result.connect(got.append)
        w.run()
        assert got == [("gpu", *expect)]


def test_fs_worker_success_seam():
    _qapp()
    w = doctor_gui._FsWorker("/some/venv", deleter=lambda target: (True, ""))
    results = []
    w.done.connect(results.append)
    w.run()                                          # run synchronously (no thread)
    assert results == [(True, "")]


def test_fs_worker_deleter_exception_does_not_escape_run():
    _qapp()

    def bad_deleter(target):
        raise RuntimeError("boom: locked file")

    w = doctor_gui._FsWorker("/some/venv", deleter=bad_deleter)
    results = []
    w.done.connect(results.append)
    w.run()                                          # must not raise out of run()
    assert len(results) == 1
    ok, detail = results[0]
    assert ok is False and "boom" in detail


def test_gui_verify_section_renders_and_shows_results():
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        r = HealthReport()
        r.add(Check("torch_build", "gpu/torch", Status.OK, "torch 2.5 (CUDA 12.4) on RTX"))
        r.add(Check("webcam", "devices", Status.OK, "camera available"))
        win.report = r
        win.lang = "en"
        win.render()
        boxes = [win._body_lay.itemAt(i).widget() for i in range(win._body_lay.count())]
        assert any(isinstance(b, QtWidgets.QGroupBox) and b.objectName() == "_verify"
                   for b in boxes)                       # a Verify group is shown
        assert win._remedy_btns                          # Run + Run-all buttons registered

        # a result renders as a coloured PASS with the metric; unrun tests show 'not run yet'
        assert "not run yet" in win._test_result_label("cpu").text()
        win._test_results["gpu"] = (True, "42 TFLOPS")
        assert "PASS" in win._test_result_label("gpu").text()
        assert "42 TFLOPS" in win._test_result_label("gpu").text()

        # single-flight: run_tests refuses while busy (no worker started)
        win._busy = True
        from setup_ready.selftest import cpu_test
        win.run_tests([cpu_test("py")])
        assert win._test is None
        win._busy = False

        # finishing a self-test returns the status bar to idle (not stuck on 'working')
        win._last_scan_t = "12:00:00"
        win._scan_state = "working"
        win._test_queue = []
        win._on_test_result(("cpu", True, "ok"))
        assert win._scan_state == "idle" and "working" not in win.lbl_scan.text().lower()

        # 'problems only' hides the Verify group (it is not a problem)
        win.act_problems.setChecked(True)
        boxes = [win._body_lay.itemAt(i).widget() for i in range(win._body_lay.count())]
        assert not any(isinstance(b, QtWidgets.QGroupBox) and b.objectName() == "_verify"
                       for b in boxes)
        win.act_problems.setChecked(False)
    finally:
        app.processEvents()


def test_cancel_kills_process_tree(monkeypatch):
    _qapp()
    import subprocess

    from setup_ready.remedies import CONDA_ENV, Remedy
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (
        calls.append(a[0]), subprocess.CompletedProcess(a[0], 0))[1])
    w = doctor_gui.RemedyWorker(Remedy("c", CONDA_ENV, "x"))

    class FakeProc:
        pid = 4242

        def terminate(self):
            calls.append(["terminate"])

    w._proc = FakeProc()
    w.cancel()
    assert w._cancelled                                  # window-close cancel flag set
    if os.name == "nt":                                  # a tree kill (taskkill /T) is issued
        assert any("taskkill" in c and "/T" in c for c in calls)
        assert ["terminate"] not in calls                # it worked: no fallback needed


def test_terminate_tree_falls_back_when_tree_kill_fails(monkeypatch):
    import subprocess
    calls = []
    # taskkill exits non-zero (e.g. access denied) -> must NOT be treated as success
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 128))
    monkeypatch.setattr(doctor_gui.os, "killpg", lambda *a: (_ for _ in ()).throw(
        ProcessLookupError("gone")), raising=False)
    monkeypatch.setattr(doctor_gui.os, "getpgid", lambda pid: pid, raising=False)

    class FakeProc:
        pid = 4242

        def terminate(self):
            calls.append("terminate")

    doctor_gui._terminate_tree(FakeProc())
    assert calls == ["terminate"]


def test_remedy_worker_streams_subprocess_utf8(monkeypatch):
    _qapp()
    import subprocess

    from setup_ready.remedies import PIP, Remedy

    class FakeProc:
        def __init__(self):
            self.stdout = iter(["installing\n", "Successfully installed\n"])
        def wait(self):
            return 0

    def fake_popen(*a, **k):
        assert k.get("encoding") == "utf-8" and k.get("errors") == "replace"  # cp949-safe
        return FakeProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    rem = Remedy("x", PIP, "remedy.install_dist", argv=["pip", "install", "pkg"])
    w = doctor_gui.RemedyWorker(rem)
    lines, rc = [], []
    w.line.connect(lines.append)
    w.finished_rc.connect(rc.append)
    w.run()
    assert rc == [0] and any("Successfully" in ln for ln in lines)


def test_gui_no_problems_empty_state():
    app = _qapp()                                        # importorskip BEFORE importing PySide6
    from PySide6 import QtWidgets
    try:
        win = doctor_gui.DoctorWindow()
        r = HealthReport()
        r.add(Check("python_version", "system", Status.OK, "ok"))
        r.add(Check("webcam", "devices", Status.INFO, "info"))
        win.report = r
        win.lang = "en"
        win.act_problems.setChecked(True)                # hides OK/INFO -> nothing to show
        widgets = [win._body_lay.itemAt(i).widget() for i in range(win._body_lay.count())]
        assert not any(isinstance(w, QtWidgets.QGroupBox) for w in widgets)   # no category boxes
        labels = [w for w in widgets if isinstance(w, QtWidgets.QLabel)]
        assert any("No problems" in w.text() for w in labels)                # friendly empty state
    finally:
        app.processEvents()


def test_packages_dialog_smoke():
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False,
                                        env_lister=list)            # no initial pip list
        assert dlg.env_combo.count() >= 1                                  # target envs populated
        assert dlg.env_combo.itemText(0).startswith("Current interpreter")   # translated label
        dlg.retranslate("ko")
        assert dlg.env_combo.itemText(0).startswith("현재 인터프리터")         # follows the language

        # an invalid spec is rejected without launching a worker
        QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: None)
        dlg.spec_edit.setText("-U")
        dlg.on_install_spec()
        assert dlg._worker is None

        # a pip-list payload populates the table + curated version labels
        dlg._populate_installed('[{"name": "numpy", "version": "2.5.0"}]')
        assert dlg.table.rowCount() == 1 and dlg.table.item(0, 0).text() == "numpy"
        numpy_ver = next(v for (n, _cb, v) in dlg._curated if n == "numpy")
        assert numpy_ver.text() == "2.5.0"

        # PkgWorker runs via the injected runner and reports (kind, rc, text)
        def runner(cmd, emit):
            emit('[{"name": "pandas", "version": "2.0"}]')
            return 0
        w = doctor_gui.PkgWorker("list", ["pip", "list"], runner=runner)
        got = []
        w.done.connect(got.append)
        w.run()
        assert got == [("list", 0, '[{"name": "pandas", "version": "2.0"}]')]
        dlg.close()

        # _start retains each worker so reassigning self._worker in _on_done (install->list) does
        # not drop a still-finishing QThread (qFatal guard)
        dlg2 = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                         env_lister=list)
        dlg2._start("list", ["pip", "list"])
        assert dlg2._worker in dlg2._workers
        dlg2.close()
    finally:
        app.processEvents()


def test_reopen_packages_reuses_the_open_dialog():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        d = doctor_gui.PackagesDialog(lang="en", parent=win, auto_refresh=False,
                                      runner=lambda c, e: 0, env_lister=list)
        d.show()
        win._pkg_dialog = d
        win._open_packages()                                 # visible -> reuse, do NOT replace
        assert win._pkg_dialog is d                          # (a second dialog orphans a worker)
        d.close()
    finally:
        app.processEvents()


def test_reopen_after_close_reuses_the_same_dialog_no_leak():
    # closing a parented QDialog only HIDES it; reopening must reuse the one tracked instance,
    # not spawn a fresh parented dialog each time (which would leak hidden dialogs + their workers).
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        d = doctor_gui.PackagesDialog(lang="en", parent=win, auto_refresh=False,
                                      runner=lambda c, e: 0, env_lister=list)
        win._pkg_dialog = d
        d.show()

        def _dialog_children():
            return [c for c in win.children() if isinstance(c, doctor_gui.PackagesDialog)]

        assert len(_dialog_children()) == 1
        d.close()                                            # hidden, not destroyed
        app.processEvents()
        win._open_packages()                                 # reopen
        app.processEvents()
        assert win._pkg_dialog is d                          # SAME instance reused...
        assert len(_dialog_children()) == 1                  # ...not a fresh leaked child dialog
        d.close()
    finally:
        app.processEvents()


def test_reopen_after_close_does_not_freeze_the_ui():
    # closeEvent sets _closing=True; the reused dialog must clear it on reopen, else the reopen
    # refresh's _on_done early-returns and leaves both windows permanently disabled.
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        d = doctor_gui.PackagesDialog(lang="en", parent=win, auto_refresh=False,
                                      runner=lambda c, e: 0, env_lister=list)
        win._pkg_dialog = d
        d.show()
        d.close()                                            # sets _closing True
        app.processEvents()
        assert d._closing is True

        win._open_packages()                                 # reopen -> refresh_installed
        assert d._closing is False                           # cleared before the refresh ran
        if d._worker is not None:
            d._worker.wait()                                 # let the 'list' worker finish
        app.processEvents()                                  # deliver done -> _on_done
        assert d._busy is False                              # _set_busy(False) ran (not frozen)
        assert win.act_rescan.isEnabled()                    # parent actions re-enabled
        d.close()
    finally:
        app.processEvents()


def test_reopen_re_enumerates_target_envs(monkeypatch):
    # the dialog is reused across reopen; it must re-run _populate_envs so an env created after the
    # first open (e.g. by the doctor's own conda/venv remedy) becomes a selectable install target.
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        d = doctor_gui.PackagesDialog(lang="en", parent=win, auto_refresh=False,
                                      runner=lambda c, e: 0, env_lister=list)
        win._pkg_dialog = d

        # env_lister=lambda: [] (constructor seam) already isolates this from whatever conda is
        # actually installed on the test box: the registered-conda-envs merge in _populate_envs
        # would otherwise pull in real envs here.
        monkeypatch.setattr(doctor_gui.envtype, "list_target_pythons",
                            lambda: [("current", "/py/a")])
        d._populate_envs()
        datas = [d.env_combo.itemData(i) for i in range(d.env_combo.count())]
        assert datas == ["/py/a"]
        d.show()
        d.close()
        app.processEvents()

        monkeypatch.setattr(doctor_gui.envtype, "list_target_pythons",
                            lambda: [("current", "/py/a"), ("conda: new", "/py/b")])
        win._open_packages()                                 # reuse -> _populate_envs re-runs
        if d._worker is not None:
            d._worker.wait()
        app.processEvents()
        datas = [d.env_combo.itemData(i) for i in range(d.env_combo.count())]
        assert "/py/b" in datas                              # the new env is now selectable
        assert d.env_combo.currentData() == "/py/a"          # ...and the prior selection is kept
        d.close()
    finally:
        app.processEvents()


def test_picker_stores_targetenv_in_parallel_role(monkeypatch):
    # the picker's default role must keep carrying the plain python-exe string (existing invariant
    # relied on by _python() and by on_browse_python's dedup-by-path check); the structured
    # TargetEnv rides along in a parallel role instead of replacing it.
    app = _qapp()
    try:
        from setup_ready import envtype
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)

        monkeypatch.setattr(doctor_gui.envtype, "list_target_pythons",
                            lambda *a, **k: [("current", "/py/a"),
                                              ("conda: dev", "/opt/conda/envs/dev/bin/python")])
        monkeypatch.setattr(doctor_gui.envtype, "classify_target",
                            lambda label, py, **k: envtype.TargetEnv(
                                label, py,
                                "conda" if "conda" in label else "system",
                                "conda" if "conda" in label else "pip",
                                "dev" if "conda" in label else None,
                                "/p", "/c" if "conda" in label else None,
                                False, False))
        dlg._populate_envs()
        assert dlg.env_combo.itemData(0) == "/py/a"                 # default role unchanged
        t = dlg.env_combo.itemData(1, doctor_gui.ROLE_TARGET)
        assert isinstance(t, envtype.TargetEnv) and t.backend == "conda"
        dlg.close()
    finally:
        app.processEvents()


def test_env_lister_seam_is_used_instead_of_a_real_subprocess(monkeypatch):
    # the Task 7 review finding: _populate_envs must call the injected env_lister rather than
    # spawning a real 'conda env list' subprocess on the UI thread. Prove the seam actually wires
    # through by injecting a made-up conda env prefix and checking it lands in the combo.
    app = _qapp()
    try:
        from setup_ready import envtype
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=lambda: ["/opt/conda/envs/injected"])

        monkeypatch.setattr(doctor_gui.envtype, "list_target_pythons",
                            lambda *a, **k: [("current", "/py/a")])
        monkeypatch.setattr(doctor_gui.envtype, "classify_target",
                            lambda label, py, **k: envtype.TargetEnv(
                                label, py, "conda", "conda", "injected",
                                "/opt/conda/envs/injected", "/c", False, False))
        monkeypatch.setattr(doctor_gui.os.path, "isfile", lambda p: True)
        dlg._populate_envs()
        injected_py = envtype._env_python("/opt/conda/envs/injected")
        datas = [dlg.env_combo.itemData(i) for i in range(dlg.env_combo.count())]
        assert injected_py in datas                  # injected env's python is a combo item (default role)
        dlg.close()
    finally:
        app.processEvents()


def test_backend_accessor(monkeypatch):
    app = _qapp()
    try:
        from setup_ready import envtype
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)

        # a conda target with a resolved exe -> conda backend
        monkeypatch.setattr(dlg, "_target",
                            lambda: envtype.TargetEnv("conda: dev", "/py", "conda", "conda",
                                                      "dev", "/p", "/c", False, False))
        assert dlg._backend() == "conda"
        # conda kind but no resolved exe -> pip fallback (fix F5)
        monkeypatch.setattr(dlg, "_target",
                            lambda: envtype.TargetEnv("conda: dev", "/py", "conda", "conda",
                                                      "dev", "/p", None, False, False))
        assert dlg._backend() == "pip"
        # NOTE: the force_pip-override case is tested in Task 8 (force_pip checkbox is added there).
        dlg.close()
    finally:
        app.processEvents()


def test_force_pip_checkbox_overrides_backend(monkeypatch):
    # checking force_pip persists via the toggled -> _save_prefs signal (a real QSettings write),
    # but tests/conftest.py sandboxes QSettings to a throwaway INI dir, so no capture/restore is
    # needed here.
    app = _qapp()
    try:
        from setup_ready import envtype
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target",
                            lambda: envtype.TargetEnv("conda: dev", "/py", "conda", "conda",
                                                      "dev", "/p", "/c", False, False))
        assert dlg._backend() == "conda"
        dlg.force_pip.setChecked(True)
        assert dlg._backend() == "pip"
        dlg.close()
    finally:
        app.processEvents()


def test_chan_list_parses_field():
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        dlg.channels_edit.setText("conda-forge, bioconda ,, ")
        assert dlg._chan_list() == ("conda-forge", "bioconda")
        dlg.close()
    finally:
        app.processEvents()


def test_chan_list_blank_field_falls_back_to_conda_forge():
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        dlg.channels_edit.setText("")
        assert dlg._chan_list() == ("conda-forge",)
        dlg.channels_edit.setText("   ")
        assert dlg._chan_list() == ("conda-forge",)
        dlg.close()
    finally:
        app.processEvents()


def test_cancel_flag():
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        dlg._busy = True
        dlg._cancelled = False
        dlg._on_cancel()
        assert dlg._cancelled is True
        dlg.close()
    finally:
        app.processEvents()


def test_cancel_calls_worker_cancel_when_present():
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)

        class _FakeWorker:
            def __init__(self):
                self.cancelled = False

            def cancel(self):
                self.cancelled = True

        w = _FakeWorker()
        dlg._worker = w
        dlg._on_cancel()
        assert w.cancelled is True
        dlg.close()
    finally:
        app.processEvents()


def test_backend_toolbar_enable_disable_with_busy_state():
    # force_pip/channels_edit/dry_run follow the rest of the controls (disabled while busy); Cancel
    # and the progress bar are the inverse (live only while busy).
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        dlg.show()                                # isVisible() needs a shown top-level to mean
        app.processEvents()                       # anything; isHidden() alone doesn't need this
        assert dlg.b_cancel.isEnabled() is False
        assert dlg.progress.isVisible() is False

        dlg._enable_controls(False)              # simulate "busy"
        assert dlg.force_pip.isEnabled() is False
        assert dlg.channels_edit.isEnabled() is False
        assert dlg.dry_run.isEnabled() is False
        assert dlg.b_cancel.isEnabled() is True
        assert dlg.progress.isVisible() is True

        dlg._enable_controls(True)                # simulate "idle" again
        assert dlg.force_pip.isEnabled() is True
        assert dlg.b_cancel.isEnabled() is False
        assert dlg.progress.isVisible() is False
        dlg.close()
    finally:
        app.processEvents()


def test_backend_prefs_persist_via_qsettings():
    # tests/conftest.py sandboxes QSettings to a throwaway INI dir, so this round-trips against
    # that sandbox rather than the developer's real machine store.
    from PySide6 import QtCore as _QtCore
    app = _qapp()
    st = _QtCore.QSettings("setup-ready", "setup-ready")
    try:
        st.setValue("pkg/channels", "bioconda")
        st.setValue("pkg/force_pip", True)
        st.setValue("pkg/dry_run", False)

        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        assert dlg.channels_edit.text() == "bioconda"
        assert dlg.force_pip.isChecked() is True
        assert dlg.dry_run.isChecked() is False

        dlg.channels_edit.setText("conda-forge, defaults")
        dlg.channels_edit.editingFinished.emit()
        assert st.value("pkg/channels", "", str) == "conda-forge, defaults"
        dlg.close()
    finally:
        app.processEvents()


def test_log_copy_puts_text_on_clipboard():
    app = _qapp()
    from PySide6 import QtWidgets
    try:
        win = doctor_gui.DoctorWindow()
        win.log.setPlainText("hello log line")
        doctor_gui._log_copy(win.log)
        assert QtWidgets.QApplication.clipboard().text() == "hello log line"
        win.close()
    finally:
        app.processEvents()


def test_log_clear_empties_widget():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        win.log.setPlainText("stuff")
        doctor_gui._log_clear(win.log)
        assert win.log.toPlainText() == ""
        win.close()
    finally:
        app.processEvents()


def test_log_save_writes_current_text_via_atomic_write(monkeypatch, tmp_path):
    app = _qapp()
    from PySide6 import QtWidgets
    try:
        win = doctor_gui.DoctorWindow()
        win.log.setPlainText("save me")
        out = str(tmp_path / "log.txt")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (out, "")))
        doctor_gui._log_save(win, win.log, "setup-ready-log.txt")
        with open(out, encoding="utf-8") as f:
            assert f.read().rstrip("\n") == "save me"        # _atomic_write_text ensures a trailing LF
        win.close()
    finally:
        app.processEvents()


def test_log_save_cancelled_writes_nothing(monkeypatch, tmp_path):
    app = _qapp()
    from PySide6 import QtWidgets
    try:
        win = doctor_gui.DoctorWindow()
        win.log.setPlainText("x")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: ("", "")))
        doctor_gui._log_save(win, win.log, "setup-ready-log.txt")
        assert list(tmp_path.iterdir()) == []                # cancelled -> no write
        win.close()
    finally:
        app.processEvents()


def test_badge_uses_semantic_property():
    _qapp()
    b = doctor_gui._badge("PASS", "pass")
    assert b.text() == "PASS" and b.property("badge") == "pass"


def test_verdict_card_sev_matches_worst_status():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        r = HealthReport()
        r.add(Check("d", "gpu/torch", Status.FAIL, "f"))
        win.report = r
        win._scan_failed = False
        win._rerender()
        assert win.verdict_card.property("sev") == "fail"
        r2 = HealthReport()
        r2.add(Check("a", "system", Status.OK, "ok"))
        win.report = r2
        win._rerender()
        assert win.verdict_card.property("sev") == "ready"
        win.close()
    finally:
        app.processEvents()


def test_dashboard_tiles_reflect_summary_counts():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        r = HealthReport()
        r.add(Check("a", "system", Status.OK, "ok"))
        r.add(Check("b", "system", Status.OK, "ok"))
        r.add(Check("c", "devices", Status.WARN, "w"))
        r.add(Check("d", "gpu/torch", Status.FAIL, "f"))
        r.add(Check("e", "devices", Status.INFO, "i"))
        win.report = r
        win._rerender()
        assert win._tiles["pass"].count_label.text() == "2"
        assert win._tiles["warn"].count_label.text() == "1"
        assert win._tiles["fail"].count_label.text() == "1"
        assert win._tiles["info"].count_label.text() == "1"
        win.close()
    finally:
        app.processEvents()


def test_dashboard_tile_click_filters_to_that_severity():
    app = _qapp()
    from PySide6 import QtWidgets
    try:
        win = doctor_gui.DoctorWindow()
        r = HealthReport()
        r.add(Check("a", "system", Status.OK, "ok"))
        r.add(Check("b", "devices", Status.WARN, "w"))
        r.add(Check("c", "gpu/torch", Status.FAIL, "f"))
        win.report = r
        win._rerender()

        def shown_statuses():
            out = []
            for i in range(win._body_lay.count()):
                w = win._body_lay.itemAt(i).widget()
                if isinstance(w, QtWidgets.QGroupBox):
                    for r_ in doctor_gui.rows_by_category(win.report).get(w.objectName(), []):
                        out.append(r_["status"])
            return out

        # click FAIL tile -> only FAIL rows, and warnings are NOT shown (the old bug)
        win._tiles["fail"]._on_click()
        assert win._sev_filter == Status.FAIL
        assert win.act_problems.isChecked() is False
        # click WARN tile -> switches to WARN only
        win._tiles["warn"]._on_click()
        assert win._sev_filter == Status.WARN
        # click the active WARN tile again -> filter cleared
        win._tiles["warn"]._on_click()
        assert win._sev_filter is None
        win.close()
    finally:
        app.processEvents()


def test_problems_toggle_clears_severity_filter():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        win.report = _report()
        win._tiles["fail"]._on_click()
        assert win._sev_filter == Status.FAIL
        win.act_problems.setChecked(True)                # 'problems only' is mutually exclusive
        assert win._sev_filter is None
        win.close()
    finally:
        app.processEvents()


def test_apply_theme_sets_app_stylesheet_and_is_stable():
    app = _qapp()
    try:
        doctor_gui._apply_theme(app)
        s1 = app.styleSheet()
        assert s1 and "QToolBar" in s1 and "verdictCard" in s1
        doctor_gui._apply_theme(app)                     # re-apply is stable (OS-signal driven, no loop)
        assert app.styleSheet()
    finally:
        app.processEvents()


def test_app_icon_is_a_non_null_icon():
    _qapp()
    icon = doctor_gui._app_icon()
    assert icon is not None and not icon.isNull()


def test_sync_env_picker_refreshes_list_and_selects(monkeypatch):
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        new_py = os.path.join(os.sep, "new", "bin", "python")
        monkeypatch.setattr(doctor_gui.envtype, "list_target_pythons",
                            lambda: [("current", win._selected_python()), ("venv: new", new_py)])
        win._sync_env_picker(new_py)                     # a lifecycle op just added an env
        items = [win.env_picker.itemData(i) for i in range(win.env_picker.count())]
        assert new_py in items                           # new env now in the top-bar picker
        assert win.env_picker.currentData() == new_py    # and selected to match the dialog
        win.close()
    finally:
        app.processEvents()


def test_env_dialog_notifies_parent_picker_on_create_done(monkeypatch):
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        win._open_environments()
        d = win._env_dialog
        called = []
        win._sync_env_picker = lambda py=None: called.append(py)
        d._new_prefix = os.path.join(os.sep, "new")
        d._new_kind = "venv"
        new_py = os.path.join(os.sep, "new", "bin", "python")
        monkeypatch.setattr(doctor_gui.envtype, "resolve_new_python", lambda p, k: new_py)
        monkeypatch.setattr(doctor_gui.os.path, "isfile", lambda p: True)
        d._on_done(("validate", 0, "ok"))               # create/validate success chain
        assert called                                    # main-window picker was told to refresh
        win.close()
    finally:
        app.processEvents()


def test_fix_all_offers_env_remedy_instead_of_blocked_dead_end(monkeypatch):
    app = _qapp()
    from PySide6 import QtWidgets
    try:
        win = doctor_gui.DoctorWindow()
        win.report = _report()
        fake = doctor_gui.remedies.Remedy("conda:label", doctor_gui.remedies.CONDA_ENV,
                                          "remedy.create_conda_label")
        monkeypatch.setattr(doctor_gui.remedies, "fix_all_safe", lambda rep, **k: [])
        monkeypatch.setattr(win, "_label_env_remedy", lambda: fake)
        ran = []
        monkeypatch.setattr(win, "run_remedy", lambda rem: ran.append(rem))
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
        win.on_fix_all()
        assert ran == [fake]                             # offered + ran the 3.12-env remedy
        win.close()
    finally:
        app.processEvents()


def test_fix_all_env_offer_declined_runs_nothing(monkeypatch):
    app = _qapp()
    from PySide6 import QtWidgets
    try:
        win = doctor_gui.DoctorWindow()
        win.report = _report()
        fake = doctor_gui.remedies.Remedy("venv:label", doctor_gui.remedies.VENV_LABEL, "x")
        monkeypatch.setattr(doctor_gui.remedies, "fix_all_safe", lambda rep, **k: [])
        monkeypatch.setattr(win, "_label_env_remedy", lambda: fake)
        ran = []
        monkeypatch.setattr(win, "run_remedy", lambda rem: ran.append(rem))
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
        win.on_fix_all()
        assert ran == []                                 # declined -> nothing runs
        win.close()
    finally:
        app.processEvents()


def test_fix_all_reassures_when_autolabel_env_ready(monkeypatch):
    app = _qapp()
    from PySide6 import QtWidgets
    try:
        win = doctor_gui.DoctorWindow()
        r = HealthReport()
        r.add(Check("autolabel_env", "system", Status.OK, "ready"))
        r.add(Check("dep:label:mediapipe", "dependencies", Status.WARN, fix_dists=("mediapipe",)))
        win.report = r
        monkeypatch.setattr(doctor_gui.remedies, "fix_all_safe", lambda rep, **k: [])
        monkeypatch.setattr(win, "_label_env_remedy", lambda: None)     # env exists -> no create offer
        shown = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "information",
                            staticmethod(lambda parent, title, text, *a, **k: shown.append(text)))
        win.on_fix_all()
        assert shown == [win._t("fixall.env_ready")]     # reassures, not a bare "Blocked" dead-end
        win.close()
    finally:
        app.processEvents()


def test_author_credit_in_about_and_status_bar():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        assert "Hoijun Kim" in doctor_gui.i18n.tr("about.text", "en")
        assert "Hoijun Kim" in doctor_gui.i18n.tr("about.text", "ko")
        assert "Hoijun Kim" in win.lbl_credit.text()      # persistent status-bar credit
        win.close()
    finally:
        app.processEvents()


def test_top_bar_env_picker_populated():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        assert win.env_picker.count() >= 1                   # target envs listed in the top bar
        assert win.env_picker.itemText(0)                    # has a label
        assert win._selected_python()                        # resolves to a python exe
        win.close()
    finally:
        app.processEvents()


def test_theme_override_applies_and_persists():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        win._set_theme("dark")
        assert win._mode() == "dark" and win.act_theme_dark.isChecked()
        win._set_theme("light")
        assert win._mode() == "light" and win.act_theme_light.isChecked()
        win._set_theme("auto")                               # follows the OS -> light or dark
        assert win._mode() in ("light", "dark") and win.act_theme_auto.isChecked()
        # theme-menu + toolbar actions carry vector icons (recolored on switch, no crash)
        for a in (win.act_theme_auto, win.act_theme_light, win.act_theme_dark, win.act_rescan):
            assert not a.icon().isNull()
        # the theme control is reachable from the (visible) top bar, not only the hidden menubar
        assert win._theme_btn.menu() is not None and len(win._theme_btn.menu().actions()) == 3
        assert not win._theme_btn.icon().isNull()        # sun/moon by current mode
        win.close()
    finally:
        app.processEvents()


def test_busy_overlay_toggles_on_scan():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        win.show()                                       # a child is only 'visible' under a shown window
        assert win._busy_overlay.isHidden()              # idle: no overlay
        win._busy_overlay.start("scanning...")
        assert not win._busy_overlay.isHidden() and win._busy_overlay.size() == win.scroll.size()
        win._busy_overlay.stop()
        assert win._busy_overlay.isHidden()
        win.close()
    finally:
        app.processEvents()


def test_profile_picker_filters_rows_by_use_case():
    from PySide6 import QtWidgets

    from setup_ready import profiles
    from setup_ready.health import Check, HealthReport, Status
    app = _qapp()
    try:
        r = HealthReport()
        r.add(Check("dep:train:torch", "dependencies", Status.WARN, "torch", feature="train"))
        r.add(Check("torch_build", "gpu/torch", Status.OK, "cuda"))
        r.add(Check("webcam", "devices", Status.INFO, "cam"))
        win = doctor_gui.DoctorWindow()
        win.report = r
        assert win.profile_picker.count() == len(profiles.PROFILES)

        def categories():
            cats = []
            for i in range(win._body_lay.count()):
                w = win._body_lay.itemAt(i).widget()
                if isinstance(w, QtWidgets.QGroupBox) and w.objectName() not in ("", "_verify"):
                    cats.append(w.objectName())
            return cats

        win._profile = profiles.get("ai")
        win.render()
        assert "gpu/torch" in categories() and "devices" not in categories()
        win._profile = profiles.get("acquisition")
        win.render()
        assert "devices" in categories() and "gpu/torch" not in categories()
        win.close()
    finally:
        app.processEvents()


def test_scan_target_follows_picker_never_the_app():
    import sys
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        win.env_picker.blockSignals(True)                    # don't trigger a real rescan
        win.env_picker.clear()
        win.env_picker.addItem("venv: x", "/some/python")
        win.env_picker.addItem("current", sys.executable)
        win.env_picker.setCurrentIndex(0)
        assert win._scan_target() == "/some/python"          # scan probes the picked interpreter
        win.env_picker.setCurrentIndex(1)                    # the running app itself
        assert win._scan_target() is None                    # never scan sys.executable as a target
        win.env_picker.blockSignals(False)
        win.close()
    finally:
        app.processEvents()


def test_frozen_pkg_op_refuses_to_target_the_app(monkeypatch):
    import sys
    app = _qapp()
    try:
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        d = doctor_gui.PackagesDialog(lang="en", auto_refresh=False,
                                      runner=lambda c, e: 0, env_lister=list)
        n_before = len(d._workers)
        d._set_busy(True)
        d._start("list", [sys.executable, "-m", "pip", "list"])   # argv[0] = the frozen app itself
        assert len(d._workers) == n_before                        # no child process spawned
        assert d._busy is False                                   # busy state reset
        assert doctor_gui.i18n.tr("pkg.no_target_frozen", "en") in d.log.toPlainText()
        d.close()
    finally:
        app.processEvents()


def test_pick_python_builds_a_versioned_install_remedy(monkeypatch):
    import platform

    from PySide6 import QtWidgets

    from setup_ready import remedies
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        monkeypatch.setattr(platform, "system", lambda: "Windows")
        monkeypatch.setattr(QtWidgets.QInputDialog, "getItem",
                            staticmethod(lambda *a, **k: ("3.11", True)))   # user picks 3.11
        rem = win._pick_python_remedy()
        assert rem is not None and rem.kind == remedies.PYTHON312
        assert "Python.Python.3.11" in rem.argv
        monkeypatch.setattr(QtWidgets.QInputDialog, "getItem",
                            staticmethod(lambda *a, **k: ("3.11", False)))  # cancelled
        assert win._pick_python_remedy() is None
        win.close()
    finally:
        app.processEvents()


def test_checkworker_scans_the_given_target(monkeypatch):
    app = _qapp()
    try:
        from setup_ready import doctor
        captured = {}
        monkeypatch.setattr(doctor, "build_report",
                            lambda **k: (captured.update(k), HealthReport())[1])
        w = doctor_gui.CheckWorker(probe=False, target_python="/target/python")
        w.run()                                              # run synchronously (not start())
        assert captured.get("python") == "/target/python"    # the chosen interpreter is scanned
    finally:
        app.processEvents()


def test_dialog_select_python_selects_matching_combo_item():
    app = _qapp()
    try:
        # runner stub: selecting a target lists its packages. On a machine with registered conda
        # envs the last combo item is a conda env, and without the stub that ran a real
        # `conda list` and the offscreen suite hung in close().
        d = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, env_lister=list,
                                      runner=lambda c, e: 0)
        n = d.env_combo.count()
        assert n >= 1
        target_py = d.env_combo.itemData(n - 1)
        d.select_python(target_py)                           # main window drives the dialog target
        assert d.env_combo.currentData() == target_py
        d.close()
    finally:
        app.processEvents()


def test_top_bar_is_single_row_menubar_hidden():
    app = _qapp()
    from PySide6 import QtWidgets
    try:
        win = doctor_gui.DoctorWindow()
        assert win.menuBar().isVisibleTo(win) is False       # one top bar, no separate menubar row
        tb = win.findChild(QtWidgets.QToolBar)
        assert win.act_about in tb.actions()                 # About reachable from the single toolbar
        assert win._lang_btn.menu() is win.menu_lang         # Language reachable from the single toolbar
        win.close()
    finally:
        app.processEvents()


def test_retain_worker_prunes_finished_doctor_workers():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()

        class _Dead:
            def isRunning(self):
                return False

        class _Live:
            def isRunning(self):
                return True

        win._retain = [_Dead(), _Dead()]
        live = _Live()
        win._retain_worker(live)
        assert win._retain == [live]                         # dead pruned, newest kept
    finally:
        app.processEvents()


def test_doctor_opens_environments_dialog_single_instance():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        assert win._env_dialog is None
        win._open_environments()
        first = win._env_dialog
        assert first is not None
        win._open_environments()                     # reopen reuses, never reconstructs
        assert win._env_dialog is first
        win.close()
    finally:
        app.processEvents()


def test_env_dialog_blocks_when_packages_dialog_busy():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        win._open_packages()
        win._open_environments()
        win._pkg_dialog._busy = True                 # a pip op is in flight in the sibling
        # offscreen visibility is unreliable; force-show so isVisible() is True
        win._pkg_dialog.show()
        win._env_dialog.show()
        started = []
        win._env_dialog._start = lambda kind, argv: started.append(kind)
        win._env_dialog._run("venv-create", ["py", "-m", "venv", "/x"])
        assert started == []                         # sibling busy -> _run refuses
        win.close()
    finally:
        app.processEvents()


def test_start_prunes_finished_workers_so_the_reused_dialog_does_not_grow():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        d = doctor_gui.PackagesDialog(lang="en", parent=win, auto_refresh=False,
                                      runner=lambda c, e: 0, env_lister=list)
        win._pkg_dialog = d

        class _Dead:                                         # a stand-in finished worker
            def isRunning(self):
                return False
        d._workers = [_Dead(), _Dead(), _Dead()]
        d._start("list", ["py", "-m", "pip", "list"])
        d._worker.wait()
        # the three finished stand-ins were pruned; only the (real) new worker remains retained
        assert all(not isinstance(w, _Dead) for w in d._workers)
        assert len(d._workers) == 1
        d.close()
    finally:
        app.processEvents()


def test_open_packages_dialog_retranslates_on_language_switch():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        d = doctor_gui.PackagesDialog(lang="ko", parent=win, auto_refresh=False,
                                      runner=lambda c, e: 0, env_lister=list)
        d.show()
        win._pkg_dialog = d
        assert d.windowTitle() == "패키지"                    # built Korean
        win.lang = "en"
        win._retranslate()
        assert d.windowTitle() == "Packages"                 # followed the main-window switch
        d.close()
    finally:
        app.processEvents()


def test_cross_window_install_mutual_exclusion():
    from setup_ready.remedies import PIP, Remedy
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        d = doctor_gui.PackagesDialog(lang="en", parent=win, auto_refresh=False,
                                      runner=lambda c, e: 0, env_lister=list)
        d.show()
        win._pkg_dialog = d

        d._set_busy(True)                                    # a dialog install is running
        win.run_remedy(Remedy("x", PIP, "remedy.install_dist", argv=["pip", "install", "x"]))
        assert win._remedy is None                           # the doctor refuses to install too
        assert not win.act_rescan.isEnabled()                # ...and its scan is disabled
        win._worker = None
        win.rescan()
        assert win._worker is None                           # rescan refuses during a dialog op
        d._set_busy(False)

        win._set_busy(True)                                  # the doctor is installing
        assert not win.act_packages.isEnabled()              # can't open a new dialog
        d._run("list", ["pip", "list"])
        assert d._worker is None                             # the dialog refuses to run pip too
        win._set_busy(False)
        d.close()
    finally:
        app.processEvents()


def test_dialog_close_and_reject_release_the_cross_window_lock():
    app = _qapp()
    try:
        for teardown in ("close", "reject"):
            win = doctor_gui.DoctorWindow()
            d = doctor_gui.PackagesDialog(lang="en", parent=win, auto_refresh=False,
                                          runner=lambda c, e: 0, env_lister=list)
            d.show()
            win._pkg_dialog = d
            d._set_busy(True)                                # a dialog op holds the lock
            assert not win.act_rescan.isEnabled() and win._dialog_busy()
            getattr(d, teardown)()                           # close() and Escape/reject() both...
            assert d._busy is False                          # ...release the lock
            assert win.act_rescan.isEnabled() and not win._dialog_busy()
    finally:
        app.processEvents()


def test_main_window_close_tears_down_packages_dialog():
    app = _qapp()
    try:
        win = doctor_gui.DoctorWindow()
        win._pkg_dialog = doctor_gui.PackagesDialog(lang="en", parent=win, auto_refresh=False,
                                                    runner=lambda c, e: 0, env_lister=list)
        win._pkg_dialog.show()
        win.close()                                          # must propagate to the dialog
        assert win._pkg_dialog._closing is True              # its cancel+wait teardown ran
    finally:
        app.processEvents()


def test_gui_scan_failure_verdict_survives_rerender():
    app = _qapp()                                        # importorskip BEFORE importing PySide6
    from PySide6 import QtWidgets
    try:
        # failure with a prior report: banner shown, survives language + filter re-renders
        win = doctor_gui.DoctorWindow()
        win.report = _report()
        win._on_fail("build_local_report boom")
        assert win._scan_failed
        win.lang = "en"
        win.render()
        assert "scan failed" in win.verdict.text().lower()
        win.lang = "ko"
        win._retranslate()                               # toggle must NOT hide the failure
        assert "실패" in win.verdict.text()
        win._on_report(_report())                        # a good scan clears the failure
        assert win._scan_failed is False and "경고" in win.verdict.text()

        # a scan failure with an all-OK prior report under 'problems only' must NOT show the
        # green "everything looks good" empty state (it would contradict the failure verdict)
        allok = HealthReport()
        allok.add(Check("python_version", "system", Status.OK, "ok"))
        win.report = allok
        win.lang = "en"
        win.act_problems.setChecked(True)
        win._on_fail("boom")
        widgets = [win._body_lay.itemAt(i).widget() for i in range(win._body_lay.count())]
        labels = [w for w in widgets if isinstance(w, QtWidgets.QLabel)]
        assert not any("No problems" in w.text() for w in labels)
        assert "scan failed" in win.verdict.text().lower()
        win.act_problems.setChecked(False)

        # failure on the very first scan (no report yet) still shows the banner, translated
        win2 = doctor_gui.DoctorWindow()
        win2.lang = "en"
        win2._on_fail("boom")
        assert "scan failed" in win2.verdict.text().lower()
    finally:
        app.processEvents()


def test_gui_window_renders_offscreen():
    app = _qapp()                                        # importorskip BEFORE importing PySide6
    from PySide6 import QtWidgets
    try:
        win = doctor_gui.DoctorWindow()
        win.report = _report()
        win.lang = "en"
        win._retranslate()                                # chrome (activity_box title etc.) is set
                                                           # from QSettings "lang" at __init__ time,
                                                           # not from this assignment - retranslate
                                                           # to make the window match win.lang instead
                                                           # of depending on whatever "lang" happened
                                                           # to be persisted before this test ran.
        win.render()
        win.render()                                     # re-render must not corrupt rows
        assert win._body_lay.count() >= 3                # a group box per present category
        titles = []                                      # read LAYOUT order (what the user sees)
        for i in range(win._body_lay.count()):
            w = win._body_lay.itemAt(i).widget()
            if isinstance(w, QtWidgets.QGroupBox) and w.objectName() != "_verify":
                titles.append(w.objectName())            # raw category (title is translated)
        assert titles == ["system", "dependencies", "devices"]   # category order, top-first
        assert win.activity_box.title() == "Output log"  # renamed, no longer a bare 'Activity'
        assert win.lbl_env.text().startswith("env:")     # active environment shown
        assert "warnings" in win.verdict.text()          # English verdict for the WARN report
        badges = [win._feat_box.itemAt(i).widget() for i in range(win._feat_box.count())]
        assert badges and all(b is not None for b in badges)   # label not destroyed, no None
        assert any("pyserial" in b.text() for b in win._remedy_btns)   # WARN dep -> a Fix button

        # language toggle re-translates chrome + verdict
        win._retranslate()                               # still English
        assert win.menu_file.title() == "File"
        win.lang = "ko"
        win._retranslate()
        assert win.menu_file.title() == "파일" and "경고" in win.verdict.text()

        # feature-readiness row is labeled 'Features', not the activity/actions string
        win.lang = "en"
        win._retranslate()
        assert win.lbl_features.text().startswith("Features")
        assert win.activity_box.title() == "Output log"

        # the status-bar scan text follows the language toggle
        win._last_scan_t = "12:00:00"
        win._scan_state = "idle"
        win.lang = "en"
        win._update_scan_label()
        assert "last scan" in win.lbl_scan.text()
        win.lang = "ko"
        win._update_scan_label()
        assert "마지막" in win.lbl_scan.text()
        win.lang = "en"
        win._retranslate()

        # busy locks out remedies: rebuilt buttons + language actions disable, run_remedy refuses
        win._set_busy(True)
        win.render()
        assert win._remedy_btns and all(not b.isEnabled() for b in win._remedy_btns)
        assert not win.act_lang_ko.isEnabled()
        from setup_ready.remedies import PIP, Remedy
        win.run_remedy(Remedy("x", PIP, "remedy.install_dist", argv=["pip", "install", "x"]))
        assert win._remedy is None                       # refused while a scan is in flight
        win._set_busy(False)

        # "problems only" hides OK/INFO rows -> only the WARN dependency category survives
        win.act_problems.setChecked(True)
        p_titles = []
        for i in range(win._body_lay.count()):
            w = win._body_lay.itemAt(i).widget()
            if isinstance(w, QtWidgets.QGroupBox):
                p_titles.append(w.objectName())
        assert p_titles == ["dependencies"]
        win.act_problems.setChecked(False)

        # Export to an unwritable target (a directory) must not raise out of the slot.
        import tempfile
        d = tempfile.mkdtemp()
        QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (d, ""))
        QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: None)
        win.on_export()
        assert "failed" in win.log.toPlainText().lower()

        win.close()                                      # closeEvent with no running worker is clean

        # a worker completion delivered AFTER close must NOT start a new scan (qFatal guard)
        win2 = doctor_gui.DoctorWindow()
        win2._closing = True
        win2._on_remedy_done(0)
        win2._on_report(_report())
        assert win2._worker is None                      # no new CheckWorker spawned
    finally:
        app.processEvents()


# --- general package-manager expansion (B scope) ------------------------------ #
def _wait_workers(dlg, app):
    for w in dlg._workers:
        if w is not None and hasattr(w, "wait"):
            w.wait()
    app.processEvents()


def test_pypi_search_hit_enables_install():
    app = _qapp()
    try:
        body = ('{"info": {"name": "httpx", "version": "0.27.0", "summary": "HTTP client",'
                ' "home_page": "https://x"}}')
        d = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                      fetcher=lambda url: body, env_lister=list)
        # This test exercises the PyPI (pip) search path; force pip so the outcome does not depend
        # on the ambient interpreter's backend (a conda default target would take the conda-search
        # branch and never fetch) - deterministic on a conda dev box, plain-venv box, or CI alike.
        d.force_pip.setChecked(True)
        d.search_edit.setText("httpx")
        d.on_search_pypi()
        _wait_workers(d, app)
        assert d._search_hit and d._search_hit["name"] == "httpx"
        assert d.b_search_install.isEnabled()            # hit -> Install enabled
        assert "httpx" in d.search_result.text()
        d.close()
    finally:
        app.processEvents()


def test_pypi_search_miss_disables_install():
    app = _qapp()
    try:
        d = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                      fetcher=lambda url: "<html>404</html>", env_lister=list)
        d.search_edit.setText("nope")
        d.on_search_pypi()
        _wait_workers(d, app)
        assert d._search_hit is None
        assert not d.b_search_install.isEnabled()
        d.close()
    finally:
        app.processEvents()


def test_export_requirements_writes_file(tmp_path, monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        out = str(tmp_path / "reqs.txt")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (out, "")))

        def runner(cmd, emit):
            if "freeze" in cmd:
                emit("numpy==2.5.0")
            return 0

        d = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=runner,
                                      env_lister=list)
        d.on_export_requirements()
        _wait_workers(d, app)
        with open(out, encoding="utf-8") as f:
            assert "numpy==2.5.0" in f.read()
        d.close()
    finally:
        app.processEvents()


def test_outdated_marks_latest_column():
    app = _qapp()
    try:
        d = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                      env_lister=list)
        d._rows = [{"name": "numpy", "version": "2.0"}, {"name": "pandas", "version": "2.0"}]
        d._render_table()
        d._on_done(("outdated", 0, '[{"name": "numpy", "version": "2.5"}]'))
        assert d._outdated == {"numpy": "2.5"}
        # numpy row shows the latest version in the 3rd column; pandas does not
        names = {d.table.item(r, 0).text(): d.table.item(r, 2).text()
                 for r in range(d.table.rowCount())}
        assert names["numpy"] == "2.5" and names["pandas"] == ""
        d.close()
    finally:
        app.processEvents()


def test_filter_re_renders_installed_table():
    app = _qapp()
    try:
        d = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                      env_lister=list)
        d._rows = [{"name": "numpy", "version": "1"}, {"name": "pandas", "version": "1"}]
        d._render_table()
        assert d.table.rowCount() == 2
        d.filter_edit.setText("pan")                     # textChanged -> _render_table
        assert d.table.rowCount() == 1
        assert d.table.item(0, 0).text() == "pandas"
        d.close()
    finally:
        app.processEvents()


def test_details_renders_pip_show():
    app = _qapp()
    try:
        d = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                      env_lister=list)
        d._show_details("Name: numpy\nVersion: 2.5\nSummary: arrays\n"
                        "Requires: \nRequired-by: scipy\nLocation: /site\n")
        txt = d.detail.toPlainText()
        assert "numpy 2.5" in txt and "required-by: scipy" in txt and "requires: -" in txt
        d.close()
    finally:
        app.processEvents()


def test_copy_last_command_to_clipboard():
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        d = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                      env_lister=list)
        d._last_argv = ["py", "-m", "pip", "list"]
        d.on_copy_command()
        assert QtWidgets.QApplication.clipboard().text() == "py -m pip list"
        d.close()
    finally:
        app.processEvents()


def test_browse_python_adds_custom_target(tmp_path, monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        pyfile = tmp_path / ("python.exe" if os.name == "nt" else "python")
        pyfile.write_text("")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: (str(pyfile), "")))
        d = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                      env_lister=list)
        n0 = d.env_combo.count()
        d.on_browse_python()
        assert d.env_combo.count() == n0 + 1
        assert d.env_combo.currentData() == str(pyfile)   # selected the custom interpreter
        d.close()
    finally:
        app.processEvents()


def test_browse_rejects_non_python(tmp_path, monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        junk = tmp_path / "notes.txt"
        junk.write_text("")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: (str(junk), "")))
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
        d = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                      env_lister=list)
        n0 = d.env_combo.count()
        d.on_browse_python()
        assert d.env_combo.count() == n0                 # not added (not a python interpreter)
        d.close()
    finally:
        app.processEvents()


# --- Task 9: backend-aware install/uninstall/update dispatch + dry-run + base guard -------- #
#
# Dispatch kind-name convention (Task 10 must match): a conda mutation always goes out under one
# of two FIXED kind names, regardless of the semantic op (install/uninstall/update):
#   "conda-preview" - the --dry-run --json preview run (real argv stashed on self._pending_argv,
#                      for Task 10's confirm-then-apply)
#   "conda-apply"   - the real mutation (dispatched directly when the dry-run checkbox is off, or
#                      by Task 10 after the user confirms a preview)
# The pip path is untouched: it keeps dispatching "install"/"uninstall" as before.

def _conda_target(**over):
    from setup_ready import envtype
    fields = {"label": "conda: dev", "python_exe": "/py", "kind": "conda", "backend": "conda",
                  "name": "dev", "prefix": "/e", "conda_exe": "/c", "is_base": False, "is_shared": False}
    fields.update(over)
    return envtype.TargetEnv(**fields)


def test_conda_install_dispatch(monkeypatch):
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target(
            prefix="/opt/conda/envs/dev", conda_exe="/opt/conda/bin/conda"))
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.dry_run.setChecked(False)              # skip the preview path here
        dlg.spec_edit.setText("numpy")
        dlg.on_install_spec()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "conda-apply"
        assert argv[:2] == ["/opt/conda/bin/conda", "install"]
        assert "--yes" in argv and "--json" in argv and argv[-1] == "numpy"
        dlg.close()
    finally:
        app.processEvents()


def test_uninstall_uses_conda_remove(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        monkeypatch.setattr(dlg, "_selected_names", lambda: ["numpy"])
        # on_uninstall PRESERVES its existing confirm dialog for both backends - approve it.
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.dry_run.setChecked(False)
        dlg.on_uninstall()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "conda-apply"
        assert argv[1] == "remove"                 # NOT "uninstall"
        dlg.close()
    finally:
        app.processEvents()


def test_base_env_refuses_mutating(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target(
            label="conda: base", kind="conda-base", name="base", prefix="/opt/conda",
            is_base=True, is_shared=True))
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.spec_edit.setText("numpy")
        dlg.on_install_spec()
        assert calls == []                         # nothing dispatched
        dlg.close()
    finally:
        app.processEvents()


def test_conda_dry_run_dispatches_preview_and_stashes_pending(monkeypatch):
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.dry_run.setChecked(True)
        dlg.spec_edit.setText("numpy")
        dlg.on_install_spec()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "conda-preview"
        assert "--dry-run" in argv
        assert dlg._pending_argv is not None
        assert "--dry-run" not in dlg._pending_argv    # the stashed REAL argv, not the preview one
        assert dlg._pending_argv[-1] == "numpy"
        dlg.close()
    finally:
        app.processEvents()


def test_conda_update_dispatch_on_upgrade(monkeypatch):
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        monkeypatch.setattr(dlg, "_selected_names", lambda: ["numpy", "pandas"])
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.dry_run.setChecked(False)
        dlg.on_upgrade()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "conda-apply"
        assert argv[:2] == ["/c", "update"]
        assert argv[-2:] == ["numpy", "pandas"]
        dlg.close()
    finally:
        app.processEvents()


def test_conda_update_all_dispatch_on_upgrade_outdated(monkeypatch):
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        dlg._outdated = {"numpy": "2.0"}
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.dry_run.setChecked(False)
        dlg.on_upgrade_outdated()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "conda-apply"
        assert argv[:2] == ["/c", "update"]
        assert "--all" in argv
        dlg.close()
    finally:
        app.processEvents()


def test_install_curated_conda_dispatch(monkeypatch):
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        name, cb, _v = dlg._curated[0]
        cb.setChecked(True)
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.dry_run.setChecked(False)
        dlg.on_install_curated()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "conda-apply"
        assert argv[:2] == ["/c", "install"]
        assert argv[-1] == name
        dlg.close()
    finally:
        app.processEvents()


def test_pip_into_conda_confirm_blocks_install_when_declined(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        dlg.force_pip.setChecked(True)              # conda-kind target, forced to the pip backend
        assert dlg._backend() == "pip"
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.spec_edit.setText("numpy")
        dlg.on_install_spec()
        assert calls == []                          # declined -> nothing dispatched
        dlg.close()
    finally:
        app.processEvents()


def test_pip_into_conda_confirm_allows_install_when_accepted(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        dlg.force_pip.setChecked(True)
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.spec_edit.setText("numpy")
        dlg.on_install_spec()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "install"
        assert "pip" in argv and argv[-1] == "numpy"
        dlg.close()
    finally:
        app.processEvents()


def test_invalid_conda_spec_rejected(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning", staticmethod(lambda *a, **k: None))
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.spec_edit.setText("-bad")
        dlg.on_install_spec()
        assert calls == []
        dlg.close()
    finally:
        app.processEvents()


def test_pip_install_spec_dispatch_unchanged(monkeypatch):
    # regression: a plain (non-conda) target keeps dispatching exactly as before Task 9.
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target(
            label="venv: x", kind="venv", backend="pip", name=None,
            prefix="/venvx", conda_exe=None))
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.spec_edit.setText("numpy")
        dlg.on_install_spec()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "install"
        assert argv[0] == dlg._python()
        assert argv[-1] == "numpy"
        dlg.close()
    finally:
        app.processEvents()


def test_pip_into_conda_confirm_wired_into_curated_and_upgrade_paths(monkeypatch):
    # code-review finding on Task 9: _confirm_pip_into_conda() was wired ONLY into
    # on_install_spec. on_install_curated and on_upgrade also dispatch pip (force-pip, or a
    # conda env with no resolved conda exe) against a conda-kind target, and must warn too.
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        dlg.force_pip.setChecked(True)              # conda-kind target, forced to the pip backend
        assert dlg._backend() == "pip"
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))

        # --- on_install_curated: declined -> nothing dispatched ---
        name, cb, _v = dlg._curated[0]
        cb.setChecked(True)
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
        dlg.on_install_curated()
        assert calls == []

        # --- on_install_curated: accepted -> pip argv dispatched ---
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
        dlg.on_install_curated()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "install"
        assert "pip" in argv and argv[-1] == name
        calls.clear()

        # --- on_upgrade: declined -> nothing dispatched ---
        monkeypatch.setattr(dlg, "_selected_names", lambda: ["numpy"])
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
        dlg.on_upgrade()
        assert calls == []

        # --- on_upgrade: accepted -> pip argv dispatched ---
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
        dlg.on_upgrade()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "install"
        assert "pip" in argv and argv[-1] == "numpy"
        dlg.close()
    finally:
        app.processEvents()


# --- Task 10: installed-list backend branch + conda success/preview/cancel in _on_done ------ #

def test_refresh_uses_conda_list_for_conda_target(monkeypatch):
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.refresh_installed()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "conda-list"
        assert argv[:2] == ["/c", "list"]
        assert "--json" in argv
        dlg.close()
    finally:
        app.processEvents()


def test_refresh_pip_target_still_uses_list(monkeypatch):
    # regression: a plain (non-conda) target's refresh dispatch is unchanged by Task 10.
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target(
            label="venv: x", kind="venv", backend="pip", name=None,
            prefix="/venvx", conda_exe=None))
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.refresh_installed()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "list"
        assert argv[0] == "/py"                     # t.python_exe from the default _conda_target
        assert argv[-2:] == ["list", "--format=json"]
        dlg.close()
    finally:
        app.processEvents()


def test_conda_list_result_populates_table():
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        out = '[{"name":"numpy","version":"2.1","channel":"conda-forge"}]'
        dlg._on_done(("conda-list", 0, out))
        assert dlg._rows == [{"name": "numpy", "version": "2.1"}]
        assert dlg.table.rowCount() == 1 and dlg.table.item(0, 0).text() == "numpy"
        numpy_ver = next(v for (n, _cb, v) in dlg._curated if n == "numpy")
        assert numpy_ver.text() == "2.1"
        assert dlg._busy is False
        dlg.close()
    finally:
        app.processEvents()


def test_conda_list_mixed_env_logs_note():
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        out = ('[{"name":"numpy","version":"2.1","channel":"conda-forge"},'
               '{"name":"requests","version":"2.31","channel":"pypi"}]')
        dlg._on_done(("conda-list", 0, out))
        assert dlg._t("pkg.mixed_env") in dlg.log.toPlainText()
        dlg.close()
    finally:
        app.processEvents()


def test_cancel_suppresses_chained_refresh(monkeypatch):
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        calls = []
        monkeypatch.setattr(dlg, "_start", lambda kind, argv: calls.append(kind))
        dlg._busy = True
        dlg._cancelled = True
        dlg._on_done(("install", 0, "done"))
        assert calls == []                          # no refresh chained after a cancel
        assert dlg._busy is False
        dlg.close()
    finally:
        app.processEvents()


def test_conda_preview_yes_starts_apply_and_clears_pending(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
        pending = ["/c", "install", "--name", "dev", "--yes", "--json", "numpy"]
        dlg._pending_argv = pending
        calls = []
        monkeypatch.setattr(dlg, "_start", lambda kind, argv: calls.append((kind, argv)))
        busy_calls = []
        monkeypatch.setattr(dlg, "_set_busy", lambda b: busy_calls.append(b))
        dry = ('{"success":true,"actions":{"LINK":[{"name":"numpy","version":"2.1"}],'
               '"UNLINK":[]}}')
        dlg._on_done(("conda-preview", 0, dry))
        assert calls == [("conda-apply", pending)]
        assert dlg._pending_argv is None
        assert busy_calls == []                     # keep busy - do not flip it off before applying
        dlg.close()
    finally:
        app.processEvents()


def test_conda_preview_no_clears_pending_and_stops_busy(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
        dlg._pending_argv = ["/c", "install", "numpy"]
        calls = []
        monkeypatch.setattr(dlg, "_start", lambda kind, argv: calls.append((kind, argv)))
        dlg._busy = True
        dry = '{"success":true,"actions":{"LINK":[],"UNLINK":[]}}'
        dlg._on_done(("conda-preview", 0, dry))
        assert calls == []
        assert dlg._pending_argv is None
        assert dlg._busy is False
        dlg.close()
    finally:
        app.processEvents()


def test_conda_apply_success_logs_done_and_chains_conda_list(monkeypatch):
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        calls = []
        monkeypatch.setattr(dlg, "_start", lambda kind, argv: calls.append((kind, argv)))
        ok_out = '{"success":true,"actions":{}}'
        dlg._on_done(("conda-apply", 0, ok_out))
        assert "done." in dlg.log.toPlainText()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "conda-list"
        assert argv[:2] == ["/c", "list"]
        dlg.close()
    finally:
        app.processEvents()


def test_conda_apply_failure_logs_op_failed_and_still_chains(monkeypatch):
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        calls = []
        monkeypatch.setattr(dlg, "_start", lambda kind, argv: calls.append((kind, argv)))
        fail_out = '{"success":false,"exception_name":"PackagesNotFoundError"}'
        dlg._on_done(("conda-apply", 0, fail_out))
        assert dlg._t("pkg.op_failed") in dlg.log.toPlainText()
        assert len(calls) == 1 and calls[0][0] == "conda-list"
        dlg.close()
    finally:
        app.processEvents()


def test_pip_install_success_still_chains_pip_list(monkeypatch):
    # regression: pip install/uninstall keeps routing through the generic else branch, not conda.
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        calls = []
        monkeypatch.setattr(dlg, "_start", lambda kind, argv: calls.append((kind, argv)))
        dlg._on_done(("install", 0, "done"))
        assert "done." in dlg.log.toPlainText()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "list"
        assert argv[-2:] == ["list", "--format=json"]
        dlg.close()
    finally:
        app.processEvents()


# --- Task 11: conda search + conda clean (cache) --------------------------- #

def test_conda_search_dispatch(monkeypatch):
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.search_edit.setText("numpy")
        dlg.on_search_pypi()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "conda-search"
        assert argv[:2] == ["/c", "search"]
        assert argv[-1] == "numpy"
        dlg.close()
    finally:
        app.processEvents()


def test_pip_search_dispatch_unchanged(monkeypatch):
    # regression: a plain (non-conda) target still goes through the PyPI HTTP fetch, not _run.
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        fetcher=lambda url: "<html>404</html>",
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target(
            label="venv: x", kind="venv", backend="pip", name=None,
            prefix="/venvx", conda_exe=None))
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.search_edit.setText("numpy")
        dlg.on_search_pypi()
        _wait_workers(dlg, app)
        assert calls == []                          # never dispatched via _run
        dlg.close()
    finally:
        app.processEvents()


def test_conda_search_hit_renders_result():
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        dlg._on_done(("conda-search", 0,
                      '{"numpy":[{"version":"2.1","build":"py312_0","channel":"conda-forge"}]}'))
        assert "numpy" in dlg.search_result.text()
        assert "2.1" in dlg.search_result.text()
        assert not dlg._busy
        dlg.close()
    finally:
        app.processEvents()


def test_conda_search_miss_renders_not_on_conda():
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        dlg._on_done(("conda-search", 1,
                      '{"error":"nope","exception_name":"PackagesNotFoundError"}'))
        assert dlg.search_result.text() == dlg._t("pkg.not_on_conda")
        assert not dlg._busy
        dlg.close()
    finally:
        app.processEvents()


def test_conda_cache_info_dispatch(monkeypatch):
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.on_cache_info()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "cache"
        assert argv[:2] == ["/c", "clean"]
        assert "--dry-run" in argv
        dlg.close()
    finally:
        app.processEvents()


def test_conda_cache_purge_dispatch(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.on_cache_purge()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "cache"
        assert argv[:2] == ["/c", "clean"]
        assert "--all" in argv
        assert "--dry-run" not in argv
        dlg.close()
    finally:
        app.processEvents()


def test_conda_cache_purge_declined_dispatches_nothing(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target())
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
        calls = []
        dlg._run = lambda kind, argv: calls.append((kind, argv))
        dlg.on_cache_purge()
        assert calls == []
        dlg.close()
    finally:
        app.processEvents()


def test_run_sets_solving_status_for_conda_kind_only(monkeypatch):
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_start", lambda kind, argv: None)   # no real worker/subprocess
        dlg._run("conda-apply", ["/c", "install", "numpy"])
        assert dlg.status.text() == dlg._t("pkg.solving")
        dlg._busy = False                     # bypass the single-flight guard for the next _run
        dlg._run("install", ["pip", "install", "numpy"])
        assert dlg.status.text() == ""         # pip kinds are never mislabeled as "solving"
        dlg.close()
    finally:
        app.processEvents()


def test_set_busy_false_clears_status():
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        dlg.status.setText(dlg._t("pkg.solving"))
        dlg._set_busy(False)
        assert dlg.status.text() == ""
        dlg.close()
    finally:
        app.processEvents()


def test_packages_dialog_inherits_worker_dialog_mixin():
    from setup_ready import doctor_gui
    assert issubclass(doctor_gui.PackagesDialog, doctor_gui._WorkerDialogMixin)
    # the shared plumbing lives ONLY on the mixin - not re-defined on the dialog (no drift)
    for name in ("_t", "_tr", "retranslate", "_populate_envs", "_default_env_lister",
                 "_start", "_set_busy", "set_external_busy", "_on_cancel", "_log", "reject",
                 "closeEvent", "_chan_list", "_lock_blocked"):
        assert name in doctor_gui._WorkerDialogMixin.__dict__, name
        assert name not in doctor_gui.PackagesDialog.__dict__, name


def test_packages_run_logs_doctor_busy_key_not_hardcoded(monkeypatch):
    app = _qapp()
    try:
        class _Parent:
            _busy = True                             # the doctor is running its own op
        d = doctor_gui.PackagesDialog(lang="en", runner=lambda c, e: 0,
                                      auto_refresh=False, env_lister=list)
        monkeypatch.setattr(d, "parent", lambda: _Parent())
        logged = []
        monkeypatch.setattr(d, "_log", lambda s: logged.append(s))
        started = []
        monkeypatch.setattr(d, "_start", lambda k, a: started.append(k))
        d._run("list", ["py", "-m", "pip", "list"])
        assert started == []                         # parent busy -> _run refuses
        assert logged == [doctor_gui.i18n.tr("pkg.doctor_busy", "en")]  # i18n key, not English literal
        d.close()
    finally:
        app.processEvents()


# --- EnvironmentsDialog scaffolding (Task 13) ------------------------------- #

def test_env_dialog_constructs_and_picker_runs():
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        assert d.env_combo.count() >= 1                 # at least the running interpreter
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        # _on_done must NOT fall into a pip-list else-branch for unknown lifecycle kinds
        d._on_done(("conda-delete", 0, '{"success": true}'))
        assert calls == []                              # delete branch does not re-dispatch a list
        d.close()
    finally:
        app.processEvents()


def test_env_dialog_run_respects_busy():
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._busy = True
        started = []
        d._start = lambda kind, argv: started.append(kind)
        d._run("venv-create", ["py", "-m", "venv", "/x"])
        assert started == []                            # single-flight: busy blocks _run
        d.close()
    finally:
        app.processEvents()


def test_env_dialog_unknown_kind_logs_and_releases_busy():
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._busy = True
        logged = []
        d._log = lambda text: logged.append(text)
        d._on_done(("some-unrouted-kind", 1, "text"))
        assert d._busy is False                          # else-branch releases the lock
        assert logged and "some-unrouted-kind" in logged[0]   # logged, not silently swallowed
        d.close()
    finally:
        app.processEvents()


def test_env_dialog_inherits_worker_dialog_mixin():
    assert issubclass(doctor_gui.EnvironmentsDialog, doctor_gui._WorkerDialogMixin)
    # the shared plumbing lives ONLY on the mixin - not re-defined on the dialog (no drift)
    for name in ("_t", "_tr", "retranslate", "_populate_envs", "_default_env_lister",
                 "_start", "_set_busy", "set_external_busy", "_log", "reject",
                 "_chan_list", "_lock_blocked"):
        assert name in doctor_gui._WorkerDialogMixin.__dict__, name
        assert name not in doctor_gui.EnvironmentsDialog.__dict__, name


def test_env_dialog_low_disk_detection(tmp_path, monkeypatch):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)

        class _Usage:
            free = 10 * 1024 * 1024   # well under the 500 MB floor

        import shutil as _sh
        monkeypatch.setattr(_sh, "disk_usage", lambda p: _Usage())
        assert d._low_disk(str(tmp_path)) is True

        class _Plenty:
            free = 10 * 1024 * 1024 * 1024

        monkeypatch.setattr(_sh, "disk_usage", lambda p: _Plenty())
        assert d._low_disk(str(tmp_path)) is False
        d.close()
    finally:
        app.processEvents()


def test_env_dialog_offer_delete_partial_noop_without_new_prefix():
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._new_prefix = None
        started = []
        d._run = lambda kind, argv, status="pkg.creating": started.append(kind)
        d._start_delete = lambda target: started.append("start_delete")
        d._offer_delete_partial()
        assert started == []                             # nothing to offer -> no dialog, no dispatch
        d.close()
    finally:
        app.processEvents()


def test_env_dialog_on_cancel_and_close_drop_clone_tmp(tmp_path):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        tmp_file = tmp_path / "req.txt"
        tmp_file.write_text("numpy\n")
        d._clone_tmp = str(tmp_file)
        d._on_cancel()
        assert not tmp_file.exists()                     # _on_cancel's override cleaned it up
        d.close()
    finally:
        app.processEvents()


def test_env_dialog_deleter_seam_used_by_start_delete():
    app = _qapp()
    try:
        deleted = []
        d = doctor_gui.EnvironmentsDialog(
            lang="en", runner=lambda c, e: 0, env_lister=list,
            deleter=lambda target: deleted.append(target) or (True, ""))
        done = []
        d._on_delete_done = lambda res: done.append(res)
        d._start_delete("/some/venv")
        assert d._busy is True
        assert d.b_cancel.isEnabled() is False           # rmtree is uncancellable (F-safety-4)
        d._workers[-1].wait()
        app.processEvents()                              # deliver the queued cross-thread signal
        assert deleted == ["/some/venv"]
        assert done == [(True, "")]
        d.close()
    finally:
        app.processEvents()


def test_start_delete_resets_stale_cancelled_flag():
    # Regression: a stale _cancelled=True left by a PRIOR cancelled op must not make the NEXT
    # venv-delete freeze. _start_delete never reset _cancelled (unlike _run), so _on_delete_done
    # early-returned after the rmtree had already run - stranding _busy and the cross-window lock.
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(
            lang="en", runner=lambda c, e: 0, env_lister=list,
            deleter=lambda target: (True, ""))
        d._cancelled = True                          # stale flag from an earlier cancelled op
        d._start_delete("/some/venv")
        assert d._cancelled is False                 # reset at entry, mirroring _run
        d._workers[-1].wait()
        app.processEvents()                          # deliver the queued cross-thread done signal
        assert d._busy is False                      # NOT frozen: single-flight lock released
        d.close()
    finally:
        app.processEvents()


def test_on_delete_done_cancelled_branch_releases_busy():
    # Defensive: even if _on_delete_done is reached with _cancelled True, the rmtree already ran
    # and cannot be undone - it must release _busy rather than strand the single-flight lock.
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._set_busy(True)
        d._cancelled = True
        d._on_delete_done((True, ""))
        assert d._busy is False
        d.close()
    finally:
        app.processEvents()


# --- EnvironmentsDialog create-venv (Task 14) -------------------------------- #

def test_create_venv_dispatch_and_validate_chain(monkeypatch, tmp_path):
    app = _qapp()
    try:
        target = str(tmp_path / "newvenv")
        base = tmp_path / ("python.exe" if os.name == "nt" else "python")
        base.write_text("")
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="base", python_exe=str(base), kind="venv", backend="pip",
            name=None, prefix=str(tmp_path / "base"), conda_exe=None,
            is_base=False, is_shared=False))
        monkeypatch.setattr(d, "_low_disk", lambda p: False)
        d.dir_edit.setText(target)
        d.system_site.setChecked(True)
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_create_venv()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "venv-create"
        assert argv[:3] == [str(base), "-m", "venv"]
        assert "--system-site-packages" in argv and argv[-1] == target
        d.close()
    finally:
        app.processEvents()


def test_venv_create_done_chains_validate(monkeypatch):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._new_prefix = "/e"
        d._new_kind = "venv"
        started = []
        d._start = lambda kind, argv: started.append((kind, argv))
        d._on_done(("venv-create", 0, "created"))
        assert started and started[0][0] == "validate"
        assert started[0][1] == doctor_gui.envtype.verify_python_argv(
            doctor_gui.envtype.resolve_new_python("/e", "venv"))
        d.close()
    finally:
        app.processEvents()


def test_venv_create_without_pip_and_default_dir(monkeypatch, tmp_path):
    app = _qapp()
    try:
        base = tmp_path / ("python.exe" if os.name == "nt" else "python")
        base.write_text("")
        monkeypatch.setenv("WORKON_HOME", str(tmp_path / "wh"))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="base", python_exe=str(base), kind="venv", backend="pip",
            name=None, prefix=str(tmp_path / "base"), conda_exe=None,
            is_base=False, is_shared=False))
        monkeypatch.setattr(d, "_low_disk", lambda p: False)
        d.name_edit.setText("proj")
        d.dir_edit.setText("")                             # blank -> prefilled default
        d.without_pip.setChecked(True)                     # F-B.2: --without-pip wired
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_create_venv()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "venv-create" and "--without-pip" in argv
        assert argv[-1] == os.path.join(str(tmp_path / "wh"), "proj")   # $WORKON_HOME/<name>
        assert d.dir_edit.text() == argv[-1]               # dir_edit got prefilled
        d.close()
    finally:
        app.processEvents()


def test_create_venv_missing_target_dir_warns_no_dispatch(monkeypatch, tmp_path):
    app = _qapp()
    try:
        base = tmp_path / ("python.exe" if os.name == "nt" else "python")
        base.write_text("")
        monkeypatch.setattr(os, "getcwd", lambda: str(tmp_path))
        monkeypatch.setenv("WORKON_HOME", "")
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="base", python_exe=str(base), kind="venv", backend="pip",
            name=None, prefix=str(tmp_path / "base"), conda_exe=None,
            is_base=False, is_shared=False))
        # Force the default prefill to still be blank so the "need target dir" guard fires.
        monkeypatch.setattr(d, "_default_venv_dir", lambda: "")
        warned = []
        monkeypatch.setattr(doctor_gui.QtWidgets.QMessageBox, "warning",
                            lambda *a, **k: warned.append(a))
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_create_venv()
        assert calls == []
        assert warned and warned[0][2] == doctor_gui.i18n.tr("pkg.need_target_dir", "en")
        d.close()
    finally:
        app.processEvents()


def test_create_venv_nonwritable_parent_warns_no_dispatch(monkeypatch, tmp_path):
    app = _qapp()
    try:
        base = tmp_path / ("python.exe" if os.name == "nt" else "python")
        base.write_text("")
        target = str(tmp_path / "missingparent" / "newvenv")
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="base", python_exe=str(base), kind="venv", backend="pip",
            name=None, prefix=str(tmp_path / "base"), conda_exe=None,
            is_base=False, is_shared=False))
        monkeypatch.setattr(d, "_low_disk", lambda p: False)
        d.dir_edit.setText(target)
        warned = []
        monkeypatch.setattr(doctor_gui.QtWidgets.QMessageBox, "warning",
                            lambda *a, **k: warned.append(a))
        monkeypatch.setattr(os, "access", lambda p, mode: False)
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_create_venv()
        assert calls == []
        assert warned and warned[0][2] == doctor_gui.i18n.tr("pkg.dir_not_writable", "en")
        d.close()
    finally:
        app.processEvents()


def test_create_venv_populated_target_refused(monkeypatch, tmp_path):
    app = _qapp()
    try:
        base = tmp_path / ("python.exe" if os.name == "nt" else "python")
        base.write_text("")
        target = tmp_path / "populated"
        target.mkdir()
        (target / "somefile.txt").write_text("x")
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="base", python_exe=str(base), kind="venv", backend="pip",
            name=None, prefix=str(tmp_path / "base"), conda_exe=None,
            is_base=False, is_shared=False))
        monkeypatch.setattr(d, "_low_disk", lambda p: False)
        d.dir_edit.setText(str(target))
        warned = []
        monkeypatch.setattr(doctor_gui.QtWidgets.QMessageBox, "warning",
                            lambda *a, **k: warned.append(a))
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_create_venv()
        assert calls == []
        assert warned and warned[0][2] == doctor_gui.i18n.tr("pkg.dir_not_empty", "en")
        d.close()
    finally:
        app.processEvents()


def test_venv_create_failure_offers_delete_partial(monkeypatch):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._new_prefix = "/e"
        d._new_kind = "venv"
        offered = []
        d._offer_delete_partial = lambda: offered.append(True)
        logged = []
        d._log = lambda text: logged.append(text)
        d._on_done(("venv-create", 1, "boom"))
        assert offered == [True]                            # F-B.2 create-failure recovery
        assert d._busy is False                              # lock released before offering delete
        assert logged and logged[0] == doctor_gui.i18n.tr("pkg.op_failed", "en")
        d.close()
    finally:
        app.processEvents()


# --- EnvironmentsDialog create-conda (Task 15) ------------------------------- #

def test_create_conda_dispatch_includes_pip_and_python(monkeypatch):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", parent=None, runner=lambda c, e: 0,
                                          env_lister=list)
        d._conda_exe = "/opt/conda/bin/conda"
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="conda: base", python_exe="/py", kind="conda-base", backend="conda",
            name="base", prefix="/opt/conda", conda_exe="/opt/conda/bin/conda",
            is_base=True, is_shared=True))
        monkeypatch.setattr(doctor_gui.os.path, "isdir", lambda p: False)  # prefix free
        monkeypatch.setattr(d, "_low_disk", lambda p: False)
        d.name_edit.setText("fresh")
        d.pyver_edit.setText("3.12")
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_create_conda()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "conda-create"
        assert "python=3.12" in argv and argv[-1] == "pip"     # always pins python + adds pip
        assert "--yes" in argv and "--json" in argv and "fresh" in argv
        assert d._new_kind == "conda"
        assert d._new_prefix == doctor_gui.envtype.conda_prefix_for_name(d._conda_exe, "fresh")
        d.close()
    finally:
        app.processEvents()


def test_create_conda_rejects_reserved_name(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        warned = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._conda_exe = "/opt/conda/bin/conda"
        d.name_edit.setText("base")                            # reserved -> valid_env_name False
        calls = []
        d._run = lambda kind, argv: calls.append(kind)
        d.on_create_conda()
        assert calls == [] and warned                          # refused, no dispatch
        d.close()
    finally:
        app.processEvents()


def test_create_conda_rejects_bad_name(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        warned = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._conda_exe = "/opt/conda/bin/conda"
        d.name_edit.setText("bad name!")                       # spaces/shell chars -> invalid
        calls = []
        d._run = lambda kind, argv: calls.append(kind)
        d.on_create_conda()
        assert calls == [] and warned
        assert warned[0][2] == doctor_gui.i18n.tr("pkg.bad_env_name", "en")
        d.close()
    finally:
        app.processEvents()


def test_create_conda_no_conda_steers_to_venv(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        warned = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._conda_exe = None
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="current", python_exe="/py", kind="system", backend="pip",
            name=None, prefix="/usr", conda_exe=None, is_base=False, is_shared=True))
        d.name_edit.setText("fresh")
        calls = []
        d._run = lambda kind, argv: calls.append(kind)
        d.on_create_conda()
        assert calls == []                                     # no conda argv dispatched
        assert warned and warned[0][2] == doctor_gui.i18n.tr("pkg.no_conda", "en")
        d.close()
    finally:
        app.processEvents()


def test_create_conda_name_taken_refused(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        warned = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        d = doctor_gui.EnvironmentsDialog(
            lang="en", runner=lambda c, e: 0,
            env_lister=lambda: ["/opt/conda/envs/fresh"])       # already registered
        d._conda_exe = "/opt/conda/bin/conda"
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="conda: base", python_exe="/py", kind="conda-base", backend="conda",
            name="base", prefix="/opt/conda", conda_exe="/opt/conda/bin/conda",
            is_base=True, is_shared=True))
        d.name_edit.setText("fresh")
        calls = []
        d._run = lambda kind, argv: calls.append(kind)
        d.on_create_conda()
        assert calls == []
        assert warned and warned[0][2] == doctor_gui.i18n.tr("pkg.env_exists", "en")
        d.close()
    finally:
        app.processEvents()


def test_create_conda_bad_python_version_refused(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        warned = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._conda_exe = "/opt/conda/bin/conda"
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="conda: base", python_exe="/py", kind="conda-base", backend="conda",
            name="base", prefix="/opt/conda", conda_exe="/opt/conda/bin/conda",
            is_base=True, is_shared=True))
        monkeypatch.setattr(doctor_gui.os.path, "isdir", lambda p: False)
        d.name_edit.setText("fresh")
        d.pyver_edit.setText("not-a-version")
        calls = []
        d._run = lambda kind, argv: calls.append(kind)
        d.on_create_conda()
        assert calls == []
        assert warned and warned[0][2] == doctor_gui.i18n.tr("pkg.bad_py_version", "en")
        d.close()
    finally:
        app.processEvents()


def test_create_conda_blank_python_version_refused(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        warned = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._conda_exe = "/opt/conda/bin/conda"
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="conda: base", python_exe="/py", kind="conda-base", backend="conda",
            name="base", prefix="/opt/conda", conda_exe="/opt/conda/bin/conda",
            is_base=True, is_shared=True))
        monkeypatch.setattr(doctor_gui.os.path, "isdir", lambda p: False)
        d.name_edit.setText("fresh")
        d.pyver_edit.setText("")                     # cleared -> must refuse (never create python-less env)
        calls = []
        d._run = lambda kind, argv: calls.append(kind)
        d.on_create_conda()
        assert calls == []                                     # refused, no dispatch
        assert warned and warned[0][2] == doctor_gui.i18n.tr("pkg.bad_py_version", "en")
        d.close()
    finally:
        app.processEvents()


def test_conda_create_done_ok_chains_validate(monkeypatch):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._new_prefix = "/opt/conda/envs/fresh"
        d._new_kind = "conda"
        started = []
        d._start = lambda kind, argv: started.append((kind, argv))
        ok_json = '{"success":true,"actions":{}}'
        d._on_done(("conda-create", 1, ok_json))               # rc!=0 but json says success -> NOT rc
        assert started and started[0][0] == "validate"
        assert started[0][1] == doctor_gui.envtype.verify_python_argv(
            doctor_gui.envtype.resolve_new_python("/opt/conda/envs/fresh", "conda"))
        d.close()
    finally:
        app.processEvents()


def test_conda_create_done_fail_offers_delete_partial(monkeypatch):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._new_prefix = "/opt/conda/envs/fresh"
        d._new_kind = "conda"
        offered = []
        d._offer_delete_partial = lambda: offered.append(True)
        logged = []
        d._log = lambda text: logged.append(text)
        fail_json = '{"success":false,"exception_name":"PackagesNotFoundError"}'
        d._on_done(("conda-create", 0, fail_json))              # rc==0 but json says failure -> NOT rc
        assert offered == [True]
        assert d._busy is False
        assert logged and logged[0] == doctor_gui.i18n.tr("pkg.op_failed", "en")
        d.close()
    finally:
        app.processEvents()


# --- EnvironmentsDialog delete env (Task 16) --------------------------------- #

def test_delete_conda_dispatches_env_remove(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="conda: dev", python_exe="/py", kind="conda", backend="conda",
            name="dev", prefix="/opt/conda/envs/dev", conda_exe="/opt/conda/bin/conda",
            is_base=False, is_shared=False))
        monkeypatch.setattr(doctor_gui.envtype, "can_delete_conda", lambda *a, **k: (True, ""))
        d.confirm_edit.setText("dev")                          # typed-name matches basename
        calls = []
        d._run = lambda kind, argv, **kw: calls.append((kind, argv))   # _run now takes status=
        d.on_delete()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "conda-delete"
        assert argv[:3] == ["/opt/conda/bin/conda", "env", "remove"]  # env remove, never rmtree
        d.close()
    finally:
        app.processEvents()


def test_delete_conda_refuses_when_no_conda_exe(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        warned = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="conda: dev", python_exe="/py", kind="conda", backend="conda",
            name="dev", prefix="/opt/conda/envs/dev", conda_exe=None,   # F-safety-2: exe is None
            is_base=False, is_shared=False))
        monkeypatch.setattr(doctor_gui.envtype, "can_delete_conda", lambda *a, **k: (True, ""))
        d.confirm_edit.setText("dev")
        calls = []
        d._run = lambda kind, argv, **kw: calls.append(kind)
        d.on_delete()
        assert calls == [] and warned                          # refused with pkg.no_conda, no argv[0]=None
        d.close()
    finally:
        app.processEvents()


def test_delete_wires_active_target_prefix(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        prefix = str(tmp_path / "v")
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="venv: v", python_exe="/py", kind="venv", backend="pip",
            name="v", prefix=prefix, conda_exe=None, is_base=False, is_shared=False))
        monkeypatch.setattr(d, "_active_target_prefix", lambda: "/the/active/env")
        seen = {}
        def _guard(target, **kw):
            seen.update(kw)
            return (True, "")
        monkeypatch.setattr(doctor_gui.envtype, "can_delete_venv", _guard)
        d.confirm_edit.setText("v")
        d._start_delete = lambda t: None
        d.on_delete()
        assert seen.get("selected_prefix") == "/the/active/env"  # F-safety-3: real in-use env wired
        d.close()
    finally:
        app.processEvents()


def test_delete_venv_uses_fsworker_and_repopulates(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
        deleted = []
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list,
                                          deleter=lambda t: (deleted.append(t) or (True, "")))
        prefix = str(tmp_path / "v")
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="venv: v", python_exe="/py", kind="venv", backend="pip",
            name="v", prefix=prefix, conda_exe=None, is_base=False, is_shared=False))
        monkeypatch.setattr(doctor_gui.envtype, "can_delete_venv", lambda *a, **k: (True, ""))
        d.confirm_edit.setText("v")
        d.on_delete()
        _wait_workers(d, app)
        assert deleted == [prefix]                             # ran through the _FsWorker seam
        assert not d._busy                                     # lock released in _on_delete_done
        d.close()
    finally:
        app.processEvents()


def test_delete_empty_confirm_never_arms(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        warned = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="venv: v", python_exe="/py", kind="venv", backend="pip",
            name="v", prefix="/home/u/.virtualenvs/v", conda_exe=None,
            is_base=False, is_shared=False))
        monkeypatch.setattr(doctor_gui.envtype, "can_delete_venv", lambda *a, **k: (True, ""))
        d.confirm_edit.setText("")                             # empty box must NOT arm delete
        started = []
        d._start_delete = lambda t: started.append(t)
        d.on_delete()
        assert started == [] and warned
        d.close()
    finally:
        app.processEvents()


def test_delete_venv_guard_refusal_blocks_dispatch(monkeypatch):
    # F-safety: the pure guard is consulted FIRST; a refusal (running/base/selected) must show the
    # returned reason_key and must NOT reach _start_delete, even with a matching typed name.
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        warned = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="venv: v", python_exe="/py", kind="venv", backend="pip",
            name="v", prefix="/home/u/.virtualenvs/v", conda_exe=None,
            is_base=False, is_shared=False))
        monkeypatch.setattr(doctor_gui.envtype, "can_delete_venv",
                            lambda *a, **k: (False, "pkg.cannot_delete_running"))
        d.confirm_edit.setText("v")                            # typed-name matches, guard still wins
        started = []
        d._start_delete = lambda t: started.append(t)
        d.on_delete()
        assert started == []                                   # refused -> no dispatch
        assert warned and warned[0][2] == doctor_gui.i18n.tr("pkg.cannot_delete_running", "en")
        d.close()
    finally:
        app.processEvents()


def test_delete_conda_guard_refusal_blocks_dispatch(monkeypatch):
    # Same as above for the conda branch (e.g. selected/base refusal) - no conda-delete dispatch.
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        warned = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="conda: dev", python_exe="/py", kind="conda", backend="conda",
            name="dev", prefix="/opt/conda/envs/dev", conda_exe="/opt/conda/bin/conda",
            is_base=False, is_shared=False))
        monkeypatch.setattr(doctor_gui.envtype, "can_delete_conda",
                            lambda *a, **k: (False, "pkg.cannot_delete_active"))
        d.confirm_edit.setText("dev")
        calls = []
        d._run = lambda kind, argv, **kw: calls.append(kind)
        d.on_delete()
        assert calls == []
        assert warned and warned[0][2] == doctor_gui.i18n.tr("pkg.cannot_delete_active", "en")
        d.close()
    finally:
        app.processEvents()


# --- Task 17: clone env (conda --clone + venv freeze/create/install chain) ------------------ #

def test_clone_conda_uses_clone_flag(monkeypatch):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._conda_exe = "/opt/conda/bin/conda"
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="conda: dev", python_exe="/py", kind="conda", backend="conda",
            name="dev", prefix="/opt/conda/envs/dev", conda_exe="/opt/conda/bin/conda",
            is_base=False, is_shared=False))
        monkeypatch.setattr(doctor_gui.os.path, "isdir", lambda p: False)
        monkeypatch.setattr(d, "_low_disk", lambda p: False)
        d.name_edit.setText("copy")
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_clone()
        kind, argv = calls[0]
        assert kind == "conda-clone" and "--clone" in argv and "dev" in argv and "copy" in argv
        d.close()
    finally:
        app.processEvents()


def test_clone_venv_chain_freeze_create_install(monkeypatch, tmp_path):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        target = str(tmp_path / "copy")
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="venv: v", python_exe="/src/py", kind="venv", backend="pip",
            name="v", prefix="/src", conda_exe=None, is_base=False, is_shared=False))
        monkeypatch.setattr(d, "_low_disk", lambda p: False)
        d.dir_edit.setText(target)
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_clone()
        assert calls[0][0] == "venv-clone-freeze"
        assert calls[0][1] == doctor_gui.packages.pip_freeze_argv("/src/py")
        # freeze done -> writes the EXTRACTED body (echo/banner stripped) -> starts venv-clone-create
        started = []
        d._start = lambda kind, argv: started.append((kind, argv))
        # the REAL captured stream: "$ <cmd>" echo + a pip notice + the requirement
        d._on_done(("venv-clone-freeze", 0,
                    "$ /src/py -m pip freeze\n[notice] pip 25 available\nnumpy==2.5\n"))
        assert d._clone_tmp and os.path.isfile(d._clone_tmp)
        with open(d._clone_tmp, encoding="utf-8") as f:
            written = f.read()
        assert "numpy==2.5" in written                     # F-critical-1: real requirement kept
        assert "$ " not in written and "[notice]" not in written   # echo + banner stripped
        assert started[0][0] == "venv-clone-create"
        # create done -> starts install into the new venv's python
        d._on_done(("venv-clone-create", 0, "ok"))
        assert started[1][0] == "venv-clone-install"
        # install done -> temp removed, validate chained
        tmp = d._clone_tmp
        d._on_done(("venv-clone-install", 0, "ok"))
        assert started[2][0] == "validate" and not os.path.isfile(tmp)
        d.close()
    finally:
        app.processEvents()


def test_clone_venv_lock_blocked_leaves_no_temp(monkeypatch, tmp_path):
    # When a sibling dialog is busy, _run refuses. The venv-clone temp requirements file must NOT be
    # mkstemp'd-then-orphaned: reachable now that Task 20 wired _other_dialog_busy into the lock.
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="venv: v", python_exe="/src/py", kind="venv", backend="pip",
            name="v", prefix="/src", conda_exe=None, is_base=False, is_shared=False))
        monkeypatch.setattr(d, "_low_disk", lambda p: False)
        monkeypatch.setattr(d, "_lock_blocked", lambda: True)   # a sibling op is in flight
        d.dir_edit.setText(str(tmp_path / "copy"))
        d.on_clone()
        assert d._clone_tmp is None                             # refused before mkstemp - nothing orphaned
        d.close()
    finally:
        app.processEvents()


# --- EnvironmentsDialog export env (Task 18) --------------------------------- #

def test_export_conda_writes_yaml_atomically(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        out = str(tmp_path / "environment.yml")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (out, "")))

        def runner(cmd, emit):
            # the REAL stream shape: the "$ <cmd>" echo first, then a conda banner, THEN the YAML
            if cmd[1:3] == ["env", "export"]:
                emit("$ " + " ".join(cmd))
                emit("Collecting package metadata (repodata.json): done")
                emit("name: dev")
                emit("dependencies:")
                emit("- python=3.12")
            return 0

        d = doctor_gui.EnvironmentsDialog(lang="en", runner=runner, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="conda: dev", python_exe="/py", kind="conda", backend="conda",
            name="dev", prefix="/e", conda_exe="/opt/conda/bin/conda",
            is_base=False, is_shared=False))
        d.on_export()
        _wait_workers(d, app)
        with open(out, encoding="utf-8") as f:
            body = f.read()
        assert body.startswith("name: dev")                # F-critical-1: echo + banner stripped
        assert "python=3.12" in body
        assert "$ " not in body and "Collecting package metadata" not in body
        assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())
        d.close()
    finally:
        app.processEvents()


def test_export_conda_argv_from_history_and_no_builds(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        out = str(tmp_path / "environment.yml")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (out, "")))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="conda: dev", python_exe="/py", kind="conda", backend="conda",
            name="dev", prefix="/e", conda_exe="/opt/conda/bin/conda",
            is_base=False, is_shared=False))
        d.from_history.setChecked(True)                    # default no_builds stays checked
        logged = []
        d._log = lambda text: logged.append(text)
        calls = []
        d._run = lambda kind, argv, **kw: calls.append((kind, argv, kw))
        d.on_export()
        assert calls[0][0] == "conda-export"
        assert calls[0][1] == doctor_gui.packages.conda_env_export_argv(
            "/opt/conda/bin/conda", name="dev", prefix="/e", from_history=True, no_builds=True)
        assert calls[0][2].get("status") == "pkg.exporting"
        assert doctor_gui.i18n.tr("pkg.from_history_warn", "en") in logged   # pkg.from_history drops pip
        d.close()
    finally:
        app.processEvents()


def test_export_venv_writes_freeze_body_atomically(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        out = str(tmp_path / "requirements.txt")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (out, "")))

        def runner(cmd, emit):
            # the REAL stream shape: echo line + a pip notice banner, THEN the requirement
            emit("$ " + " ".join(cmd))
            emit("[notice] A new release of pip is available")
            emit("numpy==2.1")
            return 0

        d = doctor_gui.EnvironmentsDialog(lang="en", runner=runner, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="venv: v", python_exe="/src/py", kind="venv", backend="pip",
            name="v", prefix="/src", conda_exe=None, is_base=False, is_shared=False))
        d.on_export()
        _wait_workers(d, app)
        with open(out, encoding="utf-8") as f:
            body = f.read()
        assert body.strip() == "numpy==2.1"                # F-critical-1: echo + banner stripped
        assert "$ " not in body and "[notice]" not in body
        assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())
        d.close()
    finally:
        app.processEvents()


def test_export_cancel_writes_nothing(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: ("", "")))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="conda: dev", python_exe="/py", kind="conda", backend="conda",
            name="dev", prefix="/e", conda_exe="/opt/conda/bin/conda",
            is_base=False, is_shared=False))
        calls = []
        d._run = lambda kind, argv, **kw: calls.append(kind)
        d.on_export()
        assert calls == []                                 # cancelled dialog -> no dispatch, no write
        assert list(tmp_path.iterdir()) == []
        d.close()
    finally:
        app.processEvents()


def test_export_empty_body_logs_error_no_write(tmp_path):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        out = str(tmp_path / "environment.yml")
        d._export_path = out
        logged = []
        d._log = lambda text: logged.append(text)
        d._on_done(("conda-export", 0,
                    "$ conda env export\nCollecting package metadata (repodata.json): done\n"))
        assert not os.path.exists(out)                      # extraction yielded nothing -> no write
        assert doctor_gui.i18n.tr("pkg.req_empty", "en") in logged
        assert not d._busy
        d.close()
    finally:
        app.processEvents()


# --- EnvironmentsDialog import env (Task 19) --------------------------------- #

def test_import_yaml_new_env_uses_create_file(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        yml = tmp_path / "environment.yml"
        yml.write_text("name: dev\n")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: (str(yml), "")))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._conda_exe = "/opt/conda/bin/conda"
        d.name_edit.setText("")                                # no name -> YAML names it
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_import()
        kind, argv = calls[0]
        assert kind == "conda-import"
        assert argv[:4] == ["/opt/conda/bin/conda", "env", "create", "--file"]
        assert d._new_prefix is None                           # YAML names it -> prefix unknown
        d.close()
    finally:
        app.processEvents()


def test_import_yaml_no_conda_steers_to_warning(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        yml = tmp_path / "environment.yml"
        yml.write_text("name: dev\n")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: (str(yml), "")))
        warned = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._conda_exe = None                                    # F-B.2: no conda -> steer, don't crash
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_import()
        assert calls == []
        assert warned and warned[0][2] == doctor_gui.i18n.tr("pkg.no_conda", "en")
        d.close()
    finally:
        app.processEvents()


def test_import_yaml_existing_env_no_prune_dispatches_update(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        yml = tmp_path / "environment.yml"
        yml.write_text("name: dev\n")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: (str(yml), "")))
        asked = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: asked.append(True) or QtWidgets.QMessageBox.Yes))
        d = doctor_gui.EnvironmentsDialog(
            lang="en", runner=lambda c, e: 0,
            env_lister=lambda: ["/opt/conda/envs/dev"])        # already registered
        d._conda_exe = "/opt/conda/bin/conda"
        d.name_edit.setText("dev")
        assert not d.prune.isChecked()                          # default OFF
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_import()
        assert asked == []                                     # prune off -> no confirm dialog at all
        kind, argv = calls[0]
        assert kind == "conda-import-update"
        assert argv == doctor_gui.packages.conda_env_update_argv(
            "/opt/conda/bin/conda", str(yml), name="dev", prune=False)
        assert "--prune" not in argv
        assert d._new_prefix == doctor_gui.envtype.conda_prefix_for_name(
            "/opt/conda/bin/conda", "dev")
        d.close()
    finally:
        app.processEvents()


def test_import_yaml_existing_env_prune_confirmed_dispatches_prune(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        yml = tmp_path / "environment.yml"
        yml.write_text("name: dev\n")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: (str(yml), "")))
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes))
        d = doctor_gui.EnvironmentsDialog(
            lang="en", runner=lambda c, e: 0,
            env_lister=lambda: ["/opt/conda/envs/dev"])
        d._conda_exe = "/opt/conda/bin/conda"
        d.name_edit.setText("dev")
        d.prune.setChecked(True)                                # DESTRUCTIVE -> requires the confirm
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_import()
        kind, argv = calls[0]
        assert kind == "conda-import-update"
        assert argv == doctor_gui.packages.conda_env_update_argv(
            "/opt/conda/bin/conda", str(yml), name="dev", prune=True)
        assert "--prune" in argv
        d.close()
    finally:
        app.processEvents()


def test_import_yaml_existing_env_prune_declined_no_dispatch(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        yml = tmp_path / "environment.yml"
        yml.write_text("name: dev\n")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: (str(yml), "")))
        monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                            staticmethod(lambda *a, **k: QtWidgets.QMessageBox.No))
        d = doctor_gui.EnvironmentsDialog(
            lang="en", runner=lambda c, e: 0,
            env_lister=lambda: ["/opt/conda/envs/dev"])
        d._conda_exe = "/opt/conda/bin/conda"
        d.name_edit.setText("dev")
        d.prune.setChecked(True)
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_import()
        assert calls == []                                     # declined -> nothing dispatched
        d.close()
    finally:
        app.processEvents()


def test_import_txt_venv_chain(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        req = tmp_path / "requirements.txt"
        req.write_text("numpy==2.5\n")
        target = str(tmp_path / "imported")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: (str(req), "")))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="current", python_exe="/base/py", kind="venv", backend="pip",
            name=None, prefix="/base", conda_exe=None, is_base=False, is_shared=False))
        monkeypatch.setattr(d, "_low_disk", lambda p: False)
        d.dir_edit.setText(target)
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_import()
        assert calls[0][0] == "venv-import-create"
        started = []
        d._start = lambda kind, argv: started.append((kind, argv))
        d._on_done(("venv-import-create", 0, "ok"))
        assert started[0][0] == "venv-import-install"
        assert started[0][1] == doctor_gui.packages.pip_install_req_argv(
            doctor_gui.envtype.resolve_new_python(target, "venv"), str(req))
        d._on_done(("venv-import-install", 0, "ok"))
        assert started[1][0] == "validate"
        d.close()
    finally:
        app.processEvents()


def test_import_txt_empty_target_dir_warns(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        req = tmp_path / "requirements.txt"
        req.write_text("numpy==2.5\n")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: (str(req), "")))
        warned = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="current", python_exe="/base/py", kind="venv", backend="pip",
            name=None, prefix="/base", conda_exe=None, is_base=False, is_shared=False))
        d.dir_edit.setText("")                                 # blank + not import_into -> refused
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_import()
        assert calls == []
        assert warned and warned[0][2] == doctor_gui.i18n.tr("pkg.need_target_dir", "en")
        d.close()
    finally:
        app.processEvents()


def test_import_txt_into_current_env(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        req = tmp_path / "requirements.txt"
        req.write_text("numpy==2.5\n")
        sel_py = tmp_path / ("python.exe" if os.name == "nt" else "python")
        sel_py.write_text("")                              # must be a real file for the isfile guard
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: (str(req), "")))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="current", python_exe=str(sel_py), kind="venv", backend="pip",
            name=None, prefix=str(tmp_path), conda_exe=None, is_base=False, is_shared=False))
        d.import_into.setChecked(True)                     # F-B.2: install into selected env
        d.dir_edit.setText("")                             # no target dir needed in this mode
        calls = []
        d._run = lambda kind, argv, **kw: calls.append((kind, argv))
        d.on_import()
        assert len(calls) == 1
        kind, argv = calls[0]
        assert kind == "req-install"
        assert argv == doctor_gui.packages.pip_install_req_argv(str(sel_py), str(req))
        d.close()
    finally:
        app.processEvents()


def test_import_txt_into_current_env_missing_python_warns(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        req = tmp_path / "requirements.txt"
        req.write_text("numpy==2.5\n")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: (str(req), "")))
        warned = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target", lambda: doctor_gui.envtype.TargetEnv(
            label="current", python_exe=str(tmp_path / "gone-py"), kind="venv", backend="pip",
            name=None, prefix=str(tmp_path), conda_exe=None, is_base=False, is_shared=False))
        d.import_into.setChecked(True)
        calls = []
        d._run = lambda kind, argv, **kw: calls.append((kind, argv))
        d.on_import()
        assert calls == []
        assert warned and warned[0][2] == doctor_gui.i18n.tr("pkg.no_python", "en")
        d.close()
    finally:
        app.processEvents()


def test_import_missing_file_refused(monkeypatch, tmp_path):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        ghost = str(tmp_path / "gone.yml")                    # picked but never actually created
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: (ghost, "")))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._conda_exe = "/opt/conda/bin/conda"
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_import()
        assert calls == []
        d.close()
    finally:
        app.processEvents()


def test_import_cancelled_dialog_no_dispatch(monkeypatch):
    from PySide6 import QtWidgets
    app = _qapp()
    try:
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: ("", "")))
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        calls = []
        d._run = lambda kind, argv: calls.append((kind, argv))
        d.on_import()
        assert calls == []
        d.close()
    finally:
        app.processEvents()


def test_conda_import_done_ok_chains_validate_when_prefix_known(monkeypatch):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._new_prefix = "/opt/conda/envs/dev"
        d._new_kind = "conda"
        started = []
        d._start = lambda kind, argv: started.append((kind, argv))
        d._on_done(("conda-import-update", 0, ""))
        assert started and started[0][0] == "validate"
        assert started[0][1] == doctor_gui.envtype.verify_python_argv(
            doctor_gui.envtype.resolve_new_python("/opt/conda/envs/dev", "conda"))
        d.close()
    finally:
        app.processEvents()


def test_conda_import_done_ok_without_prefix_populates_and_releases(monkeypatch):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._new_prefix = None                                   # YAML named its own env
        d._new_kind = "conda"
        started = []
        d._start = lambda kind, argv: started.append((kind, argv))
        populated = []
        d._populate_envs = lambda: populated.append(True)
        logged = []
        d._log = lambda text: logged.append(text)
        d._on_done(("conda-import", 0, ""))
        assert started == []                                   # no prefix known -> can't chain validate
        assert populated == [True]
        assert logged and logged[0] == doctor_gui.i18n.tr("pkg.create_done", "en")
        assert d._busy is False
        d.close()
    finally:
        app.processEvents()


def test_venv_import_create_failure_offers_delete_partial(monkeypatch):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._new_prefix = "/e"
        d._new_kind = "venv"
        offered = []
        d._offer_delete_partial = lambda: offered.append(True)
        logged = []
        d._log = lambda text: logged.append(text)
        d._on_done(("venv-import-create", 1, "boom"))
        assert offered == [True]                               # F-B.2 create-failure recovery
        assert d._busy is False
        assert logged and logged[0] == doctor_gui.i18n.tr("pkg.op_failed", "en")
        d.close()
    finally:
        app.processEvents()


def test_venv_import_install_failure_offers_delete_partial(monkeypatch):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        d._new_prefix = "/e"
        d._new_kind = "venv"
        offered = []
        d._offer_delete_partial = lambda: offered.append(True)
        logged = []
        d._log = lambda text: logged.append(text)
        d._on_done(("venv-import-install", 1, "boom"))
        assert offered == [True]
        assert d._busy is False
        assert logged and logged[0] == doctor_gui.i18n.tr("pkg.op_failed", "en")
        d.close()
    finally:
        app.processEvents()


def test_req_install_done_logs_and_populates_no_delete_offer(monkeypatch):
    app = _qapp()
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        offered = []
        d._offer_delete_partial = lambda: offered.append(True)
        populated = []
        d._populate_envs = lambda: populated.append(True)
        logged = []
        d._log = lambda text: logged.append(text)
        d._on_done(("req-install", 0, "ok"))
        assert offered == []                    # NOT a newly-created env -> no delete-partial offer
        assert populated == [True]
        assert logged and logged[0] == doctor_gui.i18n.tr("pkg.create_done", "en")
        assert d._busy is False

        populated.clear()
        logged.clear()
        d._on_done(("req-install", 1, "boom"))
        assert offered == []
        assert populated == [True]
        assert logged and logged[0] == doctor_gui.i18n.tr("pkg.op_failed", "en")
        d.close()
    finally:
        app.processEvents()


# --- quality pass: honest confirm text, guards, failure surfacing ---------- #

def test_confirm_text_is_the_exact_command_the_worker_runs():
    from setup_ready import remedies
    from setup_ready.remedies import CONDA_ENV, VENV_LABEL, Remedy
    venv_txt = doctor_gui.remedy_cmd_text(Remedy("v", VENV_LABEL, "x"))
    create, install = remedies.venv_label_steps(["<python3.12>"])
    assert venv_txt == " ".join(create) + " && " + " ".join(install)
    assert remedies.label_venv_dir() in venv_txt and "-m pip install --upgrade" in venv_txt

    ran = []
    w = doctor_gui.RemedyWorker(Remedy("c", CONDA_ENV, "x", conda_exe="/c/conda"),
                                runner=lambda cmd, emit: (ran.append(cmd), 0)[1])
    w.run()
    shown = doctor_gui.remedy_cmd_text(Remedy("c", CONDA_ENV, "x", conda_exe="/c/conda"))
    assert shown == " && ".join(" ".join(c) for c in ran)


def test_pip_only_installs_refuse_a_base_env(monkeypatch, tmp_path):
    app = _qapp()
    from PySide6 import QtWidgets
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        monkeypatch.setattr(dlg, "_target", lambda: _conda_target(is_base=True, is_shared=True))
        warned, ran = [], []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        monkeypatch.setattr(dlg, "_run", lambda kind, argv: ran.append(kind))
        req = tmp_path / "requirements.txt"
        req.write_text("numpy\n", encoding="utf-8")
        monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                            staticmethod(lambda *a, **k: (str(req), "")))
        dlg._search_hit = {"name": "numpy", "version": "2", "summary": ""}
        dlg.on_install_search_hit()
        dlg.on_install_requirements()
        assert ran == [] and len(warned) == 2           # both refused, both explained
        dlg.close()
    finally:
        app.processEvents()


def test_an_exception_in_on_done_releases_the_dialog(monkeypatch):
    app = _qapp()
    try:
        dlg = doctor_gui.PackagesDialog(lang="en", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        dlg._set_busy(True)

        def boom(res):
            raise KeyError("unexpected")

        monkeypatch.setattr(dlg, "_on_done", boom)
        dlg._on_done_safe(("list", 0, ""))
        assert dlg._busy is False and "KeyError" in dlg.log.toPlainText()
        dlg.close()
    finally:
        app.processEvents()


def test_excepthook_surfaces_slot_errors_in_the_window(monkeypatch):
    import sys

    app = _qapp()
    from PySide6 import QtWidgets
    win = doctor_gui.DoctorWindow()
    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical",
                        staticmethod(lambda *a, **k: shown.append(a[2])))
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)    # restored after the test
    try:
        hook = doctor_gui._install_excepthook(win)
        assert sys.excepthook is hook
        try:
            raise ValueError("slot blew up")
        except ValueError as e:
            hook(type(e), e, e.__traceback__)
        assert "slot blew up" in win.log.toPlainText()
        assert shown == ["ValueError: slot blew up"]
    finally:
        win._closing = True
        win.close()
        app.processEvents()


def test_delete_guard_fails_closed_when_the_install_target_is_unknown(monkeypatch):
    app = _qapp()
    win = doctor_gui.DoctorWindow()
    try:
        class Broken:
            def isVisible(self):
                return True

            def _target(self):
                raise RuntimeError("combo torn down")

        win._pkg_dialog = Broken()
        with pytest.raises(RuntimeError):
            win._packages_target_prefix()        # propagates -> the delete that asked aborts
    finally:
        win._pkg_dialog = None
        win._closing = True
        win.close()
        app.processEvents()


def test_requirements_import_refuses_a_base_env(monkeypatch, tmp_path):
    app = _qapp()
    from PySide6 import QtWidgets
    try:
        d = doctor_gui.EnvironmentsDialog(lang="en", runner=lambda c, e: 0, env_lister=list)
        monkeypatch.setattr(d, "_source_target",
                            lambda: _conda_target(is_base=True, is_shared=True))
        warned, ran = [], []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            staticmethod(lambda *a, **k: warned.append(a)))
        monkeypatch.setattr(d, "_run", lambda kind, argv: ran.append(kind))
        d.import_into.setChecked(True)
        d._import_requirements(str(tmp_path / "requirements.txt"))
        assert ran == [] and len(warned) == 1
        d.close()
    finally:
        app.processEvents()


def test_pkg_worker_streams_a_real_child_process():
    import sys
    _qapp()
    w = doctor_gui.PkgWorker("list", [sys.executable, "-c", "print('alpha'); print('beta')"])
    got = []
    w.done.connect(got.append)
    w.run()                                             # synchronous: exercises the Popen path
    kind, rc, text = got[0]
    assert (kind, rc) == ("list", 0)
    assert text.splitlines()[1:] == ["alpha", "beta"]   # line 0 is the "$ cmd" echo


def test_pkg_worker_reports_a_missing_executable():
    _qapp()
    w = doctor_gui.PkgWorker("install", ["no-such-exe-setup-ready-test"])
    got = []
    w.done.connect(got.append)
    w.run()
    _kind, rc, text = got[0]
    assert rc == 1 and "error:" in text


def test_torch_remedy_adds_the_detected_wheel_index(monkeypatch):
    _qapp()
    from setup_ready import doctor
    from setup_ready.remedies import TORCH, Remedy
    monkeypatch.setattr(doctor, "detect", lambda: {"recommended": {"index_url": "https://idx/cu128"}})
    ran = []
    w = doctor_gui.RemedyWorker(Remedy("t", TORCH, "x", argv=["py", "-m", "pip", "install", "torch"]),
                                runner=lambda cmd, emit: (ran.append(cmd), 0)[1])
    codes = []
    w.finished_rc.connect(codes.append)
    w.run()
    assert ran == [["py", "-m", "pip", "install", "torch", "--index-url", "https://idx/cu128"]]
    assert codes == [0]


def test_background_workers_turn_errors_into_results():
    _qapp()

    def boom(*a):
        raise OSError("offline")

    fetched, deleted, scanned = [], [], []
    f = doctor_gui.FetchWorker("https://pypi.invalid/x", fetcher=boom)
    f.done.connect(fetched.append)
    f.run()
    d = doctor_gui._FsWorker("/nowhere", deleter=boom)
    d.done.connect(deleted.append)
    d.run()
    s = doctor_gui._EnvScanWorker(boom)
    s.result.connect(scanned.append)
    s.run()
    assert fetched == [(False, "offline")]
    assert deleted == [(False, "OSError: offline")]
    assert scanned == [[]]


def test_check_worker_reports_a_scan_failure(monkeypatch):
    _qapp()
    from setup_ready import doctor

    def broken(**k):
        raise RuntimeError("health scan process failed (exit 2): boom")

    monkeypatch.setattr(doctor, "build_report", broken)
    w = doctor_gui.CheckWorker()
    failed = []
    w.failed.connect(failed.append)
    w.run()
    assert failed == ["RuntimeError: health scan process failed (exit 2): boom"]


def test_ui_polish_rows_tiles_cta_and_dialog_labels():
    app = _qapp()
    from PySide6 import QtCore, QtGui, QtWidgets
    try:
        win = doctor_gui.DoctorWindow()
        win.lang = "en"
        win._retranslate()
        win.report = _report()
        win._rerender()
        # rows show a human title; the raw check id stays reachable in the tooltip
        labels = [w for w in win._body.findChildren(QtWidgets.QLabel)
                  if w.toolTip() == "dep:acquire:pyserial"]
        assert labels and "acquire feature" in labels[0].text()
        # a WARN report surfaces the labeled fix-all call to action; an all-OK one hides it
        assert not win.btn_fixall.isHidden() and win.btn_fixall.text()
        ok = HealthReport()
        ok.add(Check("python_version", "system", Status.OK, "Python 3.13"))
        win.report = ok
        win._rerender()
        assert win.btn_fixall.isHidden()
        # tiles are keyboard filters with a spoken name
        tile = win._tiles["pass"]
        assert tile.focusPolicy() == QtCore.Qt.StrongFocus and tile.accessibleName() == "Pass: 1"
        QtWidgets.QApplication.sendEvent(tile, QtGui.QKeyEvent(
            QtCore.QEvent.KeyPress, QtCore.Qt.Key_Space, QtCore.Qt.NoModifier))
        assert win._sev_filter == Status.OK
        # a cleared row is hidden at once (no ghost frame before deleteLater runs)
        box = QtWidgets.QLabel("x", win._body)
        win._body_lay.addWidget(box)
        doctor_gui._clear_layout(win._body_lay)
        assert box.isHidden()
        win._closing = True
        win.close()

        pkg = doctor_gui.PackagesDialog(lang="ko", auto_refresh=False, runner=lambda c, e: 0,
                                        env_lister=list)
        heads = [pkg.table.horizontalHeaderItem(i).text() for i in range(3)]
        assert heads == ["패키지", "버전", "최신"]
        pkg.retranslate("en")
        assert pkg.table.horizontalHeaderItem(0).text() == "Package"
        pkg.close()
        env = doctor_gui.EnvironmentsDialog(lang="ko", runner=lambda c, e: 0, env_lister=list)
        assert not any("{name}" in w.text() for w in env.findChildren(QtWidgets.QLabel))
        env.close()
    finally:
        app.processEvents()


def test_theme_assets_render_png_files_for_the_stylesheet():
    _qapp()
    import os as _os

    from setup_ready.gui_widgets import _theme_assets
    paths = _theme_assets("dark")
    assert set(paths) == {"arrow", "check"}
    assert all(_os.path.getsize(p) > 0 and "\\" not in p for p in paths.values())


def test_ui_polish_review_followups():
    app = _qapp()
    import sys as _sys

    from PySide6 import QtCore, QtGui, QtWidgets

    from setup_ready import profiles
    try:
        # a corrupt stored geometry must not stop the window from starting
        QtCore.QSettings("setup-ready", "setup-ready").setValue("ui/geometry", "garbage")
        win = doctor_gui.DoctorWindow()
        # menu-only actions keep their shortcuts although the menubar is hidden
        assert win.act_export.shortcut() == QtGui.QKeySequence("Ctrl+S")
        assert win.act_quit in win.actions() and win.act_export in win.actions()
        # the top-bar 'current' entry relabels on a language switch without a re-scan
        win.env_picker.clear()
        win.env_picker.addItem("x", _sys.executable)
        win.env_picker.setItemData(0, "current", doctor_gui.ROLE_LABEL)
        win.lang = "en"
        win._retranslate()
        assert win.env_picker.itemText(0) == "Current interpreter"
        # the fix-all CTA follows the profile: the only WARN row is an 'acquire' dependency
        win.report = _report()
        win._profile = profiles.get("training")
        win._rerender()
        assert win.btn_fixall.isHidden()
        win._profile = profiles.get("acquisition")
        win._rerender()
        assert not win.btn_fixall.isHidden()
        # a held Space toggles the tile filter once, not on every auto-repeat
        tile = win._tiles["warn"]
        for rep in (False, True, True):
            QtWidgets.QApplication.sendEvent(tile, QtGui.QKeyEvent(
                QtCore.QEvent.KeyPress, QtCore.Qt.Key_Space, QtCore.Qt.NoModifier, "", rep))
        assert win._sev_filter == Status.WARN
        win._closing = True
        win.close()
        # with the theme applied, push buttons take focus from Tab only (focus border = keyboard)
        doctor_gui._apply_theme(app)
        btn = QtWidgets.QPushButton("b")
        btn.ensurePolished()
        assert btn.focusPolicy() == QtCore.Qt.TabFocus
    finally:
        app.processEvents()
