"""Pure view-model + helper tests for the doctor GUI module.

These exercise only subprocess/Qt-free functions in ``setup_ready.doctor_gui`` (report rows,
badges, verdict, atomic write, venv rmtree, fix plan), so they run WITHOUT the [gui] extra
installed. The offscreen Qt smoke tests that need PySide6 live in test_doctor_gui.py, which
skips as a whole when PySide6 is absent.
"""
import os

import pytest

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


def test_report_rows_and_grouping():
    r = _report()
    assert len(doctor_gui.report_rows(r)) == 4
    grouped = doctor_gui.rows_by_category(r)
    assert list(grouped) == ["system", "dependencies", "devices"]   # display order, present only
    assert grouped["dependencies"][1]["status"] is Status.WARN


def test_feature_badges_and_summary():
    r = _report()
    fb = dict(doctor_gui.feature_badges(r))
    assert fb["core"] is Status.OK and fb["acquire"] is Status.WARN
    assert "1 warn" in doctor_gui.summary_line(r)
    assert "warning" in doctor_gui.verdict_text(r)


def test_verdict_key_and_counts():
    r = _report()
    assert doctor_gui.verdict_key(r) == "verdict.warn"
    c = doctor_gui.summary_counts(r)
    assert c["warn"] == 1 and set(c) == {"ok", "warn", "fail", "info"}


def test_status_tags_cover_all_statuses():
    for s in Status:
        assert s in doctor_gui.STATUS_SEV and s in doctor_gui.STATUS_TAG


def test_row_title_is_human_and_falls_back_to_the_raw_id():
    assert doctor_gui.row_title({"name": "python_version"}, "en") == "Python version"
    assert doctor_gui.row_title({"name": "dep:core:numpy"}, "en") == "core feature"
    assert doctor_gui.row_title({"name": "dep:core:numpy"}, "ko") == "core 기능"
    assert doctor_gui.row_title({"name": "wheels:torch"}, "en") == "Wheel availability"
    assert doctor_gui.row_title({"name": "brand_new_check"}, "en") == "brand_new_check"


def test_missing_dist_names_excludes_torch():
    r = HealthReport()
    r.add(Check("dep:train:torch", "dependencies", Status.WARN, fix_dists=("torch",)))
    r.add(Check("dep:acquire:pyserial", "dependencies", Status.WARN, fix_dists=("pyserial",)))
    names = doctor_gui.missing_dist_names(r)
    assert "pyserial" in names and "torch" not in names


def test_atomic_write_text_replaces_and_survives(tmp_path):
    target = tmp_path / "environment.yml"
    target.write_text("OLD CONTENT")
    doctor_gui._atomic_write_text(str(target), "name: dev\ndependencies:\n- python=3.12")
    got = target.read_text()
    assert "name: dev" in got and "OLD" not in got
    assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())  # temp cleaned
    # LF, not CRLF: newline="" on the fdopen must survive to the file on disk.
    raw = target.read_bytes()
    assert b"\r\n" not in raw and b"\n" in raw


def test_atomic_write_text_crash_safety_preserves_original(tmp_path, monkeypatch):
    target = tmp_path / "environment.yml"
    target.write_text("ORIGINAL CONTENT\n")

    def bad_fsync(fd):
        raise OSError("simulated crash mid-write")

    monkeypatch.setattr(os, "fsync", bad_fsync)
    with pytest.raises(OSError):
        doctor_gui._atomic_write_text(str(target), "new content that must never land")
    # the pre-existing file is untouched (never truncated/replaced)...
    assert target.read_text() == "ORIGINAL CONTENT\n"
    # ...and the orphaned temp file was cleaned up, not left behind.
    assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())


def test_rmtree_venv_removes_tree_including_readonly(tmp_path):
    import stat
    venv = tmp_path / "v"
    (venv / "Scripts").mkdir(parents=True)
    ro = venv / "Scripts" / "python.pyc"
    ro.write_text("x")
    os.chmod(ro, stat.S_IREAD)                # a normal venv holds read-only files
    ok, detail = doctor_gui._rmtree_venv(str(venv))
    assert ok and detail == "" and not venv.exists()


@pytest.mark.skipif(os.name != "nt",
                    reason="a read-only file blocks deletion only on Windows; on POSIX it is "
                           "removed via the writable parent dir, so the chmod-recovery path (and "
                           "this failure mode) never triggers")
def test_rmtree_venv_permission_error_persists(tmp_path, monkeypatch):
    import stat
    venv = tmp_path / "v"
    (venv / "Scripts").mkdir(parents=True)
    ro = venv / "Scripts" / "python.pyc"
    ro.write_text("x")
    os.chmod(ro, stat.S_IREAD)                # a normal venv holds read-only files

    def bad_chmod(path, mode):
        raise PermissionError("locked (active shell holds it open)")

    monkeypatch.setattr(os, "chmod", bad_chmod)   # the onerror read-only retry can't recover
    ok, detail = doctor_gui._rmtree_venv(str(venv))
    assert ok is False
    assert detail                                 # captured message, not a raised exception


def test_fix_plan_installable_and_surfaces_blocked():
    import sys
    ok = HealthReport()
    ok.add(Check("dep:acquire:pyserial", "dependencies", Status.WARN, fix_dists=("pyserial",)))
    dists, note = doctor_gui.fix_plan(ok)
    assert dists == ["pyserial"] and note == ""

    r = HealthReport()
    r.add(Check("dep:label:mediapipe", "dependencies", Status.WARN, fix_dists=("mediapipe",)))
    dists, note = doctor_gui.fix_plan(r)
    if sys.version_info[:2] > (3, 12):                    # mediapipe has no wheel -> blocked
        assert dists == [] and "Blocked" in note
    else:
        assert "mediapipe" in dists


def test_rows_fall_back_to_english_text_without_i18n_keys():
    row = {"detail": "plain detail", "hint": "plain hint"}
    assert doctor_gui.row_detail(row, "ko") == "plain detail"
    assert doctor_gui.row_hint(row, "ko") == "plain hint"


def test_fix_plan_explains_why_nothing_is_installable(monkeypatch):
    from setup_ready import health
    monkeypatch.setattr(health, "pip_fix_plan",
                        lambda report, py=None: ([], ["mediapipe (no wheel for 3.13)"], True))
    dists, note = doctor_gui.fix_plan(HealthReport())
    assert dists == []
    assert "mediapipe (no wheel for 3.13)" in note and "--install" in note


def test_remedy_cmd_text_for_plain_remedies():
    from setup_ready.remedies import OPEN_URL, PIP, Remedy
    assert doctor_gui.remedy_cmd_text(Remedy("p", PIP, "x", argv=["py", "-m", "pip"])) == "py -m pip"
    assert doctor_gui.remedy_cmd_text(Remedy("u", OPEN_URL, "x", url="https://e.x")) == "https://e.x"


def test_env_runner_reports_output_and_survives_a_missing_executable():
    import sys
    rc, out = doctor_gui._env_runner([sys.executable, "-c", "print('hello')"])
    assert rc == 0 and out.strip() == "hello"
    assert doctor_gui._env_runner(["no-such-exe-setup-ready-test"]) == (1, "")


def test_find_py312_accepts_only_a_real_3_12(monkeypatch):
    import shutil
    import subprocess
    from types import SimpleNamespace

    from setup_ready import gui_model
    monkeypatch.setattr(shutil, "which", lambda exe: "/bin/" + exe if exe == "python3.12" else None)
    versions = {"py": "3.11", "/bin/python3.12": "3.12"}
    monkeypatch.setattr(subprocess, "run", lambda argv, **k: SimpleNamespace(
        returncode=0, stdout=versions[argv[0]] + "\n"))
    assert gui_model._find_py312() == ["/bin/python3.12"]
    monkeypatch.setattr(shutil, "which", lambda exe: None)
    assert gui_model._find_py312() is None
