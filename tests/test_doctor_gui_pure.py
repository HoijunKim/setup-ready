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
                "pyserial not installed", feature="acquire", extra="acq",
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


def test_status_colors_cover_all_statuses():
    for s in Status:
        assert s in doctor_gui.STATUS_COLOR and s in doctor_gui.STATUS_TAG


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
