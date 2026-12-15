import sys
import threading
import time

import pytest

from setup_ready.core_jobs import Busy, JobRunner


def _runner():
    events = []
    lock = threading.Lock()

    def emit(event, data):
        with lock:
            events.append((event, data))

    return JobRunner(emit), events


def test_streams_a_real_child_process_and_reports_its_exit_code():
    r, events = _runner()
    job = r.start_argv("probe", [sys.executable, "-c", "print('one'); print('two'); raise SystemExit(3)"],
                       title="probe")
    r.wait(job.id, 30)
    assert job.state == "failed" and job.rc == 3
    assert job.lines[0].startswith("$ ") and job.lines[1:] == ["one", "two"]
    kinds = [e for e, _ in events]
    assert kinds[0] == "job.start" and kinds[-1] == "job.done"
    assert [d["text"] for e, d in events if e == "job.line"][1:] == ["one", "two"]


def test_a_missing_executable_fails_without_raising():
    r, _ = _runner()
    job = r.start_argv("x", ["definitely-not-a-real-command-xyz"], title="x")
    r.wait(job.id, 30)
    assert job.state == "failed" and job.rc == 1 and job.lines[-1].startswith("error:")


def test_exclusive_jobs_are_single_flight_but_light_jobs_run_beside_them():
    r, _ = _runner()
    gate = threading.Event()
    first = r.start_call("slow", lambda job, line: gate.wait(10), title="slow")
    assert r.busy()
    with pytest.raises(Busy):
        r.start_call("other", lambda job, line: None, title="other")
    light = r.start_call("lookup", lambda job, line: 42, title="lookup", exclusive=False)
    r.wait(light.id, 10)
    assert light.result == 42 and light.state == "done"
    gate.set()
    r.wait(first.id, 10)
    assert not r.busy()


def test_on_done_chains_the_next_exclusive_step_without_a_gap():
    r, _ = _runner()
    order = []

    def step2(job):
        order.append(("step2", r.busy()))

    def after_first(job):
        r.start_call("second", lambda j, line: order.append("running2"), title="second",
                     on_done=step2)

    r.start_call("first", lambda job, line: order.append("running1"), title="first",
                 on_done=after_first)
    assert r.wait_idle(10)
    assert order == ["running1", "running2", ("step2", True)] and not r.busy()


def test_cancel_kills_a_running_process_tree_and_skips_on_done():
    r, _ = _runner()
    called = []
    code = "import time\nprint('started', flush=True)\ntime.sleep(60)"
    job = r.start_argv("sleep", [sys.executable, "-c", code], title="sleep",
                       on_done=lambda j: called.append("done"),
                       on_finally=lambda j: called.append("finally"))
    deadline = time.time() + 20
    while "started" not in job.lines and time.time() < deadline:
        time.sleep(0.05)
    t0 = time.time()
    assert r.cancel()
    r.wait(job.id, 30)
    assert job.state == "cancelled" and time.time() - t0 < 20
    assert called == ["finally"] and not r.busy()
    assert not r.cancel(job.id)                          # already finished


def test_errors_in_work_and_callbacks_are_contained():
    r, _events = _runner()

    def boom(job, line):
        raise ValueError("bad")

    job = r.start_call("boom", boom, title="boom")
    r.wait(job.id, 10)
    assert job.state == "failed" and job.error == "ValueError: bad" and job.rc == 1

    def bad_done(j):
        raise RuntimeError("callback")

    job2 = r.start_call("ok", lambda j, line: 1, title="ok", on_done=bad_done)
    r.wait(job2.id, 10)
    assert job2.state == "failed" and "callback" in job2.error and not r.busy()


def test_a_failing_ui_callback_never_kills_the_job():
    def emit(event, data):
        raise RuntimeError("ui gone")

    r = JobRunner(emit)
    job = r.start_call("x", lambda j, line: line("hello"), title="x")
    r.wait(job.id, 10)
    assert job.state == "done" and job.lines == ["hello"]


def test_the_runner_seam_replaces_the_subprocess_and_old_jobs_are_pruned():
    r, _ = _runner()

    def fake(cmd, line):
        line("fake " + cmd[0])
        return 0

    for i in range(60):
        r.wait(r.start_argv("k", [f"c{i}"], title="t", runner=fake).id, 10)
    assert len(r.jobs()) <= 51
    last = r.jobs()[-1]
    assert last["state"] == "done" and r.get(last["id"]).text == "fake c59"
    r.shutdown()


def test_on_done_sees_all_output_and_a_finished_log_keeps_the_tail():
    r = JobRunner(lambda *_: None, max_lines=3)
    seen = []
    job = r.start_argv("search", ["x"], title="t", runner=lambda argv, emit: [
        emit(str(i)) for i in range(10)] and 0, on_done=lambda j: seen.append(j.text))
    r.wait(job.id, 10)
    assert seen == ["\n".join(str(i) for i in range(10))]   # the whole JSON, not its tail
    assert job.lines == ["7", "8", "9"]


def test_a_cancel_before_the_process_starts_still_stops_it(monkeypatch):
    r, _ = _runner()
    gate = threading.Event()
    real_popen = __import__("subprocess").Popen

    def slow_popen(*a, **k):                         # cancel lands between start and Popen
        gate.wait(5)
        return real_popen(*a, **k)

    monkeypatch.setattr("setup_ready.core_jobs.subprocess.Popen", slow_popen)
    loud = "import sys\nwhile True: sys.stdout.write('x' * 1000 + '\\n')"
    job = r.start_argv("noisy", [sys.executable, "-c", loud], title="noisy")
    assert r.cancel(job.id) is True
    gate.set()
    r.wait(job.id, 20)
    assert job.state == "cancelled" and not r.busy()
