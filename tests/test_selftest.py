"""Tests for the functional self-test catalogue (pure)."""
import sys

from setup_ready import selftest
from setup_ready.health import Check, HealthReport, Status


def test_available_tests_target_the_given_interpreter():
    rep = HealthReport()
    rep.add(Check("webcam", "devices", Status.OK, "camera ok"))
    tests = selftest.available_tests(rep, python_exe="/real/py")
    assert tests and all(t.argv[0] == "/real/py" for t in tests)   # never sys.executable


def test_available_tests_skip_when_frozen_with_no_target(monkeypatch):
    # A frozen binary's sys.executable is the app; a self-test against it would relaunch the GUI.
    # With no real interpreter, the interpreter-workload tests are skipped (autolabel stands alone).
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    rep = HealthReport()
    rep.add(Check("webcam", "devices", Status.OK, "camera ok"))
    rep.add(Check("autolabel_env", "system", Status.OK, "ready",
                  extra=r"C:\envs\label\python.exe"))
    tests = selftest.available_tests(rep)                 # defaults to the frozen app -> None target
    ids = {t.id for t in tests}
    assert "cpu" not in ids and "accelerator" not in ids and "gpu" not in ids and "camera" not in ids
    assert "autolabel" in ids                             # targets the env's own python (ae.extra)
    assert all(t.argv[0] != sys.executable for t in tests)


def _rep(*checks):
    r = HealthReport()
    for c in checks:
        r.add(c)
    return r


def test_parse_result_ok_fail_none():
    assert selftest.parse_result("noise\nSRTEST:OK|4.2 TFLOPS\n") == (True, "4.2 TFLOPS")
    assert selftest.parse_result("SRTEST:FAIL|cuda error") == (False, "cuda error")
    assert selftest.parse_result("crashed with no marker") == (None, "")


def test_builders_target_and_id():
    assert selftest.gpu_test("PY").argv[:2] == ["PY", "-c"] and selftest.gpu_test("PY").id == "gpu"
    assert selftest.cpu_test("PY").id == "cpu"
    assert selftest.camera_test("PY").id == "camera"
    at = selftest.autolabel_test("ENVPY")
    assert at.id == "autolabel" and at.argv[0] == "ENVPY"


def test_available_gpu_only_with_cuda_build():
    cuda = _rep(Check("torch_build", "gpu/torch", Status.OK, "torch 2.5 (CUDA 12.4) on RTX"))
    ids = [t.id for t in selftest.available_tests(cuda, python_exe="PY")]
    assert "gpu" in ids and "cpu" in ids

    cpu = _rep(Check("torch_build", "gpu/torch", Status.OK, "torch 2.5 CPU build (no GPU present)"))
    assert "gpu" not in [t.id for t in selftest.available_tests(cpu)]


def test_accelerator_test_always_offered():
    assert selftest.accelerator_test("PY").id == "accelerator"
    assert selftest.accelerator_test("PY").argv[0] == "PY"
    # the GPU/NPU test is always shown - even without onnxruntime, so the user sees it exists;
    # running it then reports "install ONNX Runtime" rather than the test being hidden.
    ready = _rep(Check("accelerators", "gpu/torch", Status.OK,
                       "ONNX Runtime accelerators: DmlExecutionProvider"))
    absent = _rep(Check("accelerators", "gpu/torch", Status.INFO, "onnxruntime not installed"))
    assert "accelerator" in [t.id for t in selftest.available_tests(ready)]
    assert "accelerator" in [t.id for t in selftest.available_tests(absent)]
    assert "accelerator" in [t.id for t in selftest.available_tests(_rep())]   # no check either


def test_available_camera_gated_on_webcam():
    ok = _rep(Check("webcam", "devices", Status.OK, "camera 0 available"))
    assert "camera" in [t.id for t in selftest.available_tests(ok)]
    bad = _rep(Check("webcam", "devices", Status.FAIL, "no camera"))
    assert "camera" not in [t.id for t in selftest.available_tests(bad)]


def test_available_autolabel_uses_env_python_from_extra():
    ready = _rep(Check("autolabel_env", "system", Status.OK, "ready", extra="/env/py"))
    at = next(t for t in selftest.available_tests(ready) if t.id == "autolabel")
    assert at.argv[0] == "/env/py"
    # no env python -> no autolabel test
    noextra = _rep(Check("autolabel_env", "system", Status.OK, "ready"))
    assert "autolabel" not in [t.id for t in selftest.available_tests(noextra)]


def test_cpu_test_always_offered():
    assert "cpu" in [t.id for t in selftest.available_tests(_rep())]
