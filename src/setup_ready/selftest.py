"""Functional self-tests for the doctor: run the REAL workload in the right interpreter and
report pass/fail + metrics, rather than only checking that a package is present.

Each test is a small ``python -c`` script that prints a single marker line
``KLTEST:OK|<detail>`` or ``KLTEST:FAIL|<detail>``; :func:`parse_result` extracts it. The
builders and :func:`available_tests` are pure (no subprocess here) so they are unit-testable;
the GUI runs the ``argv`` off the UI thread and parses the marker.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

from . import project, winproc
from .health import Check, Status

OK_MARKER = "KLTEST:OK|"
FAIL_MARKER = "KLTEST:FAIL|"

# ONNX Runtime execution providers that are NOT a local GPU/NPU accelerator.
NON_ACCEL_EPS = ("CPUExecutionProvider", "AzureExecutionProvider")

# A tiny 256x256 MatMul ONNX model (opset 13), base64-encoded so the accelerator test needs only
# onnxruntime at run time (not the onnx package). Regenerate with onnx.helper if the op changes.
ONNX_MATMUL_B64 = (
    "CAg6ZAoRCgFBCgFCEgFZIgZNYXRNdWwSCmFjY2VsX3Rlc3RaFQoBQRIQCg4IARIKCgMIgAIKAwiAAlo"
    "VCgFCEhAKDggBEgoKAwiAAgoDCIACYhUKAVkSEAoOCAESCgoDCIACCgMIgAJCBAoAEA0=")


@dataclass
class SelfTest:
    id: str
    label_key: str
    argv: list


# --- test scripts (run in a target interpreter via `python -c`) ------------- #

GPU_SCRIPT = r'''
import sys, time
try:
    import torch
    if not torch.cuda.is_available():
        print("KLTEST:FAIL|torch is installed but CUDA is not available"); sys.exit(0)
    dev = torch.device("cuda"); n = 4096
    a = torch.randn(n, n, device=dev); b = torch.randn(n, n, device=dev)
    torch.matmul(a, b); torch.cuda.synchronize()          # warm up
    iters = 20; t0 = time.perf_counter()
    for _ in range(iters):
        c = torch.matmul(a, b)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    tflops = (2.0 * n ** 3) / dt / 1e12
    print("KLTEST:OK|%s: %.1f TFLOPS, %.1f ms/iter (%dx%d fp32 matmul x%d)"
          % (torch.cuda.get_device_name(0), tflops, dt * 1e3, n, n, iters))
except Exception as e:
    print("KLTEST:FAIL|%s: %s" % (type(e).__name__, e))
'''

CPU_SCRIPT = r'''
import sys, time
try:
    import numpy as np
    n = 1024; a = np.random.rand(n, n); b = np.random.rand(n, n)
    t0 = time.perf_counter(); c = a @ b; dt = time.perf_counter() - t0
    extra = ""
    try:
        import torch
        t = torch.randn(512, 512); float((t @ t).sum()); extra = " ; torch CPU ok"
    except Exception:
        pass
    print("KLTEST:OK|numpy %s: %dx%d matmul %.0f ms%s" % (np.__version__, n, n, dt * 1e3, extra))
except Exception as e:
    print("KLTEST:FAIL|%s: %s" % (type(e).__name__, e))
'''

CAMERA_SCRIPT = r'''
import sys, time
try:
    import cv2
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("KLTEST:FAIL|could not open camera 0"); sys.exit(0)
    got = 0; t0 = time.perf_counter()
    for _ in range(30):
        ok, frame = cap.read()
        if ok and frame is not None:
            got += 1
    dt = time.perf_counter() - t0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if got == 0:
        print("KLTEST:FAIL|camera opened but returned no frames")
    else:
        print("KLTEST:OK|captured %d/30 frames at %dx%d (~%.1f fps)"
              % (got, w, h, got / dt if dt else 0.0))
except Exception as e:
    print("KLTEST:FAIL|%s: %s" % (type(e).__name__, e))
'''

# Mirrors the project's ACTUAL autolabel pipeline (video.extract_pose_mediapipe uses the MediaPipe
# Tasks PoseLandmarker), so a PASS means the pose front-end this project runs actually works in
# that env. The .task model is fetched to project.MODEL_CACHE_DIR once (same as the pipeline).
AUTOLABEL_SCRIPT = r'''
import sys, os, time
try:
    import numpy as np, mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
except Exception as e:
    print("KLTEST:FAIL|mediapipe Tasks API not available: %s" % e); sys.exit(0)
URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/"
       "float16/latest/pose_landmarker_lite.task")
cache = os.path.expanduser(__MODEL_CACHE_DIR__)
model = os.path.join(cache, "pose_landmarker_lite.task")
if not (os.path.isfile(model) and os.path.getsize(model) > 0):
    try:
        import urllib.request
        os.makedirs(cache, exist_ok=True)
        urllib.request.urlretrieve(URL, model + ".part"); os.replace(model + ".part", model)
    except Exception as e:
        print("KLTEST:FAIL|could not fetch the pose model (offline?): %s" % e); sys.exit(0)
try:
    ver = getattr(mp, "__version__", "?")
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.IMAGE, num_poses=1)
    lm = vision.PoseLandmarker.create_from_options(opts)
    img = mp.Image(image_format=mp.ImageFormat.SRGB,
                   data=(np.random.rand(256, 256, 3) * 255).astype("uint8"))
    t0 = time.perf_counter(); res = lm.detect(img); dt = time.perf_counter() - t0
    lm.close()
    n = len(res.pose_landmarks) if getattr(res, "pose_landmarks", None) else 0
    print("KLTEST:OK|mediapipe %s Tasks PoseLandmarker ran on a 256x256 frame in %.0f ms "
          "(poses in random noise: %d)" % (ver, dt * 1e3, n))
except Exception as e:
    print("KLTEST:FAIL|%s: %s" % (type(e).__name__, e))
'''.replace("__MODEL_CACHE_DIR__", repr(project.MODEL_CACHE_DIR))


# Enumerate ONNX Runtime execution providers and actually RUN a matmul on each GPU/NPU one, so
# it works for whatever accelerator is present (DirectML=any DX12 GPU/NPU, OpenVINO=Intel,
# QNN=Qualcomm, CUDA=NVIDIA) - vendor-agnostic, auto-detected.
ACCEL_SCRIPT = r'''
import sys, time, base64
NON_ACCEL = ("CPUExecutionProvider", "AzureExecutionProvider")
try:
    import onnxruntime as ort
except ImportError:
    print("KLTEST:FAIL|onnxruntime not installed - click 'Install ONNX Runtime (GPU/NPU)' in the "
          "GPU/Torch checks above (installs onnxruntime-directml), then re-run"); sys.exit(0)
try:
    import numpy as np
    accel = [p for p in ort.get_available_providers() if p not in NON_ACCEL]
    if not accel:
        print("KLTEST:FAIL|onnxruntime has no GPU/NPU execution provider (CPU only) - install "
              "onnxruntime-directml / -openvino / -qnn for your accelerator"); sys.exit(0)
    model = base64.b64decode("__MODEL_B64__")
    a = np.random.rand(256, 256).astype("float32"); b = np.random.rand(256, 256).astype("float32")
    parts, good = [], False
    for ep in accel:
        short = ep.replace("ExecutionProvider", "")
        try:
            sess = ort.InferenceSession(model, providers=[ep, "CPUExecutionProvider"])
            used = sess.get_providers()[0]
            sess.run(["Y"], {"A": a, "B": b})                 # warm up
            t0 = time.perf_counter()
            for _ in range(50):
                sess.run(["Y"], {"A": a, "B": b})
            dt = (time.perf_counter() - t0) / 50
            if used == ep:
                good = True; parts.append("%s OK %.2f ms" % (short, dt * 1e3))
            else:
                parts.append("%s fell back to %s" % (short, used.replace("ExecutionProvider", "")))
        except Exception as e:
            parts.append("%s FAIL(%s)" % (short, type(e).__name__))
    print("KLTEST:%s|%s" % ("OK" if good else "FAIL", " ; ".join(parts)))
except Exception as e:
    print("KLTEST:FAIL|%s: %s" % (type(e).__name__, e))
'''.replace("__MODEL_B64__", ONNX_MATMUL_B64)


# --- builders --------------------------------------------------------------- #

def gpu_test(python_exe):
    return SelfTest("gpu", "test.gpu", winproc.python_c(python_exe, GPU_SCRIPT))


def cpu_test(python_exe):
    return SelfTest("cpu", "test.cpu", winproc.python_c(python_exe, CPU_SCRIPT))


def camera_test(python_exe):
    return SelfTest("camera", "test.camera", winproc.python_c(python_exe, CAMERA_SCRIPT))


def autolabel_test(env_python):
    return SelfTest("autolabel", "test.autolabel", winproc.python_c(env_python, AUTOLABEL_SCRIPT))


def accelerator_test(python_exe):
    return SelfTest("accelerator", "test.accelerator", winproc.python_c(python_exe, ACCEL_SCRIPT))


def parse_result(text):
    """(ok, detail): ok is True/False from the KLTEST marker, or None if no marker was printed
    (the script crashed before reporting - treated as an unknown/failed run by the caller)."""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(OK_MARKER):
            return True, line[len(OK_MARKER):]
        if line.startswith(FAIL_MARKER):
            return False, line[len(FAIL_MARKER):]
    return None, ""


def available_tests(report, python_exe=None):
    """Select the self-tests worth offering for this report, in display order."""
    py = python_exe or sys.executable
    if getattr(sys, "frozen", False) and py == sys.executable:
        py = None            # the frozen app is not a Python: never run a self-test against it
    by_name: dict[str, Check] = {}
    for c in report.checks:
        by_name.setdefault(c.name, c)
    out = []

    # The gpu/accelerator/cpu/camera workloads run a script in the TARGET interpreter, so they need
    # a real one (py). Skip them when there is none (frozen app, no interpreter picked); the autolabel
    # test targets the dedicated env's own python (ae.extra), so it stands alone.
    if py is not None:
        tb = by_name.get("torch_build")
        if tb is not None and tb.status is Status.OK and "CUDA" in tb.detail:
            out.append(gpu_test(py))                   # a real CUDA build -> load-test it

        # always offer the GPU/NPU test (ONNX Runtime, any vendor); if onnxruntime / an accelerator
        # EP is missing, running it reports that clearly rather than the test being hidden.
        out.append(accelerator_test(py))
        out.append(cpu_test(py))                       # always: does the stack compute at all

        wc = by_name.get("webcam")
        if wc is not None and wc.status is not Status.FAIL:
            out.append(camera_test(py))                # opencv usable -> try a real capture

    ae = by_name.get("autolabel_env")
    if ae is not None and ae.status is Status.OK and ae.extra:
        out.append(autolabel_test(ae.extra))           # ae.extra carries the env's python path

    return out
