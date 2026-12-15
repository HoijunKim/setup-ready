"""setup-ready: environment provisioner / GPU doctor.

Detects the host (OS, architecture, NVIDIA GPU, driver, existing torch),
plans the *minimal correct* action to get a working PyTorch build, and can
provision it - choosing the right CUDA wheel for the machine instead of
installing a system-wide CUDA toolkit.

Design (production-grade, least privilege):

  detect -> plan -> consent / elevate-only-if-needed -> install wheel -> verify -> report

Key facts this module is built on (verified against pytorch.org / NVIDIA docs):
  * PyTorch CUDA wheels bundle their own CUDA runtime + cuDNN, so the only host
    requirement for GPU PyTorch is a sufficiently new NVIDIA *driver*. A
    system CUDA toolkit is NOT needed (only for compiling custom extensions).
  * ``nvidia-smi`` reports, in its header, the MAXIMUM CUDA version the driver
    supports - the ceiling for wheel selection, not an installed toolkit.
  * Auto-replacing GPU drivers is dangerous (forced reboot, wrong branch,
    black screen). This module detects and instructs; it never swaps a driver
    silently and only elevates when the user explicitly opts in.

This module is intentionally stdlib-only so it runs in a bare environment
*before* torch/numpy are installed. ``torch`` is imported lazily.

CLI:
    python -m setup_ready.doctor                 # detect + plan + report (safe, no changes)
    python -m setup_ready.doctor --json          # machine-readable report
    python -m setup_ready.doctor --install --yes # install the recommended torch wheel
    python -m setup_ready.doctor --use-ltt       # install via light-the-torch (auto-detect)
    python -m setup_ready.doctor --verify        # verify an existing torch GPU install
    python -m setup_ready.doctor --system-cuda --elevate   # opt-in system CUDA toolkit (admin)
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

from . import envprobe, health, profiles, winproc

WHL_BASE = "https://download.pytorch.org/whl/"
CPU_INDEX_URL = WHL_BASE + "cpu"
DEFAULT_PACKAGES = ["torch"]

# (wheel tag, bundled CUDA version) ascending by CUDA version. A given torch
# release only publishes a subset of these (currently cu126/cu128/cu130); the
# index still serves older tags for older torch versions, and pip resolves the
# right torch version for the channel. For the auto path we recommend
# light-the-torch, which encodes the live driver->wheel mapping.
KNOWN_CUDA_WHEELS = [
    ("cu118", (11, 8)),
    ("cu121", (12, 1)),
    ("cu124", (12, 4)),
    ("cu126", (12, 6)),
    ("cu128", (12, 8)),
    ("cu130", (13, 0)),
]


# --------------------------------------------------------------------------- #
# Pure parsing / selection helpers (no subprocess, no hardware - unit tested). #
# --------------------------------------------------------------------------- #

def version_tuple(text: str) -> tuple[int, int] | None:
    """Parse '12.8' / '12' / '550.54.14' into a (major, minor) tuple."""
    if not text:
        return None
    m = re.search(r"(\d+)(?:\.(\d+))?", text)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2) or 0))


def parse_nvidia_smi_header(text: str) -> dict:
    """Extract driver version and the driver's max-supported CUDA from the
    plain ``nvidia-smi`` header."""
    driver = re.search(r"Driver Version:\s*([\d.]+)", text or "")
    cuda = re.search(r"CUDA Version:\s*([\d.]+)", text or "")
    return {
        "driver_version": driver.group(1) if driver else None,
        "cuda_max": cuda.group(1) if cuda else None,
    }


def parse_nvidia_smi_csv(text: str) -> list[dict]:
    """Parse ``nvidia-smi --query-gpu=name,driver_version,memory.total
    --format=csv,noheader`` output into a list of GPU dicts."""
    gpus = []
    for line in (text or "").strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        gpu = {"name": parts[0] if parts else None}
        if len(parts) > 1:
            gpu["driver_version"] = parts[1]
        if len(parts) > 2:
            gpu["memory_total"] = parts[2]
        gpus.append(gpu)
    return gpus


def parse_os_release(text: str) -> dict:
    """Parse /etc/os-release (KEY=VALUE lines, values optionally quoted)."""
    out = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        out[key.strip()] = val.strip().strip('"').strip("'")
    return out


def distro_family(os_release: dict) -> str | None:
    """Map an os-release dict to a package-manager family."""
    ids = []
    if os_release.get("ID"):
        ids.append(os_release["ID"].lower())
    ids += [x.lower() for x in (os_release.get("ID_LIKE", "") or "").split()]
    for i in ids:
        if i in ("debian", "ubuntu", "linuxmint", "pop"):
            return "apt"
        if i in ("fedora", "rhel", "centos", "rocky", "almalinux"):
            return "dnf"
        if i in ("arch", "manjaro", "endeavouros"):
            return "pacman"
    return None


def select_wheel(system: str, machine: str, has_gpu: bool,
                 driver_cuda_max: str | None) -> dict:
    """Choose the PyTorch compute backend for this machine.

    Returns {channel, index_url, reason}. ``index_url=None`` means a plain
    ``pip install torch`` (macOS: CPU + MPS from PyPI).
    """
    system = (system or "").lower()
    machine = (machine or "").lower()

    if system == "darwin":
        if machine in ("arm64", "aarch64"):
            return {"channel": "mps", "index_url": None,
                    "reason": "macOS on Apple Silicon: CPU + Metal (MPS) backend "
                              "from the default PyPI build (no CUDA on macOS)."}
        return {"channel": "cpu", "index_url": None,
                "reason": "macOS on Intel: CPU-only (no CUDA on macOS)."}

    if not has_gpu:
        return {"channel": "cpu", "index_url": CPU_INDEX_URL,
                "reason": "no NVIDIA GPU/driver detected - CPU build."}
    if not driver_cuda_max:
        return {"channel": "cpu", "index_url": CPU_INDEX_URL,
                "reason": "NVIDIA GPU present but its CUDA version is unknown (old driver / "
                          "nvidia-smi header) - CPU build; update the driver for a CUDA wheel."}

    ceiling = version_tuple(driver_cuda_max)
    if ceiling is None:
        return {"channel": "cpu", "index_url": CPU_INDEX_URL,
                "reason": f"could not parse driver CUDA ceiling '{driver_cuda_max}' - CPU build."}

    best = None
    for tag, ver in KNOWN_CUDA_WHEELS:  # ascending
        if ver <= ceiling:
            best = (tag, ver)
    if best is None:
        return {"channel": "cpu", "index_url": CPU_INDEX_URL,
                "reason": f"driver supports only CUDA {driver_cuda_max}, older than the "
                          f"oldest supported wheel - CPU build."}

    tag, ver = best
    return {"channel": tag, "index_url": WHL_BASE + tag,
            "reason": f"driver supports up to CUDA {driver_cuda_max}; highest "
                      f"compatible PyTorch wheel = {tag} (CUDA {ver[0]}.{ver[1]})."}


def pip_install_command(channel_index_url: str | None, packages: list[str],
                        python_exe: str | None = None) -> list[str]:
    """Build the pip command to install the chosen torch build (no admin)."""
    py = python_exe or sys.executable
    cmd = [py, "-m", "pip", "install", "--upgrade", *packages]
    if channel_index_url:
        cmd += ["--index-url", channel_index_url]
    return cmd


def ltt_install_commands(packages: list[str], python_exe: str | None = None) -> list[list[str]]:
    """Build the light-the-torch install sequence (auto-detect driver -> wheel)."""
    py = python_exe or sys.executable
    return [
        [py, "-m", "pip", "install", "--upgrade", "light-the-torch"],
        [py, "-m", "light_the_torch", "install", *packages],
    ]


def nvidia_arch(machine: str | None) -> str:
    """Map a platform.machine() value to NVIDIA's repo arch token."""
    m = (machine or "").lower()
    if m in ("aarch64", "arm64"):
        return "sbsa"
    return "x86_64"


def nvidia_distro_tag(os_release_id: str | None, version_id: str | None) -> str | None:
    """Build NVIDIA's CUDA-repo distro path token (e.g. ubuntu2404, rhel9).

    Returns None when the distro/version is unknown, so callers can fall back
    to a manual, copy-paste command instead of running a malformed URL.
    """
    if not os_release_id or not version_id:
        return None
    i = os_release_id.lower()
    v = version_id.strip()
    if i == "ubuntu":
        return "ubuntu" + v.replace(".", "")          # 24.04 -> ubuntu2404
    if i == "debian":
        return "debian" + v.split(".")[0]             # 12 -> debian12
    if i == "fedora":
        return "fedora" + v.split(".")[0]
    if i in ("rhel", "centos", "rocky", "almalinux"):
        return "rhel" + v.split(".")[0]               # NVIDIA uses rhelN for these
    return None


def system_cuda_commands(family: str | None, system: str,
                         distro_tag: str | None = None, arch: str | None = None) -> list[dict]:
    """Per-OS *system* CUDA toolkit install commands (the discouraged path).

    Returns a list of {command, rationale, needs_admin}. Empty if unsupported.
    These are surfaced for explicit opt-in only; PyTorch does not need them.
    On Linux the ``$DISTRO``/``$ARCH`` placeholders are substituted from the
    detected distro/arch when known; if the distro is unknown the placeholders
    are left in (the caller runs such a command only as a manual instruction).
    """
    system = (system or "").lower()
    arch = arch or "x86_64"
    cmds: list[dict] = []
    if system == "windows":
        cmds = [{
            "command": 'winget install -e --id Nvidia.CUDA --silent --override "-s -n"',
            "rationale": "CUDA toolkit via winget, silent, no auto-reboot.",
            "needs_admin": True,
        }]
    elif system == "linux":
        if family == "apt":
            cmds = [{
                "command": ("wget https://developer.download.nvidia.com/compute/cuda/repos/"
                            "$DISTRO/$ARCH/cuda-keyring_1.1-1_all.deb && "
                            "sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update && "
                            "sudo apt-get install -y cuda-toolkit"),
                "rationale": "CUDA toolkit via the NVIDIA apt repo.",
                "needs_admin": True,
            }]
        elif family == "dnf":
            cmds = [{
                "command": ("sudo dnf config-manager --add-repo https://developer.download."
                            "nvidia.com/compute/cuda/repos/$DISTRO/$ARCH/cuda-$DISTRO.repo && "
                            "sudo dnf clean all && sudo dnf install -y cuda-toolkit"),
                "rationale": "CUDA toolkit via the NVIDIA dnf repo.",
                "needs_admin": True,
            }]
        elif family == "pacman":
            cmds = [{
                "command": "sudo pacman -S --needed cuda cudnn",
                "rationale": "CUDA toolkit + cuDNN from the Arch repos.",
                "needs_admin": True,
            }]
    for c in cmds:
        cmd = c["command"].replace("$ARCH", arch)
        if distro_tag:
            cmd = cmd.replace("$DISTRO", distro_tag)
        c["command"] = cmd
    return cmds


def driver_install_hint(family: str | None, system: str) -> dict:
    """The official driver-install command for detect-and-instruct (never auto)."""
    system = (system or "").lower()
    if system == "windows":
        return {"command": "Download the Game Ready / Studio driver from nvidia.com, or: "
                           "winget install -e --id Nvidia.GeForceGameReadyDriver",
                "warning": "Community winget manifest; wrong for datacenter/Optimus/vGPU GPUs. "
                           "Prefer nvidia.com for your exact GPU. A reboot is required."}
    if system == "linux":
        if family == "apt":
            return {"command": "sudo ubuntu-drivers install   # or: sudo apt-get install -y nvidia-open",
                    "warning": "Prefer ubuntu-drivers under Secure Boot (auto-signs the module). "
                               "Reboot required; can break X/Wayland if mismatched."}
        if family == "dnf":
            return {"command": ("sudo dnf install -y nvidia-open   "
                                "# or: sudo dnf module install nvidia-driver:latest-dkms"),
                    "warning": "open modules require Turing+; Maxwell/Pascal/Volta need the "
                               "proprietary branch. Reboot required."}
        if family == "pacman":
            return {"command": "sudo pacman -S nvidia   # or nvidia-open / nvidia-dkms",
                    "warning": "Match the driver to your kernel; reboot required."}
    return {"command": "Install the latest NVIDIA driver from nvidia.com for your GPU.",
            "warning": "A reboot is required after a driver install."}


# --------------------------------------------------------------------------- #
# Impure detection (subprocess / platform / privilege).                       #
# --------------------------------------------------------------------------- #

def is_admin() -> bool:
    """True if the current process is elevated (Windows) or root (POSIX)."""
    if sys.platform == "win32":
        try:
            import ctypes
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:
            return False
    try:
        return hasattr(os, "geteuid") and os.geteuid() == 0
    except Exception:
        return False


def find_nvidia_smi() -> str | None:
    """Locate nvidia-smi on PATH or in known Windows fallback locations."""
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if os.name == "nt":
        candidates = [
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        for g in glob.glob(r"C:\Windows\System32\DriverStore\FileRepository\nvdm*\nvidia-smi.exe"):
            return g
    return None


def _run(cmd: list[str], timeout: int = 30) -> tuple[int, str, str]:
    try:
        # child_env() keeps a frozen binary's bundled libs off nvidia-smi's loader path.
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           env=winproc.child_env(), **winproc.no_window_kwargs())
        return p.returncode, p.stdout or "", p.stderr or ""
    except (OSError, subprocess.SubprocessError) as e:
        return 127, "", str(e)


def detect_gpu() -> dict:
    """Detect NVIDIA GPU presence, driver version and the driver's max CUDA."""
    smi = find_nvidia_smi()
    info: dict[str, Any] = {"has_gpu": False, "nvidia_smi": smi, "driver_version": None,
            "cuda_max": None, "gpus": []}
    if not smi:
        return info
    rc, out, _ = _run([smi])
    if rc == 0 and out:
        header = parse_nvidia_smi_header(out)
        info.update(driver_version=header["driver_version"], cuda_max=header["cuda_max"])
    rc2, out2, _ = _run([smi, "--query-gpu=name,driver_version,memory.total",
                         "--format=csv,noheader"])
    if rc2 == 0:
        info["gpus"] = parse_nvidia_smi_csv(out2)
    info["has_gpu"] = bool(info["gpus"]) or rc == 0
    return info


def detect_os() -> dict:
    info = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "python_exe": sys.executable,
        "is_admin": is_admin(),
        "distro_family": None,
        "os_release_id": None,
        "os_release_version": None,
    }
    if info["system"] == "Linux":
        for path in ("/etc/os-release", "/usr/lib/os-release"):
            try:
                with open(path, encoding="utf-8") as fh:
                    osr = parse_os_release(fh.read())
                info["distro_family"] = distro_family(osr)
                info["os_release_id"] = osr.get("ID")
                info["os_release_version"] = osr.get("VERSION_ID")
                break
            except OSError:
                continue
    return info


def _torch_on_disk() -> bool:
    """True if torch is installed (present on disk), even if importing it fails.
    find_spec locates the package without executing its (possibly broken) __init__."""
    try:
        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


def detect_torch() -> dict:
    """Lazily import torch and report its build / CUDA status."""
    if not _torch_on_disk():
        return {"installed": False}
    try:
        import torch
    except Exception as e:  # present but broken: DLL-load ImportError, WinError 126, ABI...
        return {"installed": True, "import_error": str(e)}
    info = {
        "installed": True,
        "version": getattr(torch, "__version__", None),
        "version_cuda": getattr(getattr(torch, "version", None), "cuda", None),
        "cuda_available": False,
        "device_count": 0,
        "device_name": None,
        "mps_available": False,
    }
    try:
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["device_count"] = int(torch.cuda.device_count())
            info["device_name"] = torch.cuda.get_device_name(0)
    except Exception as e:  # pragma: no cover - driver/runtime edge
        info["cuda_error"] = str(e)
    try:
        info["mps_available"] = bool(torch.backends.mps.is_available())
    except Exception:
        pass
    return info


def detect() -> dict:
    """Full machine detection: OS, GPU/driver, existing torch, chosen wheel."""
    osi = detect_os()
    gpu = detect_gpu()
    torchi = detect_torch()
    wheel = select_wheel(osi["system"], osi["machine"], gpu["has_gpu"], gpu["cuda_max"])
    return {"os": osi, "gpu": gpu, "torch": torchi, "recommended": wheel}


# --------------------------------------------------------------------------- #
# Verification.                                                                #
# --------------------------------------------------------------------------- #

def verify_torch() -> dict:
    """Import torch and run a real GPU (or MPS) matmul to confirm the build."""
    if not _torch_on_disk():
        return {"ok": False, "installed": False,
                "message": "torch is not installed; run with --install first."}
    try:
        import torch
    except Exception as e:  # present but broken: DLL-load ImportError, WinError 126, ABI...
        return {"ok": False, "installed": True, "import_error": str(e),
                "message": f"torch is installed but fails to import: {e}"}

    out = {
        "installed": True,
        "version": getattr(torch, "__version__", None),
        "version_cuda": getattr(getattr(torch, "version", None), "cuda", None),
        "cuda_available": False,
        "mps_available": False,
        "ok": False,
    }
    try:
        out["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as e:
        out["cuda_error"] = str(e)
    try:
        out["mps_available"] = bool(torch.backends.mps.is_available())
    except Exception:
        pass

    device = None
    if out["cuda_available"]:
        if out["version_cuda"] is None:
            out["message"] = ("torch.cuda.is_available() is True but torch.version.cuda is "
                              "None - a CPU-only wheel is installed. Reinstall a CUDA wheel.")
            return out
        device = "cuda"
    elif out["mps_available"]:
        device = "mps"

    if device is None:
        out["ok"] = out["version_cuda"] is None  # a clean CPU build is "ok" if no GPU
        out["device"] = "cpu"
        out["message"] = "No GPU backend available; running on CPU."
        return out

    try:
        x = torch.randn(1024, 1024, device=device)
        y = (x @ x).sum()
        if device == "cuda":
            torch.cuda.synchronize()
            out["device_name"] = torch.cuda.get_device_name(0)
        out["device"] = device
        out["matmul_ok"] = True
        out["checksum"] = float(y)
        out["ok"] = True
        out["message"] = f"{device.upper()} matmul OK on {out.get('device_name', device)}."
    except Exception as e:
        out["matmul_ok"] = False
        out["error"] = str(e)
        out["message"] = f"{device.upper()} kernel launch failed: {e}"
    return out


# --------------------------------------------------------------------------- #
# Planning.                                                                    #
# --------------------------------------------------------------------------- #

@dataclass
class Action:
    step: str
    command: str               # human-readable display string
    needs_admin: bool = False
    rationale: str = ""
    danger: bool = False
    argv: list | None = None    # exact argv list for non-shell execution (preserves spaces)
    manual: bool = False        # print as an instruction; never auto-execute


@dataclass
class Plan:
    primary: list[Action] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def build_plan(state: dict, packages: list[str], use_ltt: bool = False,
               system_cuda: bool = False) -> Plan:
    """Turn detection state into an ordered, privilege-aware action plan."""
    plan = Plan()
    rec = state["recommended"]
    osi = state["os"]
    gpu = state["gpu"]
    torchi = state["torch"]

    # 1. The torch install action (never needs admin - user venv). Keep the
    #    exact argv list so execution preserves spaces in the interpreter path
    #    (e.g. C:\Program Files\Python\python.exe); the joined string is display
    #    only and is never re-split.
    if use_ltt:
        for cmd in ltt_install_commands(packages, osi["python_exe"]):
            plan.primary.append(Action(
                step="install-torch (light-the-torch)", command=winproc.cmd_text(cmd), argv=cmd,
                rationale="ltt auto-detects the driver and picks a compatible wheel."))
    else:
        cmd = pip_install_command(rec["index_url"], packages, osi["python_exe"])
        # A working CUDA torch already installed + a cpu recommendation (GPU present but
        # nvidia-smi reported no CUDA ceiling) means this install would DOWNGRADE the GPU
        # build to CPU. Mark it manual so --yes cannot silently break GPU training.
        downgrade = bool(rec["channel"] == "cpu" and torchi.get("installed")
                         and torchi.get("cuda_available") and torchi.get("version_cuda"))
        rationale = rec["reason"]
        if downgrade:
            rationale += ("  [manual: a working CUDA torch is already installed; this cpu "
                          "wheel would downgrade it - run only if you really want CPU]")
        plan.primary.append(Action(
            step=f"install-torch ({rec['channel']})", command=winproc.cmd_text(cmd), argv=cmd,
            rationale=rationale, manual=downgrade))

    # 2. Driver guidance (instruct, do not auto) when no usable GPU was found
    #    but we cannot rule one out.
    if not gpu["has_gpu"] and osi["system"] != "Darwin":
        hint = driver_install_hint(osi["distro_family"], osi["system"])
        plan.notes.append(
            "No NVIDIA driver detected. If this machine HAS an NVIDIA GPU, install the "
            f"driver first (admin, reboot): {hint['command']}  [{hint['warning']}]  "
            "Then re-run the doctor. Otherwise the CPU build above is correct.")

    # 3. Optional, opt-in only: system CUDA toolkit (discouraged). Substitute the
    #    NVIDIA repo distro/arch when known; if the distro is unknown the command
    #    still has a $DISTRO placeholder and is flagged manual (printed, never run).
    if system_cuda:
        tag = nvidia_distro_tag(osi.get("os_release_id"), osi.get("os_release_version"))
        arch = nvidia_arch(osi.get("machine"))
        for c in system_cuda_commands(osi["distro_family"], osi["system"], tag, arch):
            is_manual = "$" in c["command"]
            rationale = c["rationale"]
            if is_manual:
                rationale += " (distro unknown - edit $DISTRO/$ARCH and run manually)"
            plan.primary.append(Action(
                step="system-cuda-toolkit", command=c["command"],
                needs_admin=c["needs_admin"], rationale=rationale, danger=True,
                manual=is_manual))
        plan.notes.append(
            "system CUDA toolkit is NOT required for PyTorch (wheels bundle the runtime + "
            "cuDNN). Only install it to compile custom CUDA extensions.")

    # 4. Idempotency note.
    if torchi.get("installed") and torchi.get("cuda_available") and torchi.get("version_cuda"):
        plan.notes.append(
            f"torch {torchi['version']} (CUDA {torchi['version_cuda']}) is already installed "
            f"and CUDA is available on '{torchi.get('device_name')}'. Re-installing only if "
            "you want a different channel.")
    return plan


# --------------------------------------------------------------------------- #
# Provisioning (running the plan) + elevation.                                #
# --------------------------------------------------------------------------- #

def _elevate_argv(extra_args: list[str] | None = None) -> list[str]:
    """Args for the elevated relaunch of ``sys.executable``. A frozen binary IS the
    executable, so it re-runs itself with the same args; a normal interpreter must re-run
    as ``-m setup_ready.doctor`` (NOT ``sys.argv[0]``, the doctor.py path / console .exe,
    which would run the module as a bare script and crash on ``from . import health``)."""
    args = list(sys.argv[1:]) if is_frozen() else ["-m", "setup_ready.doctor", *sys.argv[1:]]
    if extra_args:
        args += extra_args
    return args


def elevate_relaunch(extra_args: list[str] | None = None) -> bool:
    """Relaunch this process elevated. Returns True if a relaunch was started
    (caller should exit). Windows: UAC via ShellExecuteW 'runas'. POSIX: this
    function does not sudo-relaunch the interpreter; privileged commands are
    sudo-prefixed at run time instead."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        # list2cmdline applies the MSVCRT quoting rules, so an argument with embedded quotes or a
        # trailing backslash (e.g. --python "C:\Py\") survives the round trip intact.
        params = subprocess.list2cmdline(_elevate_argv(extra_args))
        rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", sys.executable, params, None, 1)
        return int(rc) > 32  # >32 = UAC accepted; <=32 = denied/failed
    except Exception:
        return False


def _child_stdout():
    """A stdout target for child processes that keeps *our* stdout clean (so a JSON
    report stays parseable): stderr when it has a real file descriptor, else None
    (inherit) - because sys.stderr.fileno() raises in IDE/Jupyter/captured consoles."""
    try:
        sys.stderr.fileno()
        return sys.stderr
    except Exception:
        return None


def _confirm(prompt: str, stream=None) -> bool:
    """Ask a y/N question on ``stream`` (default: the current stdout). A closed or empty stdin
    (CI, cron, a subprocess) declines, so an unattended run never proceeds by accident."""
    print(prompt, end="", file=stream or sys.stdout, flush=True)
    try:
        return input().strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _maybe_elevate(actions: list[Action], elevated: bool, allow_elevate: bool,
                   dry_run: bool) -> None:
    """Windows: relaunch under UAC when a privileged action needs it and --elevate allows it.
    Exits this process when the elevated copy starts. Dry-run never prompts or relaunches."""
    if (elevated or not allow_elevate or dry_run or os.name != "nt"
            or not any(a.needs_admin for a in actions)):
        return
    if elevate_relaunch():
        print("Relaunching with administrator privileges (UAC). This window can be closed.")
        sys.exit(0)
    print("UAC elevation was denied; privileged steps will be skipped.", file=sys.stderr)


def _run_action(a: Action, assume_yes: bool, elevated: bool) -> dict:
    """Run one (non-dry-run) plan action and return its result entry."""
    entry: dict = {"step": a.step, "command": a.command, "needs_admin": a.needs_admin}

    # Manual (template / unresolved) actions are printed for the user to run.
    if a.manual:
        print(f"\n[manual] run this yourself in an elevated shell "
              f"(edit placeholders as noted):\n  {a.command}")
        entry["status"] = "manual"
        return entry

    if a.danger and not assume_yes:
        print(f"\n[DANGER] {a.step}: {a.rationale}\n  {a.command}")
        if not _confirm("  Proceed? [y/N] "):
            entry["status"] = "skipped"
            return entry

    run_cmd = a.command
    if a.needs_admin and not elevated:
        if os.name == "nt":                  # Windows without elevation: instruct, never run
            entry["status"] = "needs-admin (run in an elevated shell or pass --elevate)"
            return entry
        if not run_cmd.strip().startswith("sudo"):
            run_cmd = "sudo " + run_cmd
        entry["command"] = run_cmd

    print(f"\n$ {run_cmd}")
    # A non-admin action with an exact argv runs without a shell (spaces in the interpreter path
    # are preserved). Admin actions, and any action without an argv, are shell strings
    # (winget/apt chains with &&, the sudo prefix above).
    # Child stdout -> stderr so a JSON report on stdout stays parseable; child_env() keeps a
    # frozen binary's bundled libs out of the child's loader path.
    cmd: str | list[str] = run_cmd
    use_shell = a.needs_admin or a.argv is None
    if not use_shell and a.argv is not None:
        cmd = a.argv
    try:
        rc = subprocess.call(cmd, shell=use_shell,
                             stdout=_child_stdout(), env=winproc.child_env(),
                             **winproc.no_window_kwargs())
    except OSError as e:                     # missing executable / bad cwd: report, never crash
        print(f"error: {e}", file=sys.stderr)
        rc = 127
    entry["returncode"] = rc
    entry["status"] = "ok" if rc == 0 else "failed"
    return entry


def run_actions(actions: list[Action], assume_yes: bool, dry_run: bool,
                allow_elevate: bool) -> list[dict]:
    """Execute plan actions. Privileged actions are gated and sudo/UAC-aware."""
    elevated = is_admin()
    _maybe_elevate(actions, elevated, allow_elevate, dry_run)
    if dry_run:                              # dry-run NEVER prompts or executes
        return [{"step": a.step, "command": a.command, "needs_admin": a.needs_admin,
                 "status": "dry-run"} for a in actions]
    return [_run_action(a, assume_yes, elevated) for a in actions]


# --------------------------------------------------------------------------- #
# Reporting + CLI.                                                             #
# --------------------------------------------------------------------------- #

def render_report(state: dict, plan: Plan) -> str:
    osi, gpu, t, rec = state["os"], state["gpu"], state["torch"], state["recommended"]
    L = []
    L.append("=" * 64)
    L.append("setup-ready environment doctor")
    L.append("=" * 64)
    L.append(f"OS            : {osi['system']} {osi['release']} ({osi['machine']})")
    if osi["distro_family"]:
        L.append(f"distro        : {osi['os_release_id']} (pkg: {osi['distro_family']})")
    L.append(f"Python        : {osi['python']}  ({osi['python_exe']})")
    L.append(f"admin/root    : {osi['is_admin']}")
    L.append("-" * 64)
    if gpu["has_gpu"]:
        names = ", ".join(g.get("name", "?") for g in gpu["gpus"]) or "detected"
        L.append(f"NVIDIA GPU    : {names}")
        L.append(f"driver        : {gpu['driver_version']}  (max CUDA {gpu['cuda_max']})")
    else:
        L.append("NVIDIA GPU    : none detected")
    L.append("-" * 64)
    if t.get("installed"):
        cuda = t.get("version_cuda") or "CPU build"
        avail = "available" if t.get("cuda_available") else "NOT available"
        L.append(f"torch         : {t.get('version')}  (CUDA {cuda}; cuda {avail})")
        if t.get("device_name"):
            L.append(f"torch device  : {t['device_name']}")
        if t.get("mps_available"):
            L.append("torch MPS     : available")
    else:
        L.append("torch         : not installed")
    L.append("-" * 64)
    L.append(f"recommendation: {rec['channel']}")
    L.append(f"  {rec['reason']}")
    L.append("")
    L.append("PLAN")
    for i, a in enumerate(plan.primary, 1):
        tag = " [ADMIN]" if a.needs_admin else ""
        tag += " [DANGER]" if a.danger else ""
        L.append(f"  {i}. {a.step}{tag}")
        L.append(f"     $ {a.command}")
        if a.rationale:
            L.append(f"     - {a.rationale}")
    for n in plan.notes:
        L.append(f"  note: {n}")
    L.append("=" * 64)
    return "\n".join(L)


def interpreter_arg(value: str) -> str:
    """``--python`` as typed: a bare name is looked up on PATH, a path is made absolute (Windows
    cannot start a relative path written with forward slashes, such as .venv/Scripts/python)."""
    if os.path.dirname(value):
        return os.path.abspath(os.path.expanduser(value))
    return shutil.which(value) or value


def build_parser() -> argparse.ArgumentParser:
    from . import __version__
    p = argparse.ArgumentParser(
        prog="setup-ready",
        description="Full-system health check (default), plus a PyTorch "
                    "provisioner that picks the right CUDA wheel for this machine. "
                    "With no provisioning flag it runs the health check.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--json", action="store_true", help="emit a machine-readable JSON report")
    # --- health-check options (default action) --------------------------------
    p.add_argument("--probe", action="store_true",
                   help="actively open devices (webcam / --port serial) instead of just "
                        "enumerating them")
    p.add_argument("--fix", action="store_true",
                   help="pip-install the missing dependencies of the profile (opt-in)")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--profile", default=profiles.DEFAULT,
                       choices=[i for i in profiles.ids() if i != profiles.PROJECT.id],
                       help="check what one project needs (default: all = an overview of "
                            "every preset)")
    which.add_argument("--requirements", metavar="PATH", default=None,
                       help="check the requirements.txt / pyproject.toml of a project folder "
                            "(or that file) against the target interpreter")
    p.add_argument("--strict", action="store_true",
                   help="exit non-zero on warnings too, not just failures")
    p.add_argument("--only", nargs="+", metavar="CATEGORY",
                   choices=list(health.CATEGORIES),
                   help="limit the health check to these categories "
                        f"({', '.join(health.CATEGORIES)})")
    p.add_argument("--camera", type=int, default=0,
                   help="webcam index to open-probe (default 0)")
    p.add_argument("--port", default=None,
                   help="serial port to open-probe (e.g. COM3); never auto-picked")
    p.add_argument("--python", metavar="PATH", default=None, type=interpreter_arg,
                   help="Python interpreter to check the pipeline deps/torch against "
                        "(default: auto-detect; required target for the standalone binary)")
    p.add_argument("--gui", action="store_true",
                   help="open the desktop window (needs the [gui] extra: pywebview)")
    p.add_argument("--install", action="store_true", help="run the recommended torch install")
    p.add_argument("--use-ltt", action="store_true",
                   help="install via light-the-torch (auto-detect driver -> wheel)")
    p.add_argument("--backend", metavar="cuXXX|cpu",
                   help="override the chosen channel (e.g. cu128, cpu)")
    p.add_argument("--packages", nargs="+", default=DEFAULT_PACKAGES,
                   help="packages to install (default: torch)")
    p.add_argument("--verify", action="store_true",
                   help="verify an existing torch install with a real GPU matmul")
    p.add_argument("--system-cuda", action="store_true",
                   help="(opt-in, discouraged) also plan a system CUDA toolkit install")
    p.add_argument("--elevate", action="store_true",
                   help="auto-request admin/UAC for privileged steps (Windows)")
    p.add_argument("--yes", "-y", action="store_true", help="do not prompt for confirmation")
    p.add_argument("--dry-run", action="store_true", help="print commands without running them")
    return p


def torch_checks(state: dict) -> list:
    """Convert the torch/GPU ``detect()`` state into health.Check objects for the
    gpu/torch section of the unified report."""
    from .health import Check, Status
    gpu, t, rec, osi = state["gpu"], state["torch"], state["recommended"], state["os"]
    out: list = []
    if gpu["has_gpu"]:
        names = ", ".join(g.get("name", "?") for g in gpu["gpus"]) or "detected"
        out.append(Check("gpu_driver", "gpu/torch", Status.OK,
                         f"{names}; driver {gpu['driver_version']} (max CUDA {gpu['cuda_max']})"))
    else:
        out.append(Check("gpu_driver", "gpu/torch", Status.INFO,
                         "no NVIDIA GPU/driver detected (CPU build is fine)"))

    reco_cmd = winproc.cmd_text(pip_install_command(rec["index_url"], ["torch"], osi["python_exe"]))
    if t.get("import_error"):
        out.append(Check("torch_build", "gpu/torch", Status.WARN,
                         f"torch is installed but fails to import: {t['import_error']}",
                         hint=f"reinstall torch: {reco_cmd}  (or --install)",
                         hint_key="hint.torch_reinstall", hint_args={"cmd": reco_cmd}))
    elif t.get("installed"):
        if t.get("cuda_available") and t.get("version_cuda"):
            out.append(Check("torch_build", "gpu/torch", Status.OK,
                             f"torch {t.get('version')} (CUDA {t['version_cuda']}) on "
                             f"{t.get('device_name')}"))
        elif gpu["has_gpu"] and not t.get("cuda_available"):
            if t.get("version_cuda"):
                # a CUDA wheel IS installed, but the runtime is unavailable -> not a
                # reinstall problem (driver too old, CUDA init failure, or empty
                # CUDA_VISIBLE_DEVICES).
                out.append(Check("torch_build", "gpu/torch", Status.WARN,
                                 f"torch {t.get('version')} is a CUDA {t['version_cuda']} build "
                                 "but torch.cuda.is_available() is False despite an NVIDIA GPU",
                                 hint="update the GPU driver to match the wheel's CUDA runtime, "
                                      "check CUDA_VISIBLE_DEVICES, and run --verify (a reinstall "
                                      "will not fix a driver/runtime mismatch)",
                                 hint_key="hint.driver_update_runtime"))
            elif rec.get("channel") == "cpu" and gpu.get("cuda_max"):
                # driver reports a CUDA version, but it is older than the oldest available
                # wheel -> no CUDA wheel can be recommended (not an "unknown" case).
                out.append(Check("torch_build", "gpu/torch", Status.WARN,
                                 f"torch {t.get('version')} is a CPU-only build; the NVIDIA "
                                 f"driver's CUDA {gpu['cuda_max']} is older than the oldest "
                                 "available PyTorch wheel",
                                 hint="update the NVIDIA driver to a newer CUDA, then --install",
                                 hint_key="hint.driver_update_cuda"))
            elif rec.get("channel") == "cpu":
                # GPU present but its CUDA ceiling is unknown (old/failed nvidia-smi), so no
                # CUDA wheel can be recommended - a reinstall of the same CPU wheel won't help.
                out.append(Check("torch_build", "gpu/torch", Status.WARN,
                                 f"torch {t.get('version')} is a CPU-only build; an NVIDIA GPU is "
                                 "present but its CUDA version could not be determined",
                                 hint="update the NVIDIA driver (nvidia-smi reports no CUDA "
                                      "version), then re-run --install for a CUDA wheel",
                                 hint_key="hint.driver_update_none"))
            else:
                out.append(Check("torch_build", "gpu/torch", Status.WARN,
                                 f"torch {t.get('version')} is a CPU-only build but an NVIDIA GPU "
                                 "is present",
                                 hint=f"reinstall a CUDA wheel: {reco_cmd}  (or --install)",
                                 hint_key="hint.torch_reinstall_cuda",
                                 hint_args={"cmd": reco_cmd}))
        elif t.get("mps_available"):
            out.append(Check("torch_build", "gpu/torch", Status.OK,
                             f"torch {t.get('version')} with MPS (Apple Metal)"))
        else:
            out.append(Check("torch_build", "gpu/torch", Status.OK,
                             f"torch {t.get('version')} CPU build (no GPU present)"))
    else:
        out.append(Check("torch_build", "gpu/torch", Status.WARN, "torch not installed",
                         hint=f"install the recommended build: {reco_cmd}  (or --install)",
                         hint_key="hint.torch_install_reco", hint_args={"cmd": reco_cmd}))

    out.append(Check("torch_reco", "gpu/torch", Status.INFO,
                     f"recommended channel: {rec['channel']} - {rec['reason']}"))
    return out


def is_frozen() -> bool:
    """True when running as a PyInstaller-frozen binary (sys.executable is the binary,
    not a Python interpreter), so the dependency/torch checks must target an external
    interpreter rather than this process."""
    return bool(getattr(sys, "frozen", False))


def _install_python_hint() -> str:
    system = platform.system()
    if system == "Windows":
        return ("install Python from python.org, or: "
                "winget install -e --id Python.Python.3.13")
    if system == "Darwin":
        return "install Python (brew install python@3.13, or python.org)"
    return "install Python 3.10+ (your distro's python3 package, or python.org)"


def _only_intersect(only, allowed):
    return allowed if only is None else (only & allowed)


def _delegated_numpy_abi(probe):
    """numpy-ABI check for the *target* interpreter, from the remote probe (the target's
    scipy/mediapipe/torch imports, run there). Mirrors health.check_numpy_abi's verdicts:
    a genuine numpy-ABI break is FAIL, an unrelated import failure is WARN."""
    from .health import _ABI_SIGNATURE, Check, Status
    abi = (probe or {}).get("numpy_abi", {})
    major = abi.get("numpy_major")
    if major is None:
        return Check("numpy_abi", "dependencies", Status.INFO,
                     "numpy not importable on the target - skipped")
    if major < 2:
        return Check("numpy_abi", "dependencies", Status.OK,
                     f"numpy {major}.x on target - no cross-package ABI risk")
    abi_broken: list[str] = []
    other_broken: list[str] = []
    for entry in abi.get("broken", []):
        (abi_broken if _ABI_SIGNATURE.search(entry) else other_broken).append(entry)
    t = (probe or {}).get("torch", {})
    if t.get("import_error"):
        line = "torch: " + t["import_error"].splitlines()[0][:80]
        (abi_broken if _ABI_SIGNATURE.search(t["import_error"]) else other_broken).append(line)
    if abi_broken:
        return Check("numpy_abi", "dependencies", Status.FAIL,
                     f"numpy {major}.x on target is incompatible with: {', '.join(abi_broken)}",
                     hint="on the target: pin numpy<2 or upgrade the offending package",
                     hint_key="hint.abi_target_pin")
    if other_broken:
        return Check("numpy_abi", "dependencies", Status.WARN,
                     f"a dep fails to import on target (not a numpy-ABI error): "
                     f"{', '.join(other_broken)}",
                     hint="reinstall the package on the target",
                     hint_key="hint.abi_target_reinstall")
    tested = list(abi.get("tested") or []) + (["torch"] if t.get("installed") else [])
    if not tested:                       # never claim packages that are not there import cleanly
        return Check("numpy_abi", "dependencies", Status.OK,
                     f"numpy {major}.x - no ABI-linked dependency installed to check",
                     detail_key="detail.abi_none", detail_args={"major": major})
    return Check("numpy_abi", "dependencies", Status.OK,
                 f"numpy {major}.x - {', '.join(tested)} import cleanly",
                 detail_key="detail.abi_clean", detail_args={"major": major, "deps": ", ".join(tested)})


def _delegated_report(active_probe, camera, port, only, target_exe, probe, profile=None,
                      requirements=None):
    """Build the report when the Python-env checks target an external interpreter
    (frozen binary or --python). Host/device/workspace checks run natively."""
    from .health import Check, Status

    profile = profiles.PROJECT if requirements else (profile or profiles.ALL)
    only = _profile_only(profile, only)

    def want(cat):
        return cat in only

    if target_exe is None or probe is None:
        # No usable target: run host/device/workspace natively, and report the Python-env
        # sections as "install / pass a valid Python" - never leak the binary's own bundled
        # interpreter as if it were the target's.
        report = health.run_health(active_probe=active_probe, camera=camera,
                                   port=port, profile=profile,
                                   only=_only_intersect(only, {"devices", "workspace"}))
        if want("system"):
            if target_exe is None:
                report.checks.insert(0, Check("target_python", "system", Status.WARN,
                                              "no Python 3.10+ found on this machine",
                                              hint=_install_python_hint(),
                                              detail_key="detail.no_python_found"))
            else:
                report.checks.insert(0, Check("target_python", "system", Status.WARN,
                                              f"could not probe target interpreter: {target_exe}",
                                              hint="pass a valid --python PATH (Python 3.10+)",
                                              hint_key="hint.no_target_python"))
        if want("dependencies") or want("gpu/torch"):
            report.add(Check("python_pipeline", "gpu/torch", Status.WARN,
                             "cannot check the Python deps/torch - no usable target",
                             hint="install Python (3.11+ recommended) then re-run, or pass a valid --python",
                             hint_key="hint.install_python_then"))
        return report

    dep_prober = envprobe.prober_from(probe)
    pyver = envprobe.target_version_tuple(probe)
    report = health.run_health(active_probe=active_probe, camera=camera, port=port,
                               only=only, dep_prober=dep_prober, python_version=pyver,
                               abi_check=False, opencv_dist_lister=lambda: set(),
                               profile=profile, requirements=requirements,
                               version_of=envprobe.version_of_from(probe),
                               marker_env=envprobe.markers_from(probe),
                               tool_dirs=health.tool_dirs_for(target_exe))
    if want("dependencies"):
        report.add(_delegated_numpy_abi(probe))
    if want("system"):
        detail = f"target interpreter: {target_exe}"
        if pyver:
            detail += f" (Python {'.'.join(map(str, pyver))})"
        report.checks.insert(0, Check("target_python", "system", Status.OK, detail))
    if want("gpu/torch"):
        state = detect()                                  # GPU/driver are native (host)
        state["torch"] = envprobe.torch_state_from(probe)  # torch is the target's
        state["os"]["python_exe"] = target_exe
        report.extend(torch_checks(state))
        # Accelerator (ONNX Runtime) detection runs IN the target interpreter (target_exe, external -
        # never this frozen app), so a --python / frozen report shows the same accelerators row + its
        # install hint that the local report does, and stays consistent with the accelerator self-test
        # (which also runs in the target). Previously this row vanished for delegated targets, so the
        # scan looked clean while the self-test reported onnxruntime missing.
        report.add(health.check_accelerators(python_exe=target_exe))
        if profile.min_vram_gb:
            report.add(vram_check(state, profile.min_vram_gb))
    return report


def build_local_report(probe=False, camera=0, port=None, only=None, profile=None,
                       requirements=None):
    """Compose the full local (non-delegating) health report: health.run_health() + the
    gpu/torch section from detect(). For a NORMAL (non-frozen) interpreter only: it probes
    ``sys.executable`` (check_accelerators / torch), which under a frozen binary would exec the
    app itself. Callers that can run frozen (the GUI) must use ``build_report`` instead."""
    profile = profiles.PROJECT if requirements else (profile or profiles.ALL)
    only = _profile_only(profile, only)
    report = health.run_health(active_probe=probe, camera=camera, port=port, only=only,
                               include_environment=not getattr(sys, "frozen", False),
                               profile=profile, requirements=requirements,
                               tool_dirs=health.tool_dirs_for(sys.executable))
    if "gpu/torch" in only:
        state = detect()
        report.extend(torch_checks(state))
        report.add(health.check_accelerators())    # GPU/NPU via ONNX Runtime (any vendor)
        if profile.min_vram_gb:
            report.add(vram_check(state, profile.min_vram_gb))
    return report


def build_report(probe=False, camera=0, port=None, only=None, python=None, profile=None,
                 requirements=None):
    """Frozen/GUI-safe health report. Delegates the Python-env (dependency / torch / accelerator)
    checks to an EXTERNAL interpreter when ``python`` is given OR when running as a frozen binary -
    whose ``sys.executable`` is the app itself, so probing it with ``[sys.executable, '-c', ...]``
    would relaunch the app in an infinite loop. In a normal interpreter with no explicit target it
    builds the local report. Host / device / workspace checks always run natively.

    ``python`` that points at this same frozen binary is ignored (treated as auto-resolve) so a GUI
    env picker defaulting to ``sys.executable`` cannot reintroduce the self-exec loop.

    The local report (normal interpreter scanning itself) runs in a fresh child process, never in
    the caller: a long-lived GUI that imported torch/cv2 itself would keep the first-imported
    build cached, so a rescan after a reinstall would report the OLD build, and a native crash in
    that import would take the window down with it."""
    if python and python == sys.executable:
        python = None                              # the running interpreter: scan it locally
    profile = profiles.PROJECT if requirements else (profile or profiles.ALL)
    if not (python or is_frozen()):
        return isolated_local_report(probe, camera, port, only, profile=profile,
                                     requirements=requirements)
    target_exe, eprobe = envprobe.resolve_target_python(
        explicit=python, extra=requirement_names(requirements))
    return _delegated_report(probe, camera, port, only, target_exe, eprobe, profile, requirements)


def requirement_names(path) -> tuple[str, ...]:
    """The distribution names a requirements path declares (empty when it cannot be read - the
    report's own requirements row then carries the error)."""
    if not path:
        return ()
    from . import requirements as reqmod
    try:
        return tuple(r.name for r in reqmod.load(path).requirements)
    except reqmod.RequirementsError:
        return ()


def vram_check(state: dict, min_gb: float):
    """WARN when the largest NVIDIA GPU has less memory than the profile's project needs."""
    from .health import Check, Status
    sizes = []
    for g in (state.get("gpu") or {}).get("gpus") or []:
        m = re.match(r"\s*(\d+)", str(g.get("memory_total") or ""))
        if m:
            sizes.append(int(m.group(1)) / 1024)          # nvidia-smi reports MiB
    if not sizes:
        return Check("vram", "gpu/torch", Status.INFO, "GPU memory unknown (no NVIDIA GPU reported)",
                     detail_key="detail.vram_unknown")
    gb = max(sizes)
    if gb >= min_gb:
        return Check("vram", "gpu/torch", Status.OK, f"{gb:.1f} GB GPU memory",
                     detail_key="detail.vram_ok", detail_args={"gb": f"{gb:.1f}"})
    return Check("vram", "gpu/torch", Status.WARN,
                 f"{gb:.1f} GB GPU memory (this project wants >= {min_gb:g} GB)",
                 hint="use the project's low-VRAM mode, or a GPU with more memory",
                 detail_key="detail.vram_low", detail_args={"gb": f"{gb:.1f}", "min": f"{min_gb:g}"},
                 hint_key="hint.vram_low")


def _profile_only(profile, only):
    cats = set(profile.categories)
    return cats if only is None else cats & set(only)


ISOLATED_SCAN_TIMEOUT = 600   # seconds; covers nvidia-smi + webcam/serial probes on a slow box


def isolated_local_report(probe=False, camera=0, port=None, only=None, runner=subprocess.run,
                          profile=None, requirements=None):
    """:func:`build_local_report`, computed by ``python -m setup_ready.doctor --json`` in a child
    of this same interpreter and rebuilt from its JSON. Raises RuntimeError when the child does
    not produce a report (its stderr tail is in the message)."""
    cmd = winproc.python_m(sys.executable, "setup_ready.doctor", "--json", "--camera", str(camera))
    if probe:
        cmd.append("--probe")
    if port:
        cmd += ["--port", port]
    if requirements:
        cmd += ["--requirements", os.path.abspath(requirements)]
    elif profile is not None and profile.id != profiles.DEFAULT:
        cmd += ["--profile", profile.id]
    if only:
        cmd += ["--only", *sorted(only)]           # last: nargs="+" swallows what follows
    p = runner(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
               timeout=ISOLATED_SCAN_TIMEOUT, env=winproc.child_env(),
               **winproc.no_window_kwargs())
    try:
        data = json.loads(p.stdout)
    except ValueError:
        tail = (p.stderr or "").strip()[-800:]
        raise RuntimeError(f"health scan process failed (exit {p.returncode}): {tail}") from None
    return health.report_from_dict(data)


def _run_health_check(args) -> int:
    only = set(args.only) if args.only else None
    delegating = bool(args.python) or is_frozen()
    pyver = None
    target_exe: str | None
    reqs = getattr(args, "requirements", None)
    profile = profiles.get(getattr(args, "profile", None))

    if not delegating:
        report = build_local_report(args.probe, args.camera, args.port, only, profile, reqs)
        target_exe = sys.executable
    else:
        target_exe, probe = envprobe.resolve_target_python(explicit=args.python,
                                                           extra=requirement_names(reqs))
        pyver = envprobe.target_version_tuple(probe)
        report = _delegated_report(args.probe, args.camera, args.port, only, target_exe, probe,
                                   profile, reqs)

    if args.json:
        print(json.dumps(health.to_dict(report), indent=2, ensure_ascii=True))
    else:
        health.safe_print(health.render_report(report))

    rc = report.exit_code(strict=args.strict)
    if args.fix:
        # a delegated target without a clean probe is not a valid pip target
        fix_target = None if (delegating and pyver is None) else target_exe
        if _run_fix(args, report, python_exe=fix_target) != 0:
            rc = 1                             # a failed --fix install must not exit 0
    return rc


def torch_index_url(state=None) -> str | None:
    """The wheel index of the recommended torch build for this machine (None: plain PyPI)."""
    state = state or detect()
    return (state.get("recommended") or {}).get("index_url")


def _run_fix(args, report, python_exe=None) -> int:
    """Opt-in: pip-install the missing dependencies of the report's WARN/FAIL rows into
    ``python_exe`` (the resolved target interpreter, never the frozen binary). torch-family
    packages go first, from the GPU-matched wheel index (a package that depends on torch would
    otherwise pull the CPU-only PyPI build). All progress (and pip's own output) goes to stderr
    so stdout stays a clean report - critical under --json.

    Returns pip's exit code, or 0 when nothing was run (nothing to do, declined, dry-run)."""
    log = sys.stderr
    if not python_exe:
        print("[fix] no target Python found to install into - install Python first "
              "(or pass --python PATH).", file=log)
        return 0
    installable, torch_family = health.pip_fix_plan(report)
    steps = []
    if torch_family:
        url = torch_index_url()
        steps.append([python_exe, "-m", "pip", "install", "--upgrade", *torch_family,
                      *(["--index-url", url] if url else [])])
    if installable:
        steps.append([python_exe, "-m", "pip", "install", "--upgrade", *installable])
    if steps and any(c.name == "pip" and c.status is health.Status.WARN for c in report.checks):
        steps.insert(0, [python_exe, "-m", "ensurepip", "--upgrade"])   # no pip in the target
    if not steps:
        whole = next((c.hint_args["cmd"] for c in report.checks
                      if c.hint_key == "hint.req_whole_file"), None)
        if whole and any(c.name.startswith("req:") and c.status is health.Status.FAIL
                         for c in report.checks):
            print("[fix] not installing package by package: the project sets its own package "
                  f"index, constraints or hashes. Install it whole: {whole}", file=log)
        else:
            print("[fix] nothing to install.", file=log)
        return 0

    if python_exe == sys.executable:
        if sys.prefix == getattr(sys, "base_prefix", sys.prefix):
            print("[fix] WARNING: not in a virtualenv - this modifies the global "
                  f"site-packages of {python_exe}", file=log)
    else:
        print(f"[fix] installing into the target interpreter {python_exe}", file=log)

    for cmd in steps:
        print("\n$ " + winproc.cmd_text(cmd), file=log)
    if getattr(args, "dry_run", False):           # --dry-run: print, never install/prompt
        print("[fix] dry-run: not installed.", file=log)
        return 0
    if not args.yes and not _confirm("Run this install? [y/N] ", stream=log):
        print("Aborted.", file=log)
        return 0
    for cmd in steps:
        rc = _run_pip(cmd, log)
        if rc != 0:
            return rc
    print("Done - re-run the doctor to confirm.", file=log)
    return 0


def _run_pip(cmd, log) -> int:
    try:
        rc = subprocess.call(cmd, stdout=_child_stdout(), env=winproc.child_env(),
                             **winproc.no_window_kwargs())
    except OSError as e:                          # target interpreter vanished / not executable
        print(f"[fix] could not run pip: {e}", file=log)
        return 127
    if rc != 0:
        print("pip install failed; see the resolver error above.", file=log)
    return rc


def _retarget_state(state: dict, explicit_python: str | None) -> int:
    """Point the provisioning ``state`` at the external target interpreter (frozen binary or
    --python): pip installs into the target, and its own Python/torch are what get planned
    against. Returns 0, or 2 when there is no usable target."""
    target_exe, probe = envprobe.resolve_target_python(explicit=explicit_python)
    if target_exe is None:
        print("no target Python found to install torch into; install Python "
              "first (or pass --python PATH).", file=sys.stderr)
        return 2
    if probe is None:
        print(f"could not probe target interpreter {target_exe} (not a working "
              "Python 3.10+?); cannot plan a torch install.", file=sys.stderr)
        return 2
    state["os"]["python_exe"] = target_exe
    pyver = envprobe.target_version_tuple(probe)
    if pyver:                                    # report the target's version, not ours
        state["os"]["python"] = ".".join(str(n) for n in pyver)
    state["torch"] = envprobe.torch_state_from(probe)
    return 0


def channel_override(backend: str) -> dict | None:
    """The ``recommended`` entry for a manual --backend channel, or None when it is invalid."""
    b = backend.lower()
    if not re.fullmatch(r"cpu|mps|cu\d{2,4}", b):
        return None
    return {
        "channel": b,
        "index_url": None if b == "mps" else (CPU_INDEX_URL if b == "cpu" else WHL_BASE + b),
        "reason": f"channel overridden to '{b}' via --backend.",
    }


def _execute_plan(args, plan: Plan, delegating: bool) -> int:
    """Confirm, run and (locally) verify the torch provisioning plan. Returns 1 if a step failed."""
    if not args.yes and not args.dry_run and not _confirm("\nRun the plan above? [y/N] "):
        print("Aborted.")
        return 0
    results = run_actions(plan.primary, assume_yes=args.yes, dry_run=args.dry_run,
                          allow_elevate=args.elevate)
    failed = [r for r in results if r.get("status") == "failed"]
    if not args.dry_run and not failed and any(r.get("status") == "ok" for r in results):
        if delegating:
            # verify_torch() would inspect this binary's bundle, not the target.
            print("\nInstalled into the target interpreter; re-run the doctor to verify.")
        else:
            print("\nVerifying install...")
            print(verify_torch().get("message", ""))
    return 1 if failed else 0


def _run_torch_provision(args) -> int:
    state = detect()
    delegating = bool(args.python) or is_frozen()
    if delegating and _retarget_state(state, args.python):
        return 2
    if args.backend:  # manual channel override
        rec = channel_override(args.backend)
        if rec is None:
            print(f"invalid --backend '{args.backend}'; expected cpu, mps, or cuXXX "
                  "(e.g. cu128).", file=sys.stderr)
            return 2
        state["recommended"] = rec

    plan = build_plan(state, args.packages, use_ltt=args.use_ltt, system_cuda=args.system_cuda)

    if args.json:
        print(json.dumps({"state": state, "plan": {
            "primary": [asdict(a) for a in plan.primary], "notes": plan.notes}}, indent=2))
    else:
        health.safe_print(render_report(state, plan))

    if not (args.install or args.use_ltt or args.system_cuda):
        if not args.json:
            print("\n(no changes made; re-run with --install to apply the plan)")
        return 0

    # In --json mode the JSON plan above is the stdout artifact; route all execution
    # progress (and pip/winget output from run_actions) to stderr so stdout stays parseable.
    sink = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with sink:
        return _execute_plan(args, plan, delegating)


def _verify_target(args) -> int:
    """--verify against an external interpreter (frozen binary / --python). A frozen
    binary excludes torch, so verify_torch() would inspect the empty bundle; probe the
    target instead and report its torch/CUDA state."""
    exe, probe = envprobe.resolve_target_python(explicit=args.python)
    if exe is None:
        print("no target Python found to verify; install Python or pass --python.",
              file=sys.stderr)
        return 2
    if probe is None:
        print(f"could not probe target interpreter {exe} (not a working Python 3.10+?); "
              "torch state is unknown.", file=sys.stderr)
        return 2
    t = envprobe.torch_state_from(probe)
    if not t.get("installed"):
        ok, message = False, f"torch is not installed in {exe}."
    elif t.get("import_error"):
        ok, message = False, f"torch in {exe} fails to import: {t['import_error']}"
    elif t.get("cuda_available"):
        ok, message = True, (f"CUDA available in {exe}: torch {t.get('version')} "
                             f"(CUDA {t.get('version_cuda')}) on {t.get('device_name')}")
    elif t.get("mps_available"):
        ok, message = True, f"MPS available in {exe}: torch {t.get('version')}"
    else:
        ok, message = True, f"torch {t.get('version')} present in {exe} (CPU; no GPU backend)"
    out = dict(t)
    out.update(ok=ok, message=message, target=exe)
    print(json.dumps(out, indent=2, ensure_ascii=True) if args.json else message)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    health.ensure_utf8_stdout()

    if args.gui:
        from . import gui_web
        return gui_web.main([])

    if args.verify:
        if bool(args.python) or is_frozen():
            return _verify_target(args)
        v = verify_torch()
        print(json.dumps(v, indent=2) if args.json else v.get("message", str(v)))
        return 0 if v.get("ok") else 1

    # A torch provisioning flag routes to the provisioner; otherwise the default action
    # is the full-system health check.
    if args.install or args.use_ltt or args.system_cuda or args.backend:
        return _run_torch_provision(args)
    return _run_health_check(args)


if __name__ == "__main__":
    raise SystemExit(main())
