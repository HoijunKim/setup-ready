"""Use-case profiles: what a machine needs to run one well-known ML project.

A profile is a scan parameter, not just a view: ``doctor.build_report(profile=...)`` checks the
profile's packages, command-line tools, Python floor and GPU memory, and only the check
categories it lists. The ``all`` overview reports one readiness row per preset instead of every
package; ``project`` checks the requirements file of a folder the user points at.

The package lists follow each project's own requirement files (checked 2026-12):
  pytorch      https://pytorch.org/get-started/locally/ (torch + torchvision)
  huggingface  huggingface/transformers setup.py (Python >= 3.11, torch extra = torch + accelerate)
  yolo         ultralytics/ultralytics pyproject.toml
  comfyui      comfyanonymous/ComfyUI requirements.txt and README (Python 3.12+, 4 GB VRAM)
  whisper      openai/whisper requirements.txt and README (needs the ffmpeg command)
  llm          abetlen/llama-cpp-python pyproject.toml
  vision       OpenCV + MediaPipe camera pipelines (+ pyserial for sensor input)
Pure data, no Qt and no imports from the checks, so every layer can use it.
"""
from __future__ import annotations

from dataclasses import dataclass

CATEGORIES = ("system", "dependencies", "gpu/torch", "devices", "workspace")
_ML = ("system", "dependencies", "gpu/torch", "workspace")

# torch and its sibling wheels must come from the GPU-matched index, never a plain PyPI install
TORCH_FAMILY = frozenset({"torch", "torchvision", "torchaudio"})


@dataclass(frozen=True)
class Pkg:
    dist: str                           # PyPI distribution name
    import_name: str                    # module to import (presence + API probe)
    min_version: str | None = None      # lowest version the project supports
    required: bool = True               # missing required -> FAIL, optional -> WARN


@dataclass(frozen=True)
class Profile:
    id: str
    label_key: str                      # i18n key for the picker label
    categories: tuple[str, ...]
    packages: tuple[Pkg, ...] = ()
    tools: tuple[str, ...] = ()         # executables that must be on PATH
    tests: tuple[str, ...] = ()         # self-test ids to offer
    min_python: tuple[int, int] | None = None   # recommended floor (WARN below it)
    min_vram_gb: float | None = None    # WARN below it (NVIDIA only)


_TORCH = Pkg("torch", "torch")
_TORCHVISION = Pkg("torchvision", "torchvision")

PRESETS: tuple[Profile, ...] = (
    Profile("pytorch", "profile.pytorch", _ML,
            (_TORCH, _TORCHVISION, Pkg("numpy", "numpy")),
            tests=("gpu", "cpu"), min_python=(3, 11)),
    Profile("huggingface", "profile.huggingface", _ML,
            (Pkg("transformers", "transformers"), _TORCH, Pkg("accelerate", "accelerate"),
             Pkg("safetensors", "safetensors"), Pkg("datasets", "datasets", required=False)),
            tests=("gpu", "cpu"), min_python=(3, 11)),
    Profile("yolo", "profile.yolo", ("system", "dependencies", "gpu/torch", "devices", "workspace"),
            (Pkg("ultralytics", "ultralytics"), Pkg("torch", "torch", "1.8.0"),
             Pkg("torchvision", "torchvision", "0.9.0"), Pkg("opencv-python", "cv2", "4.7.0")),
            tests=("gpu", "camera", "cpu")),
    Profile("comfyui", "profile.comfyui", _ML,
            (_TORCH, _TORCHVISION, Pkg("torchsde", "torchsde"), Pkg("numpy", "numpy", "1.25.0"),
             Pkg("einops", "einops"), Pkg("transformers", "transformers", "4.50.3"),
             Pkg("safetensors", "safetensors", "0.4.2"), Pkg("aiohttp", "aiohttp", "3.11.8"),
             Pkg("av", "av", "17.1.0"), Pkg("kornia", "kornia", "0.7.1"),
             Pkg("spandrel", "spandrel")),
            tests=("gpu", "cpu"), min_python=(3, 12), min_vram_gb=4),
    Profile("whisper", "profile.whisper", _ML,
            (Pkg("openai-whisper", "whisper"), _TORCH, Pkg("numba", "numba"),
             Pkg("tiktoken", "tiktoken")),
            tools=("ffmpeg",), tests=("gpu", "cpu")),
    Profile("llm", "profile.llm", _ML,
            (Pkg("llama-cpp-python", "llama_cpp"),
             Pkg("huggingface-hub", "huggingface_hub", required=False)),
            tests=("cpu",)),
    Profile("vision", "profile.vision", ("system", "dependencies", "devices", "workspace"),
            (Pkg("opencv-python", "cv2"), Pkg("mediapipe", "mediapipe"), Pkg("numpy", "numpy"),
             Pkg("pyserial", "serial", required=False)),
            tests=("camera", "cpu")),
)

ALL = Profile("all", "profile.all", CATEGORIES, tests=("gpu", "accelerator", "cpu", "camera"))
PROJECT = Profile("project", "profile.project", _ML, tests=("gpu", "cpu"))

PROFILES: tuple[Profile, ...] = (ALL, *PRESETS, PROJECT)
_BY_ID = {p.id: p for p in PROFILES}
DEFAULT = "all"


def get(profile_id: str | None) -> Profile:
    """The profile for an id, or the overview for an unknown/empty id (never raises)."""
    return _BY_ID.get(profile_id or DEFAULT, ALL)


def ids() -> tuple[str, ...]:
    return tuple(_BY_ID)


def test_ids(profile: Profile) -> tuple[str, ...]:
    """The self-test ids this profile offers."""
    return profile.tests


def probe_packages() -> list[tuple[str, str]]:
    """(dist, import name) for every preset package, de-duplicated in order: what a target
    interpreter is probed for, so any profile can be evaluated from one probe."""
    seen: dict[str, str] = {}
    for p in PRESETS:
        for pkg in p.packages:
            seen.setdefault(pkg.dist, pkg.import_name)
    return list(seen.items())
