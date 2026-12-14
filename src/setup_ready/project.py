"""The ML pipeline that setup-ready checks a workstation *for*.

setup-ready was extracted from the kinelabel research repository and still targets that pipeline.
Every pipeline-specific name the checks, remedies and self-tests use lives here, so retargeting
the doctor at another project starts with this one module (plus ``health.FEATURES``, the
dependency table, and the NinaPro dataset check in ``health.check_real_dataset``).
"""
from __future__ import annotations

import os

NAME = "kinelabel"                          # the pip distribution whose extras install a feature

# The dedicated Python 3.12 autolabel environment (mediapipe publishes no newer wheel). The
# doctor's conda/venv remedies create it under these names; check_autolabel_env looks for them.
AUTOLABEL_CONDA_ENV = f"{NAME}-label"
AUTOLABEL_VENV_DIR = ".venv-label"

# Workspace layout, relative to the project root.
CONFIG_FILE = os.path.join("configs", "default.yaml")
OUTPUT_DIR = "outputs"

# Where the MediaPipe pose model is cached (shared with the pipeline's own download).
MODEL_CACHE_DIR = os.path.join("~", ".cache", NAME)


def extra_install_hint(extra: str) -> str:
    """The pip command that installs one of the pipeline's optional feature extras."""
    return f"pip install '{NAME}[{extra}]'"
