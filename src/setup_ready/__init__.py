"""setup-ready - system health check and PyTorch/CUDA setup for Python ML workstations.

The engine (``setup_ready.doctor``, ``setup_ready.health``) is stdlib-only by design: it has to
run on a machine where numpy and torch are not installed yet.
"""

__version__ = "0.1.0"
