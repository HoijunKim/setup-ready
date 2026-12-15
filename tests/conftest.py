"""Repo-wide pytest fixtures."""
import pytest


@pytest.fixture(autouse=True)
def _isolate_settings(tmp_path_factory, monkeypatch):
    """Point the settings folder at a throwaway directory, so no test (a ``Session()`` built
    without an explicit ``Settings``, say) can read or write the developer's real settings."""
    monkeypatch.setenv("SETUP_READY_CONFIG_DIR", str(tmp_path_factory.mktemp("config")))
