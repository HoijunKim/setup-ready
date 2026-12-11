"""Use-case profiles: view the health report and self-tests by what you are actually doing.

The engine scans everything once (cheap); a Profile is a lens that narrows the DISPLAYED checks and
the OFFERED self-tests to one use case - so the doctor serves general ML setup (AI / inference,
model training, data labeling, data acquisition), not just the kinelabel-label pipeline. Pure and
display-free: the GUI turns PROFILES into a top-bar picker and filters rows/tests through
``shows()`` / ``test_ids()``.

A check is shown under a profile when its CATEGORY is in the profile's categories AND - for a
per-feature dependency check - its FEATURE is one the profile cares about. Non-dependency checks
(system / gpu-torch / devices / workspace) are shown whenever their category is included.
"""
from __future__ import annotations

from dataclasses import dataclass

# health.CATEGORIES, kept in sync (imported lazily to keep this module dependency-light for tests).
_ALL_CATEGORIES = ("system", "dependencies", "gpu/torch", "devices", "workspace")
_ALL_FEATURES = ("core", "acquire", "label", "train", "ui")
_ALL_TESTS = ("gpu", "accelerator", "cpu", "camera", "autolabel")


@dataclass(frozen=True)
class Profile:
    """One use case: which check categories/features to surface and which self-tests to offer."""
    id: str
    label_key: str                      # i18n key for the picker label
    categories: tuple[str, ...]
    features: tuple[str, ...]           # dependency-check features to include (core is universal)
    tests: tuple[str, ...]              # self-test ids to offer


PROFILES: tuple[Profile, ...] = (
    Profile("all", "profile.all", _ALL_CATEGORIES, _ALL_FEATURES, _ALL_TESTS),
    Profile("ai", "profile.ai",
            ("system", "dependencies", "gpu/torch"), ("core", "train"),
            ("accelerator", "gpu", "cpu")),
    Profile("training", "profile.training",
            ("system", "dependencies", "gpu/torch", "workspace"), ("core", "train"),
            ("gpu", "cpu")),
    Profile("labeling", "profile.labeling",
            ("system", "dependencies", "devices"), ("core", "label", "acquire"),
            ("autolabel", "camera", "cpu")),
    Profile("acquisition", "profile.acquisition",
            ("system", "dependencies", "devices", "workspace"), ("core", "acquire"),
            ("camera", "cpu")),
)

_BY_ID = {p.id: p for p in PROFILES}
DEFAULT = "all"


def get(profile_id: str) -> Profile:
    """The profile for an id, or the ALL profile for an unknown/empty id (never raises)."""
    return _BY_ID.get(profile_id or DEFAULT, _BY_ID[DEFAULT])


def shows(profile: Profile, category: str, feature: str | None = None) -> bool:
    """Whether a check in ``category`` (with optional dependency ``feature``) belongs to this profile."""
    if category not in profile.categories:
        return False
    if feature is not None and feature not in profile.features:
        return False
    return True


def test_ids(profile: Profile) -> tuple[str, ...]:
    """The self-test ids this profile offers."""
    return profile.tests
