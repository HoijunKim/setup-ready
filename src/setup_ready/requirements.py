"""Read a project's declared requirements and judge them against an interpreter.

``load(path)`` accepts a ``requirements.txt``, a ``pyproject.toml`` (``[project].dependencies``),
or a folder holding one of them (requirements.txt wins). ``evaluate`` compares each requirement
with the installed versions of the TARGET interpreter, using that interpreter's marker
environment, so ``triton; sys_platform == "linux"`` is skipped on Windows. Pure: the installed
versions and markers are passed in, which keeps it testable and usable for a delegated target.
"""
from __future__ import annotations

import codecs
import os
import re
import sys
from dataclasses import dataclass

from packaging.markers import default_environment
from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version

from . import winproc

if sys.version_info >= (3, 11):
    import tomllib
else:                                    # pragma: no cover - exercised on the 3.10 CI leg
    import tomli as tomllib

_FILES = ("requirements.txt", "pyproject.toml")
# -r FILE, -rFILE, --requirement FILE, --requirement=FILE (all valid pip syntax)
_INCLUDE = re.compile(r"(?:--requirement(?:=|\s+)|-r\s*)(\S.*)$")
# A file whose options may change WHERE packages come from (an index, find-links, a constraints
# file) or pin hashes must be installed as a whole (pip install -r), never package by package from
# the default index - that could fetch a same-named public package (dependency confusion). Fail
# closed: every option except these known-harmless ones marks the file whole-only, so attached
# short forms (-fwheels) and optparse abbreviations (--extra-index) cannot slip through.
_HARMLESS_OPTS = frozenset({"--pre", "--prefer-binary", "--only-binary", "--no-binary"})
# pyproject tables where a tool sets its own package index; plain pip ignores them all
_TOOL_INDEXES = (("uv", ("index", "sources", "index-url", "extra-index-url", "find-links"),
                  "uv sync"),
                 ("poetry", ("source",), "poetry install"),
                 ("pdm", ("source",), "pdm install"))


class RequirementsError(Exception):
    """The path holds no readable requirements (message is user-facing English)."""


@dataclass(frozen=True)
class Loaded:
    source: str                          # the file actually read
    requirements: tuple[Requirement, ...]
    skipped: tuple[str, ...]             # lines that name no PyPI package (-e, URLs, paths)
    # set when per-package installs from the default index are unsafe (own index, hashes,
    # constraints): the command that installs the project as a whole instead
    whole_cmd: str | None = None


@dataclass(frozen=True)
class Result:
    requirement: Requirement
    installed: str | None                # installed version, None when absent
    ok: bool


def resolve(path: str) -> str:
    """The requirements file for ``path`` (a file, or a folder holding one)."""
    if os.path.isdir(path):
        for name in _FILES:
            cand = os.path.join(path, name)
            if os.path.isfile(cand):
                return cand
        raise RequirementsError(f"no requirements.txt or pyproject.toml in {path}")
    if not os.path.isfile(path):
        raise RequirementsError(f"not found: {path}")
    return path


def load(path: str) -> Loaded:
    src = resolve(path)
    try:
        if os.path.basename(src).lower() == "pyproject.toml":
            with open(src, "rb") as f:
                data = tomllib.load(f)
            project = data.get("project") or {}
            poetry = ((data.get("tool") or {}).get("poetry") or {}).get("dependencies")
            if "dependencies" not in project and (
                    "dependencies" in (project.get("dynamic") or []) or poetry):
                # a silent "0 requirements" would read as ready; say why nothing can be checked
                raise RequirementsError(
                    f"{src} does not list [project].dependencies (dynamic or Poetry-managed) - "
                    "choose a requirements.txt instead")
            reqs, skipped = _parse_lines(project.get("dependencies") or [])
            whole = _tool_index_cmd(data.get("tool") or {})
        else:
            state = {"seen": set(), "whole": False}
            reqs, skipped = _parse_file(src, state)
            whole = winproc.cmd_text(["pip", "install", "-r", src]) if state["whole"] else None
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise RequirementsError(f"cannot read {src}: {e}") from None
    return Loaded(src, tuple(reqs), tuple(skipped), whole)


def _tool_index_cmd(tool: dict) -> str | None:
    """The install command of the first tool whose pyproject table sets a package index."""
    for name, keys, cmd in _TOOL_INDEXES:
        table = tool.get(name)
        if isinstance(table, dict) and any(k in table for k in keys):
            return cmd
    return None


def _parse_file(path, state):
    real = os.path.realpath(path)
    if real in state["seen"]:            # -r cycles
        return [], []
    state["seen"].add(real)
    text = _read_text(path).replace("\\\n", " ")       # line continuations
    reqs, skipped, lines = [], [], []
    for raw in text.splitlines():
        line = "" if raw.lstrip().startswith("#") else raw.split(" #", 1)[0].strip()
        if not line:
            continue
        include = _INCLUDE.match(line)
        if include:
            sub = os.path.join(os.path.dirname(path), include.group(1).strip())
            if not os.path.isfile(sub):  # unread: it may set an index, so fail closed
                state["whole"] = True
            r, s = _parse_file(sub, state) if os.path.isfile(sub) else ([], [line])
            reqs += r
            skipped += s
        elif line.startswith("-"):       # -c / -e / --index-url / -f ... : not a package line
            # (a -c constraints file only pins versions; it never adds a requirement)
            if line.startswith(("-e", "--editable")):
                skipped.append(line)
            elif not _harmless_options(line):
                state["whole"] = True
        else:
            # like pip, the requirement ends at the first token starting with "-"
            req, *opts = re.split(r"\s-", line, maxsplit=1)
            if opts:                     # --hash / per-package options: a split install drops them
                state["whole"] = True
            lines.append(req.strip())
    r, s = _parse_lines(lines)
    return reqs + r, skipped + s


def _harmless_options(line: str) -> bool:
    """True only when EVERY option on the line is known-harmless (one line may hold several,
    e.g. ``--pre --index-url URL``); non-option tokens are their values."""
    return all(tok.split("=", 1)[0] in _HARMLESS_OPTS for tok in line.split() if tok.startswith("-"))


def _read_text(path) -> str:
    """The file's text, decoded by its BOM: Windows PowerShell 5 writes `pip freeze > file` as
    UTF-16, which pip reads; anything else is UTF-8 (with or without a BOM)."""
    with open(path, "rb") as f:
        data = f.read()
    enc = "utf-16" if data[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE) else "utf-8-sig"
    return data.decode(enc).replace("\r\n", "\n").replace("\r", "\n")


def _parse_lines(lines):
    reqs, skipped = [], []
    for line in lines:
        try:
            reqs.append(Requirement(line))
        except InvalidRequirement:
            skipped.append(line)         # a bare URL or local path: nothing to look up by name
    return reqs, skipped


def evaluate(loaded: Loaded, version_of, marker_env: dict[str, str] | None = None) -> list[Result]:
    """One Result per requirement that applies to the target (markers evaluated against
    ``marker_env``, default: this interpreter). ``version_of(dist)`` -> version or None."""
    env = {k: str(v) for k, v in default_environment().items()}   # a TypedDict of str
    env.update(marker_env or {})
    out = []
    for req in loaded.requirements:
        if req.marker is not None and not req.marker.evaluate(env):
            continue
        installed = version_of(req.name)
        ok = installed is not None and _satisfies(req, installed)
        out.append(Result(req, installed, ok))
    return out


def _satisfies(req: Requirement, installed: str) -> bool:
    if not req.specifier:
        return True
    try:
        return req.specifier.contains(Version(installed), prereleases=True)
    except InvalidVersion:
        return True                      # a local/odd version string: presence is all we know


def pip_spec(req: Requirement) -> str:
    """The requirement as a pip argument, without its marker (pip gets the target's own). A
    direct reference keeps its URL, so it is never swapped for a same-named index package."""
    extras = f"[{','.join(sorted(req.extras))}]" if req.extras else ""
    if req.url:
        return f"{req.name}{extras} @ {req.url}"
    return f"{req.name}{extras}{req.specifier}"
