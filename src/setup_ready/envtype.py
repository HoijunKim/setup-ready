"""Detect what kind of Python environment is active, so the doctor can tell the user where
installs will land and pick a safe remediation (a conda env vs a plain venv).

Pure and display-free: :func:`detect_environment` classifies the *running* interpreter from
``sys``/``os.environ`` (all injectable for tests). ``is_shared`` marks environments where a
``pip install`` would affect other projects/tools (a conda base, the OS system Python, or a
pyenv version), so the GUI can nudge the user toward an isolated environment.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass


@dataclass
class EnvInfo:
    kind: str        # conda-base | conda-env | venv | virtualenv | pyenv | system
    manager: str     # Anaconda | Miniconda | conda | venv | virtualenv | pyenv | system
    name: str        # best-effort environment name
    prefix: str      # sys.prefix of the active interpreter
    is_shared: bool  # installing here affects other projects/tools

    def is_conda(self) -> bool:
        return self.kind.startswith("conda")


@dataclass
class TargetEnv:
    label: str
    python_exe: str
    kind: str            # conda | conda-base | venv | system
    backend: str         # conda | mamba | micromamba | pip
    name: str | None     # conda env name (None for -p-only prefix envs / venv / system)
    prefix: str          # env prefix (conda root, venv prefix, or interpreter prefix)
    conda_exe: str | None  # the RESOLVED backend exe to run (mamba/micromamba/conda), or None
    is_base: bool
    is_shared: bool      # base / system -> mutating ops are guarded


def _norm(p: str) -> str:
    return os.path.normcase(os.path.normpath(p)) if p else ""


def _cfg_has_key(cfg: str, key: str) -> bool:
    """True if an INI-style ``key = value`` line is present (key match, not substring)."""
    return any("=" in line and line.split("=", 1)[0].strip().lower() == key for line in cfg.splitlines())


def _conda_root(conda_prefix, environ):
    """The conda base install dir (not the active env), or None if it cannot be determined.
    Returning None (rather than guessing ``conda_prefix``) keeps a ``-p`` prefix env from being
    mistaken for the base when neither CONDA_EXE nor MAMBA_EXE is set."""
    exe = environ.get("CONDA_EXE") or environ.get("MAMBA_EXE")
    if exe:                                   # <root>/condabin/conda[.exe] or <root>/Scripts/...
        return os.path.dirname(os.path.dirname(exe))
    parent = os.path.dirname(conda_prefix)    # <root>/envs/<name> -> root is two up
    if os.path.basename(parent).lower() == "envs":
        return os.path.dirname(parent)
    return None                               # unknown - do NOT assume prefix is the base


def _conda_flavor(root, meta_names):
    """Anaconda ships an ``anaconda-<ver>.json`` (or ``_anaconda_*``) record in the base env's
    conda-meta; Miniconda does not. ``meta_names`` may be injected for tests."""
    if meta_names is None:
        if root is None:
            return "conda"                    # no base dir to inspect
        try:
            meta_names = os.listdir(os.path.join(root, "conda-meta"))
        except OSError:
            return "conda"                    # cannot tell the flavor
    for n in meta_names:
        if (n.startswith("anaconda-") and n.endswith(".json")) or n.startswith("_anaconda_"):
            return "Anaconda"
    return "Miniconda"


def detect_environment(*, environ=None, prefix=None, base_prefix=None, real_prefix=None,
                       conda_meta_names=None, pyvenv_cfg=None) -> EnvInfo:
    environ = os.environ if environ is None else environ
    prefix = sys.prefix if prefix is None else prefix
    if base_prefix is None:
        base_prefix = getattr(sys, "base_prefix", prefix)
    if real_prefix is None:
        real_prefix = hasattr(sys, "real_prefix")     # ancient virtualenv marker

    conda_prefix = environ.get("CONDA_PREFIX")
    if conda_prefix and _norm(prefix) == _norm(conda_prefix):
        root = _conda_root(conda_prefix, environ)
        manager = _conda_flavor(root, conda_meta_names)
        env_name = environ.get("CONDA_DEFAULT_ENV") or os.path.basename(prefix)
        is_base = env_name == "base" or (root is not None and _norm(prefix) == _norm(root))
        if is_base:
            return EnvInfo("conda-base", manager, "base", prefix, True)
        return EnvInfo("conda-env", manager, env_name, prefix, False)

    if prefix != base_prefix or real_prefix:          # venv or virtualenv (isolated)
        if pyvenv_cfg is None:
            try:
                # errors="replace": a pyvenv.cfg written in a legacy codepage (e.g. a non-ASCII
                # home path) must not raise UnicodeDecodeError and abort the doctor.
                with open(os.path.join(prefix, "pyvenv.cfg"),
                          encoding="utf-8", errors="replace") as fh:
                    pyvenv_cfg = fh.read()
            except OSError:
                pyvenv_cfg = ""
        # the virtualenv tool writes a 'virtualenv = <ver>' KEY; match that line, not any
        # occurrence of the word (a stdlib venv's 'command = ...' line can embed a path like
        # ~/.virtualenvs/foo and must not be misread as virtualenv).
        is_virtualenv = real_prefix or _cfg_has_key(pyvenv_cfg, "virtualenv")
        manager = "virtualenv" if is_virtualenv else "venv"
        return EnvInfo(manager, manager, os.path.basename(prefix), prefix, False)

    if ".pyenv" in _norm(base_prefix).replace("\\", "/"):   # pyenv-managed system interpreter
        return EnvInfo("pyenv", "pyenv", os.path.basename(prefix), prefix, True)

    return EnvInfo("system", "system", "system", prefix, True)


# conda executable locations to probe when it is installed but not on PATH (the common Windows
# Anaconda case: the installer does not add conda to PATH). Roots are joined with the exe subpaths.
_CONDA_DIR_NAMES = ("anaconda3", "miniconda3", "miniforge3", "mambaforge",
                    "Anaconda3", "Miniconda3", "Miniforge3")
_CONDA_EXE_RELPATHS = (os.path.join("Scripts", "conda.exe"),
                       os.path.join("condabin", "conda.bat"),
                       os.path.join("condabin", "conda"),
                       os.path.join("bin", "conda"))


def _env_python(prefix):
    return (os.path.join(prefix, "python.exe") if os.name == "nt"
            else os.path.join(prefix, "bin", "python"))


def _safe_listdir(p):
    try:
        return os.listdir(p)                          # isdir can be True yet unreadable (0711)
    except OSError:
        return []


def _venv_python(prefix):
    return (os.path.join(prefix, "Scripts", "python.exe") if os.name == "nt"
            else os.path.join(prefix, "bin", "python"))


def list_venvs(environ=None, isfile=None, isdir=None, listdir=None, cwd=None):
    """[(label, python_exe)] for virtualenv/venv install targets: the WORKON_HOME + the usual
    ~/.virtualenvs, ~/venvs, ~/.venvs env roots, plus the current dir's .venv / venv / env. A
    directory counts as a venv only when it has a pyvenv.cfg marker. De-dup by normalized path.
    fs lookups injectable for tests."""
    environ = os.environ if environ is None else environ
    isfile = isfile or os.path.isfile
    isdir = isdir or os.path.isdir
    listdir = listdir or _safe_listdir
    cwd = os.getcwd() if cwd is None else cwd
    home = os.path.expanduser("~")

    def _is_venv(prefix):
        return isfile(os.path.join(prefix, "pyvenv.cfg"))

    out, seen = [], set()

    def _add(label, prefix):
        py = _venv_python(prefix)
        if _is_venv(prefix) and isfile(py) and _norm(py) not in seen:
            out.append((label, py))
            seen.add(_norm(py))

    roots = []
    if environ.get("WORKON_HOME"):
        roots.append(environ["WORKON_HOME"])
    roots += [os.path.join(home, ".virtualenvs"), os.path.join(home, "venvs"),
              os.path.join(home, ".venvs")]
    for root in roots:
        try:
            names = sorted(listdir(root))
        except OSError:                               # existing-but-unreadable root -> skip it
            names = []
        for name in names:
            _add(f"venv: {name}", os.path.join(root, name))

    for name in (".venv", "venv", "env"):             # project-local venvs in the current dir
        _add(f"venv: ./{name}", os.path.join(cwd, name))
    return out


def list_target_pythons(environ=None, conda_exe=None, isfile=None, listdir=None, isdir=None):
    """[(label, python_exe)] the user can install into: the running interpreter first, then the
    conda/mamba base + every env under the conda env roots. De-duplicated by path; fs lookups
    injectable for tests."""
    environ = os.environ if environ is None else environ
    isfile = isfile or os.path.isfile
    isdir = isdir or os.path.isdir
    listdir = listdir or _safe_listdir
    home = os.path.expanduser("~")
    # A PyInstaller-frozen binary's sys.executable IS the app, not a Python interpreter, so it must
    # never be offered as a scan/install target (probing it would relaunch the app). Off frozen, the
    # running interpreter is the natural default first entry.
    out = []
    seen = set()
    if not getattr(sys, "frozen", False):
        out.append(("current", sys.executable))
        seen.add(_norm(sys.executable))

    exe = conda_exe if conda_exe is not None else find_conda(environ=environ)
    roots = []
    if exe:
        base = os.path.dirname(os.path.dirname(exe))
        bpy = _env_python(base)
        # require the conda-meta marker: a which()-resolved binary at a non-standard path could
        # otherwise mislabel an unrelated python two levels up as the conda base.
        if isfile(bpy) and isdir(os.path.join(base, "conda-meta")) and _norm(bpy) not in seen:
            out.append(("conda: base", bpy))
            seen.add(_norm(bpy))
        roots.append(os.path.join(base, "envs"))
    if environ.get("MAMBA_ROOT_PREFIX"):
        roots.append(os.path.join(environ["MAMBA_ROOT_PREFIX"], "envs"))
    roots += [os.path.join(home, "micromamba", "envs"), os.path.join(home, ".conda", "envs")]

    for root in roots:
        try:
            names = sorted(listdir(root))
        except OSError:                               # unreadable envs root -> just skip it
            names = []
        for name in names:
            py = _env_python(os.path.join(root, name))
            if isfile(py) and _norm(py) not in seen:
                out.append((f"conda: {name}", py))
                seen.add(_norm(py))

    for label, py in list_venvs(environ=environ, isfile=isfile, isdir=isdir, listdir=listdir):
        if _norm(py) not in seen:                     # de-dup venvs against the conda set
            out.append((label, py))
            seen.add(_norm(py))
    return out


def find_conda(environ=None, which=None, isfile=None):
    """Return a path to a conda/mamba executable, or None. Looks past PATH into the standard
    install roots so the doctor can offer a conda env even when running from a plain venv on a
    machine where Anaconda is installed but not on PATH. All lookups are injectable for tests."""
    import shutil
    environ = os.environ if environ is None else environ
    which = shutil.which if which is None else which
    isfile = os.path.isfile if isfile is None else isfile

    for var in ("CONDA_EXE", "MAMBA_EXE"):        # already inside a conda/mamba shell
        p = environ.get(var)
        if p and isfile(p):
            return p
    for name in ("conda", "mamba", "micromamba"):  # on PATH
        p = which(name)
        if p:
            return p
    roots = []                                     # common install roots
    for base in (environ.get("USERPROFILE"), environ.get("HOME"),
                 environ.get("LOCALAPPDATA"), "C:\\ProgramData", "/opt"):
        if not base:
            continue
        for name in _CONDA_DIR_NAMES:
            roots.append(os.path.join(base, name))
    roots.append("/opt/conda")
    for root in roots:
        for rel in _CONDA_EXE_RELPATHS:
            cand = os.path.join(root, rel)
            if isfile(cand):
                return cand
    return None


def parse_conda_env_list(stdout):
    """[prefix, ...] from `conda env list --json`. Tolerant of a banner line before the JSON."""
    text = stdout or ""
    obj = None
    try:
        obj = json.loads(text)
    except Exception:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e > s:
            try:
                obj = json.loads(text[s:e + 1])
            except Exception:
                obj = None
    envs = obj.get("envs") if isinstance(obj, dict) else None
    return [str(p) for p in envs] if isinstance(envs, list) else []


def list_registered_conda_envs(conda_exe, *, runner=None):
    """[prefix] for every env conda knows about (environments.txt), including arbitrary -p prefixes
    outside the fixed roots. runner(argv) -> (rc, stdout); returns [] with no exe or no runner."""
    if not conda_exe or runner is None:
        return []
    _rc, out = runner([conda_exe, "env", "list", "--json"])
    return parse_conda_env_list(out)


def conda_prefix_for_name(conda_exe, name, *, environ=None, home=None):
    """<root>/envs/<name> - the prefix a '-n name' env resolves to. For conda/mamba the root is two up
    from the exe; for MICROMAMBA the exe can live anywhere and '-n name' resolves under
    $MAMBA_ROOT_PREFIX/envs (default ~/micromamba/envs). Mirrors the discovery roots in
    list_target_pythons so create/validate/cleanup all agree on the path."""
    environ = os.environ if environ is None else environ
    if os.path.basename(conda_exe).lower().startswith("micromamba"):
        home = os.path.expanduser("~") if home is None else home
        root = environ.get("MAMBA_ROOT_PREFIX") or os.path.join(home, "micromamba")
    else:
        root = os.path.dirname(os.path.dirname(conda_exe))
    return os.path.join(root, "envs", name)


def pick_conda_backend(conda_exe, *, environ=None, isfile=None):
    """(exe, flavor) preferring the FAST solver: micromamba > mamba > conda. If conda_exe is already a
    mamba/micromamba binary, return it. Else probe the same root's Scripts/bin (and MAMBA_EXE) for a
    real mamba/micromamba binary, preferring it over the condabin wrapper. conda_exe None -> pip."""
    if not conda_exe:
        return (None, "pip")
    environ = os.environ if environ is None else environ
    isfile = isfile or os.path.isfile
    base = os.path.basename(conda_exe).lower()
    if base.startswith("micromamba"):
        return (conda_exe, "micromamba")
    if base.startswith("mamba"):
        return (conda_exe, "mamba")
    root = os.path.dirname(os.path.dirname(conda_exe))   # <root>/{condabin,Scripts,bin}/conda...
    sub = "Scripts" if os.name == "nt" else "bin"
    ext = ".exe" if os.name == "nt" else ""
    for flavor in ("micromamba", "mamba"):
        cand = os.path.join(root, sub, flavor + ext)
        if isfile(cand):
            return (cand, flavor)
    mexe = environ.get("MAMBA_EXE")
    if mexe and isfile(mexe):
        return (mexe, "mamba")
    return (conda_exe, "conda")


def classify_target(label, python_exe, *, conda_exe=None, environ=None, isfile=None, isdir=None):
    """Pure. Derive a TargetEnv from a (label, python_exe) pair. Recover the prefix WITHOUT assuming
    the OS layout: probe dirname(python_exe) and dirname(dirname(python_exe)); the candidate with a
    conda-meta dir -> conda; else the candidate with pyvenv.cfg -> venv; else system. All fs lookups
    injectable."""
    isfile = isfile or os.path.isfile
    isdir = isdir or os.path.isdir
    d1 = os.path.dirname(python_exe)
    d2 = os.path.dirname(d1)
    prefix, kind = None, "system"
    for cand in (d1, d2):
        if isdir(os.path.join(cand, "conda-meta")):
            prefix, kind = cand, "conda"
            break
    if prefix is None:
        for cand in (d1, d2):
            if isfile(os.path.join(cand, "pyvenv.cfg")):
                prefix, kind = cand, "venv"
                break
    if prefix is None:
        prefix, kind = (d1 if os.name == "nt" else d2), "system"

    name = None
    is_base = False
    resolved_exe = None
    backend = "pip"
    if kind == "conda":
        name = label[len("conda: "):] if label.startswith("conda: ") else os.path.basename(prefix)
        # base-ness cannot be inferred from the folder name (a real base is miniconda3/anaconda3/...,
        # never literally 'base'). Mirror detect_environment: the prefix that IS the conda root is the
        # base. Root = two up from conda_exe (<root>/{bin,Scripts,condabin}/conda[.exe|.bat]).
        is_base = name == "base"
        if not is_base and conda_exe:
            root = os.path.dirname(os.path.dirname(conda_exe))
            is_base = _norm(prefix) == _norm(root)
        if is_base:
            kind = "conda-base"
        resolved_exe, backend = pick_conda_backend(conda_exe, environ=environ, isfile=isfile)
    is_shared = kind in ("conda-base", "system")
    return TargetEnv(label=label, python_exe=python_exe, kind=kind, backend=backend,
                     name=name, prefix=prefix, conda_exe=resolved_exe,
                     is_base=is_base, is_shared=is_shared)


def resolve_new_python(prefix, kind):
    """Locate the just-created interpreter (post-create validate + picker auto-select). Uses the
    SAME layout helpers as _populate_envs so the normcase(realpath()) match lands."""
    return _env_python(prefix) if str(kind).startswith("conda") else _venv_python(prefix)


def verify_python_argv(python_exe):
    """Post-create validate op (kind 'validate'). '-m pip --version' proves the interpreter runs
    AND has pip - catching the classic conda 'solved but no pip' env; usable iff rc==0 AND
    isfile(python_exe)."""
    return [python_exe, "-m", "pip", "--version"]


def target_dir_ok_for_create(path, *, exists=None, isdir=None, listdir=None):
    """(True,'') iff path does not exist OR (isdir and empty). Else (False,'pkg.dir_not_empty').
    Never merge a new env into a populated folder. Used for the venv target AND the conda -p path."""
    exists = os.path.exists if exists is None else exists
    isdir = os.path.isdir if isdir is None else isdir
    # NOT _safe_listdir here: it swallows OSError -> [] -> a populated-but-unreadable dir would look
    # empty and get approved, and `python -m venv` then clobbers it. Fail closed on OSError instead.
    listdir = os.listdir if listdir is None else listdir
    if not exists(path):
        return (True, "")
    if isdir(path):
        try:
            empty = not listdir(path)
        except OSError:
            empty = False                             # exists but unlistable -> treat as not empty
        if empty:
            return (True, "")
    return (False, "pkg.dir_not_empty")


def _is_strict_subpath(child, parent):
    """True iff normcased realpath child is strictly inside parent (not equal)."""
    c, p = _norm(child), _norm(parent)
    if not c or not p or c == p:
        return False
    return c.startswith(p + os.sep)


def can_delete_venv(target_dir, *, selected_prefix=None, running_prefix=None, base_prefix=None,
                    venv_roots=(), project_dir=None, home=None,
                    realpath=None, isfile=None, islink=None, isdir=None):
    """Pure pre-flight guard for a venv rmtree. Returns (ok, reason_key). rmtree is uncancellable,
    so this (realpath + pyvenv.cfg + not-symlink + not running/base/selected + floor + containment)
    is the REAL protection. All fs lookups injectable."""
    realpath = os.path.realpath if realpath is None else realpath
    isfile = os.path.isfile if isfile is None else isfile
    islink = os.path.islink if islink is None else islink
    isdir = os.path.isdir if isdir is None else isdir
    home = os.path.expanduser("~") if home is None else home
    if not target_dir or islink(target_dir):          # never delete THROUGH a symlink
        return (False, "pkg.not_a_venv")
    rp = realpath(target_dir)
    reason = (_not_a_venv(rp, isfile, isdir)
              or _protected_prefix(_norm(rp), realpath, running_prefix=running_prefix,
                                   base_prefix=base_prefix, selected_prefix=selected_prefix)
              or _outside_venv_roots(rp, realpath(home), venv_roots, project_dir))
    return (False, reason) if reason else (True, "")


def _not_a_venv(rp, isfile, isdir):
    """Reason key unless ``rp`` really is a venv (pyvenv.cfg) and not a conda env."""
    if not isfile(os.path.join(rp, "pyvenv.cfg")) or isdir(os.path.join(rp, "conda-meta")):
        return "pkg.not_a_venv"
    return None


def _protected_prefix(n, realpath, *, running_prefix, base_prefix, selected_prefix):
    """Reason key when normalized prefix ``n`` is the running, base or selected interpreter."""
    for prefix, reason in ((running_prefix, "pkg.cannot_delete_running"),
                           (base_prefix, "pkg.cannot_delete_base"),
                           (selected_prefix, "pkg.cannot_delete_active")):
        if prefix and _norm(realpath(prefix)) == n:
            return reason
    return None


def _outside_venv_roots(rp, home_real, venv_roots, project_dir):
    """Reason key unless ``rp`` sits strictly inside a known venv root or the project folder.
    Never home or a filesystem root; with no root to check against it fails closed."""
    if _norm(rp) == _norm(home_real) or os.path.dirname(rp) == rp:
        return "pkg.not_a_venv"
    roots = [*(venv_roots or ()), *([project_dir] if project_dir else [])]
    if not any(_is_strict_subpath(rp, r) for r in roots):
        return "pkg.not_a_venv"
    return None


def can_delete_conda(prefix, name, *, conda_root=None, selected_prefix=None, running_prefix=None,
                     realpath=None, isdir=None):
    """Pure guard blocking base/root/active/non-env conda targets BEFORE conda_env_remove_argv is
    built. Deletion executes via `conda env remove`, never rmtree. Returns (ok, reason_key)."""
    realpath = os.path.realpath if realpath is None else realpath
    isdir = os.path.isdir if isdir is None else isdir
    if (name or "").strip().lower() in ("base", "root"):
        return (False, "pkg.cannot_delete_base")
    if not prefix:
        return (False, "pkg.not_a_conda_env")
    rp = realpath(prefix)
    n = _norm(rp)
    if conda_root and _norm(realpath(conda_root)) == n:
        return (False, "pkg.cannot_delete_base")
    if not isdir(os.path.join(rp, "conda-meta")):
        return (False, "pkg.not_a_conda_env")
    if not running_prefix:                     # no active-env context to prove this isn't it
        return (False, "pkg.cannot_delete_running")     # -> fail closed, do not fall through
    if running_prefix and _norm(realpath(running_prefix)) == n:
        return (False, "pkg.cannot_delete_running")
    if selected_prefix and _norm(realpath(selected_prefix)) == n:
        return (False, "pkg.cannot_delete_active")
    return (True, "")
