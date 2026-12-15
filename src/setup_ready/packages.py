"""Pure helpers for the doctor GUI's general package manager: pip argv builders, pip-list JSON
parsing, a curated common-package list, and pip-spec validation. No subprocess here - the GUI runs
the argv off the UI thread - so this stays unit-testable.
"""
from __future__ import annotations

import json
import os
import re

# Curated "common packages" checklist, grouped into categories. Each category is
# (i18n_key, [(name, one-line description)]); the GUI renders a header per category. The i18n key
# resolves via i18n.tr("pkg.cat.<...>"), with an English fallback baked into the strings table.
CURATED_CATEGORIES = [
    ("pkg.cat.data", [
        ("numpy", "numerical arrays"),
        ("scipy", "scientific computing"),
        ("pandas", "data frames"),
        ("polars", "fast data frames"),
    ]),
    ("pkg.cat.ml", [
        ("scikit-learn", "classic ML"),
        ("torch", "PyTorch (deep learning)"),
        ("onnxruntime", "ONNX inference (CPU)"),
        ("onnx", "ONNX model format"),
        ("transformers", "pretrained models"),
        ("xgboost", "gradient boosting"),
    ]),
    ("pkg.cat.vision", [
        ("opencv-python", "computer vision"),
        ("mediapipe", "pose / hand tracking"),
        ("pillow", "image I/O"),
        ("albumentations", "image augmentation"),
        ("imageio", "image / video I/O"),
    ]),
    ("pkg.cat.plot", [
        ("matplotlib", "plotting"),
        ("seaborn", "statistical plots"),
        ("plotly", "interactive plots"),
    ]),
    ("pkg.cat.web", [
        ("requests", "HTTP client"),
        ("httpx", "async HTTP client"),
        ("fastapi", "web API framework"),
        ("uvicorn", "ASGI server"),
        ("flask", "web microframework"),
    ]),
    ("pkg.cat.dev", [
        ("pytest", "testing"),
        ("ruff", "fast linter"),
        ("black", "code formatter"),
        ("mypy", "static type checker"),
        ("rich", "pretty terminal output"),
        ("tqdm", "progress bars"),
    ]),
    ("pkg.cat.notebook", [
        ("jupyter", "notebooks"),
        ("ipykernel", "Jupyter kernel"),
        ("notebook", "classic notebook UI"),
    ]),
]

# Flat (name, desc) list of every curated package, in category order. Back-compat for callers that
# want a single sequence.
CURATED = [item for _cat, items in CURATED_CATEGORIES for item in items]

# name / extras / version-specifier. The name must START alphanumeric (as PyPI names do), which
# also rejects a leading '-' (pip flag) and bare '.'/'..' (a local-directory install).
_SPEC_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?([<>=!~][^;\s]*)?$")

PIP, CONDA, MAMBA, MICROMAMBA = "pip", "conda", "mamba", "micromamba"

# conda spec: optional 'channel::', a name starting alphanumeric, then up to two
# '=ver'/'=ver=build' or PEP-440-ish operator clauses. Rejects flags and shell/space chars.
_CONDA_SPEC_RE = re.compile(
    r"^([A-Za-z0-9_.-]+::)?[A-Za-z0-9][A-Za-z0-9._-]*"
    r"(([<>=!~]=?|=)[^;\s]*){0,2}$")
_ENV_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_PYVER_RE = re.compile(r"^\d+\.\d+(\.\d+)?$")


def valid_conda_spec(spec):
    """True for a safe conda install spec (name, name=ver, name=ver=build, chan::name, name>=1.2).
    Rejects empty, flag-like (leading '-'), and shell/whitespace-laden strings."""
    s = (spec or "").strip()
    if not s or s.startswith("-"):
        return False
    return bool(_CONDA_SPEC_RE.match(s))


def valid_env_name(name):
    """True for a safe conda env name; rejects the reserved base/root and shell/space chars."""
    s = (name or "").strip()
    if not s or s.lower() in ("base", "root"):
        return False
    return bool(_ENV_NAME_RE.match(s))


def valid_python_version(v):
    """True for a 'X.Y' or 'X.Y.Z' version string (never interpolate free text into python=<ver>)."""
    return bool(_PYVER_RE.match((v or "").strip()))


def venv_create_argv(base_python, target_dir, *, system_site=False, upgrade_deps=False,
                     with_pip=True):
    """`base_python -m venv [flags] target_dir`. base_python must be a resolved interpreter path
    (never the literal 'python') and a DIFFERENT interpreter than the target; the GUI guards that.
    --upgrade-deps is 3.9+ only (guard/degrade if base is 3.8). target_dir is always LAST."""
    argv = [base_python, "-m", "venv"]
    if system_site:
        argv.append("--system-site-packages")
    if upgrade_deps:
        argv.append("--upgrade-deps")
    if not with_pip:
        argv.append("--without-pip")
    argv.append(target_dir)
    return argv


# general pip options: --disable-pip-version-check silences the "[notice] A new release of pip..."
# banner that pip otherwise prints (to stderr, merged into our capture) and which would corrupt
# the --format=json output.
def _pip(python_exe):
    return [python_exe, "-m", "pip", "--disable-pip-version-check"]


def pip_list_argv(python_exe):
    return _pip(python_exe) + ["list", "--format=json"]


# What is installed, read with the stdlib inside the target: works without pip (a uv-made venv has
# none) and is faster than `pip list`. The first distribution of a name on sys.path wins, as on
# import. One JSON line in `pip list --format=json` shape, so parse_pip_list reads both.
_DIST_LIST = (
    "import importlib.metadata as m, json, re\n"
    "seen = {}\n"
    "for d in m.distributions():\n"
    "    n = d.metadata['Name']\n"
    "    if n and re.sub(r'[-_.]+', '-', n).lower() not in seen:\n"
    "        seen[re.sub(r'[-_.]+', '-', n).lower()] = {'name': n, 'version': d.version}\n"
    "print(json.dumps(sorted(seen.values(), key=lambda r: r['name'].lower())))\n")


def dist_list_argv(python_exe):
    return [python_exe, "-c", _DIST_LIST]


def ensurepip_argv(python_exe):
    return [python_exe, "-m", "ensurepip", "--upgrade"]


def pip_install_argv(python_exe, specs, upgrade=False):
    argv = _pip(python_exe) + ["install"]
    if upgrade:
        argv.append("--upgrade")
    return argv + list(specs)


def pip_uninstall_argv(python_exe, names):
    return _pip(python_exe) + ["uninstall", "-y", *names]


def pip_freeze_argv(python_exe):
    return _pip(python_exe) + ["freeze"]


def pip_install_req_argv(python_exe, req_path):
    return _pip(python_exe) + ["install", "-r", req_path]


def pip_outdated_argv(python_exe):
    return _pip(python_exe) + ["list", "--outdated", "--format=json"]


def pip_check_argv(python_exe):
    return _pip(python_exe) + ["check"]


def pip_show_argv(python_exe, name):
    return _pip(python_exe) + ["show", name]


def pip_cache_info_argv(python_exe):
    return _pip(python_exe) + ["cache", "info"]


def pip_cache_purge_argv(python_exe):
    return _pip(python_exe) + ["cache", "purge"]


def _conda(conda_exe):
    return [conda_exe]


def _env_flag(name=None, prefix=None):
    if prefix:
        return ["--prefix", prefix]
    if name:
        return ["--name", name]
    raise ValueError("need name or prefix")


def _channels(channels=("conda-forge",), override=True):
    argv = []
    if override:                                  # dodge the defaults-channel ToS prompt/hang
        argv.append("--override-channels")
    for c in channels or ():
        argv += ["--channel", c]
    return argv


def conda_list_argv(conda_exe, *, name=None, prefix=None):
    return _conda(conda_exe) + ["list", *_env_flag(name, prefix), "--json"]


def conda_install_argv(conda_exe, specs, *, name=None, prefix=None,
                       channels=("conda-forge",), override_channels=True,
                       dry_run=False, no_deps=False, json=True):
    argv = _conda(conda_exe) + ["install", *_env_flag(name, prefix), "--yes"]
    if json:
        argv.append("--json")
    if dry_run:
        argv.append("--dry-run")
    if no_deps:
        argv.append("--no-deps")
    argv += _channels(channels, override_channels)
    return argv + list(specs)


def conda_remove_argv(conda_exe, names, *, name=None, prefix=None, json=True, dry_run=False):
    argv = _conda(conda_exe) + ["remove", *_env_flag(name, prefix), "--yes"]   # NOT "uninstall"
    if json:
        argv.append("--json")
    if dry_run:
        argv.append("--dry-run")
    return argv + list(names)


def conda_update_argv(conda_exe, names=None, *, name=None, prefix=None, all=False,
                      channels=("conda-forge",), override_channels=True, json=True, dry_run=False):
    argv = _conda(conda_exe) + ["update", *_env_flag(name, prefix), "--yes"]   # "upgrade" is an alias
    if json:
        argv.append("--json")
    if dry_run:
        argv.append("--dry-run")
    argv += _channels(channels, override_channels)
    if all:
        argv.append("--all")
    return argv + list(names or [])


def conda_create_argv(conda_exe, *, name=None, prefix=None, python=None, specs=(),
                      clone=None, channels=("conda-forge",), override_channels=True, json=True):
    """`conda create` for a named (-n) or prefix (-p) env. ALWAYS pins python=<ver> (else the env
    has no interpreter); the caller MUST include 'pip' in specs (conda-forge python has no pip dep).
    clone=<src> short-circuits: no channels/python/specs (passing them alongside --clone errors).
    python is pre-validated by valid_python_version - never interpolate free text here."""
    argv = _conda(conda_exe) + ["create", *_env_flag(name, prefix), "--yes"]
    if json:
        argv.append("--json")
    if clone:
        return argv + ["--clone", clone]
    argv += _channels(channels, override_channels)
    if python:
        argv.append(f"python={python}")
    return argv + list(specs)


def conda_env_remove_argv(conda_exe, *, name=None, prefix=None, json=True):
    """`conda env remove` - removes files AND unregisters the prefix from environments.txt. This is
    the ONLY sanctioned conda-delete path (never shutil.rmtree a conda prefix). Judge output with
    conda_result_ok, not rc."""
    argv = _conda(conda_exe) + ["env", "remove", *_env_flag(name, prefix), "--yes"]
    if json:
        argv.append("--json")
    return argv


def conda_env_export_argv(conda_exe, *, name=None, prefix=None, from_history=False, no_builds=True):
    """`conda env export` -> YAML on stdout. Read-only: no --yes, no --json (never parse via
    _last_json). no_builds default True strips =build hashes for portability. from_history exports
    ONLY explicit conda specs and DROPS pip-installed packages - the GUI warns on that."""
    argv = _conda(conda_exe) + ["env", "export", *_env_flag(name, prefix)]
    if from_history:
        argv.append("--from-history")
    if no_builds:
        argv.append("--no-builds")
    return argv


def conda_env_create_file_argv(conda_exe, env_file, *, name=None, prefix=None):
    """`conda env create --file env.yml`. name/prefix optional (YAML carries its own name; -n/-p
    overrides it). Errors if the target env already exists -> the GUI routes existing envs to
    conda_env_update_argv. Success is judged by rc + post-create validate, not a --json result."""
    argv = _conda(conda_exe) + ["env", "create", "--file", env_file]
    if name or prefix:
        argv += _env_flag(name, prefix)
    return argv


def conda_env_update_argv(conda_exe, env_file, *, name=None, prefix=None, prune=False):
    """`conda env update --file env.yml`. --prune (DESTRUCTIVE: removes every package not in the
    YAML) appears ONLY when explicitly asked; default prune=False. The GUI gates prune behind an
    explicit confirm (env update has no reliable --dry-run/--json on many conda versions)."""
    argv = _conda(conda_exe) + ["env", "update", "--file", env_file, *_env_flag(name, prefix)]
    if prune:
        argv.append("--prune")
    return argv


_FREEZE_REQ_RE = re.compile(r"^[A-Za-z0-9._-]+\s*(==|>=|<=|~=|!=|===).+$")
_BARE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def extract_yaml_body(text):
    """Return the environment.yml body from a RAW captured `conda env export` stream. The stream
    begins with the _stream `"$ <cmd>"` echo and may carry conda ToS/banner/stderr lines (stderr is
    merged into stdout), so writing `text` verbatim corrupts the file. Keep everything from the
    first line matching ^(name|channels|dependencies): onward. `""` if no YAML body is found."""
    lines = text.splitlines()
    start = None
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith(("name:", "channels:", "dependencies:")):
            start = i
            break
    if start is None:
        return ""
    return "\n".join(lines[start:]).rstrip() + "\n"


def extract_freeze_body(text):
    """Return the requirements body from a RAW captured `pip freeze` stream, dropping the
    `"$ <cmd>"` echo, pip `[notice]`/`WARNING`/`ERROR` banners, blank lines, and stray flags.
    Keeps `-e ...`/editable lines, `name @ url` / `name @ file://...` lines, `name==ver` (and other
    PEP 440 operators), and bare `name`. `""` when nothing requirement-shaped remains."""
    out = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("$ "):                       # PkgWorker command echo
            continue
        if s.startswith("-e "):                       # editable / VCS install
            out.append(s)
            continue
        if s.startswith("-"):                         # other pip flags/notes -> drop
            continue
        if s.startswith(("[notice]", "WARNING", "ERROR", "error:", "You are using")):
            continue
        if " @ " in s or _FREEZE_REQ_RE.match(s) or _BARE_NAME_RE.match(s):
            out.append(s)
    return ("\n".join(out) + "\n") if out else ""


def freeze_has_unportable_lines(body):
    """True when a freeze body pins something a fresh venv may not reproduce: editable (-e) or VCS
    installs, ``name @ url`` direct references, or local wheel files."""
    return any(ln.strip().startswith(("-e ", "git+", "hg+", "svn+"))
               or " @ " in ln or ln.strip().endswith(".whl")
               for ln in body.splitlines())


def conda_search_argv(conda_exe, query, *, channels=("conda-forge",), override_channels=True):
    # read-only, hits the network; NO env flag (search targets channels, not an env)
    return _conda(conda_exe) + ["search", "--json", *_channels(channels, override_channels), query]


def conda_clean_argv(conda_exe, *, all=True, tarballs=False, index_cache=False,
                     dry_run=False, json=True):
    argv = _conda(conda_exe) + ["clean"]
    if all:
        argv.append("--all")
    if tarballs:
        argv.append("--tarballs")
    if index_cache:
        argv.append("--index-cache")
    if dry_run:
        argv.append("--dry-run")                  # preview: --dry-run implies no prompt
    else:
        argv.append("--yes")                      # actually removing files
    if json:
        argv.append("--json")
    return argv


def is_micromamba(exe):
    """micromamba's `run` streams natively and rejects conda's --no-capture-output flag."""
    return "micromamba" in os.path.basename(exe or "").lower()


def conda_run_pip_argv(conda_exe, pip_args, *, name=None, prefix=None, micromamba=False):
    """Run pip INSIDE a conda env via `conda run`. Classic conda/mamba need --no-capture-output so
    pip output streams live; micromamba's run streams natively and REJECTS the flag."""
    run = _conda(conda_exe) + ["run"]
    if not micromamba:
        run.append("--no-capture-output")
    return run + _env_flag(name, prefix) + ["python", "-m", "pip",
                                            "--disable-pip-version-check", *pip_args]


def parse_pip_list(stdout):
    """Return [{"name","version"}] from ``pip list --format=json`` output. The JSON array is one
    line; other lines (warnings, a stray '[notice] ...' banner) are ignored - a naive
    first-'['/last-']' span would swallow a trailing '[notice]' and break json.loads."""
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("["):
            continue
        try:
            data = json.loads(line)
        except Exception:
            continue
        if isinstance(data, list):
            return [{"name": str(d["name"]), "version": str(d.get("version", ""))}
                    for d in data if isinstance(d, dict) and "name" in d]
    return []


def installed_versions(pip_list):
    """{name.lower(): version} for quick 'is it installed / what version' lookup."""
    return {p["name"].lower(): p["version"] for p in pip_list}


def parse_pip_show(stdout):
    """Parse ``pip show <name>`` RFC822-ish 'Key: value' output into a dict keyed by the lower-cased
    field name (version, summary, requires, required-by, location, home-page, ...). Continuation
    lines (indented) are appended to the previous field. Unknown/blank lines are ignored."""
    out = {}
    key = None
    for line in (stdout or "").splitlines():
        if not line.strip():
            continue
        if line[:1].isspace() and key is not None:      # continuation of the previous field
            out[key] += " " + line.strip()
            continue
        if ":" in line:
            k, _, v = line.partition(":")
            key = k.strip().lower()
            out[key] = v.strip()
    return out


def show_requires(show):
    """[dep, ...] from a parse_pip_show dict's 'requires' (comma-separated, '' -> [])."""
    raw = (show or {}).get("requires", "")
    return [d.strip() for d in raw.split(",") if d.strip()]


def _iter_json_values(text):
    """Yield every top-level JSON value in text, skipping non-JSON prefixes/banners. Uses raw_decode
    so a multi-line pretty-printed object/array is consumed whole. conda --json interleaves
    newline-delimited progress objects, merged stderr, and ToS/plugin banners; this walks past them."""
    dec = json.JSONDecoder()
    i, n = 0, len(text or "")
    while i < n:
        while i < n and text[i] not in "{[":
            i += 1
        if i >= n:
            return
        try:
            val, end = dec.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        yield val
        i = end


def _last_json(stdout):
    """The last/outermost complete JSON value in stdout, or None. The meaningful conda result is the
    FINAL document (after progress objects and banner lines)."""
    last = None
    for v in _iter_json_values(stdout or ""):
        last = v
    return last


def parse_conda_list(stdout):
    """[{name,version,build,channel,is_pip}] from `conda list --json` (a JSON array, tolerant of
    banner/stderr lines). is_pip == channel=='pypi' flags a pip-installed pkg inside a conda env."""
    rows = None
    for v in _iter_json_values(stdout or ""):
        if isinstance(v, list):
            rows = v
    if rows is None:
        return []
    out = []
    for d in rows:
        if not isinstance(d, dict) or "name" not in d:
            continue
        chan = str(d.get("channel", ""))
        out.append({"name": str(d["name"]), "version": str(d.get("version", "")),
                    "build": str(d.get("build_string", d.get("build", ""))),
                    "channel": chan, "is_pip": chan == "pypi"})
    return out


def parse_conda_result(stdout):
    """The final result object {success, message|error, exception_name, actions:{LINK,UNLINK,FETCH}}
    from install/remove/update/create --json, or None if none parseable."""
    result = None
    for v in _iter_json_values(stdout or ""):
        if isinstance(v, dict):
            result = v
    return result


def conda_result_ok(obj):
    """True iff obj is a dict whose 'success' is True. Never trust rc alone for conda."""
    return isinstance(obj, dict) and obj.get("success") is True


def parse_conda_search(stdout):
    """{name: [{version,build,channel}]} from `conda search --json`, or {} on a
    PackagesNotFoundError (non-zero exit + {error, exception_name})."""
    obj = _last_json(stdout or "")
    if not isinstance(obj, dict) or "error" in obj or "exception_name" in obj:
        return {}
    out = {}
    for name, recs in obj.items():
        if isinstance(recs, list):
            out[name] = [{"version": str(r.get("version", "")), "build": str(r.get("build", "")),
                          "channel": str(r.get("channel", ""))} for r in recs if isinstance(r, dict)]
    return out


def parse_conda_dry_run(obj):
    """(links, unlinks) as 'name-version' lists from a result's actions.LINK/UNLINK, for the
    'this will install/downgrade/remove ...' preview before applying."""
    actions = (obj or {}).get("actions") or {}

    def nv(items):
        out = []
        for it in items or []:
            if isinstance(it, dict):
                out.append("{}-{}".format(it.get("name", ""), it.get("version", "")))
            else:
                out.append(str(it))              # conda may emit "name-version-build" strings
        return out

    return nv(actions.get("LINK")), nv(actions.get("UNLINK"))


def has_pip_packages(rows):
    """True if any parse_conda_list row is pip-installed - drives the 'mixed env' warning."""
    return any(r.get("is_pip") for r in rows or [])


def conda_list_to_pip_rows(rows):
    """Map parse_conda_list rows to the {name,version} shape parse_pip_list returns, so the installed
    table, installed_versions(), and the curated version labels consume one uniform row type."""
    return [{"name": r["name"], "version": r["version"]} for r in rows or []]


def filter_rows(rows, query):
    """Case-insensitive substring filter over [{"name","version"}] by name. Blank query -> all."""
    q = (query or "").strip().lower()
    if not q:
        return list(rows)
    return [r for r in rows if q in str(r.get("name", "")).lower()]


def pypi_info_url(name):
    """The PyPI JSON API URL for an exact package name. Caller fetches it (off the UI thread)."""
    return f"https://pypi.org/pypi/{name}/json"


def pypi_search_url(query):
    """The human PyPI search page - opened in a browser (PyPI has no programmatic fuzzy search)."""
    from urllib.parse import quote_plus
    return "https://pypi.org/search/?q={}".format(quote_plus((query or "").strip()))


def parse_pypi_info(json_text):
    """{name, version, summary, home_page} from a PyPI /pypi/<name>/json body, or None if the text
    is not the expected JSON object (e.g. a 404 page)."""
    try:
        data = json.loads(json_text)
        info = data["info"]
    except Exception:
        return None
    if not isinstance(info, dict):
        return None
    return {
        "name": str(info.get("name", "")),
        "version": str(info.get("version", "")),
        "summary": str(info.get("summary") or ""),
        "home_page": str(info.get("home_page") or info.get("project_url") or ""),
    }


def valid_spec(spec):
    """True for a safe pip install spec (name, name==ver, name[extra], a>=1,<2); rejects empty,
    flag-like (leading '-'), and shell/whitespace-laden strings."""
    s = (spec or "").strip()
    if not s or s.startswith("-"):
        return False
    return bool(_SPEC_RE.match(s))
