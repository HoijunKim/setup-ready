"""Tests for the package-manager pure helpers + target-env discovery."""
import os

import pytest

from setup_ready import envtype, packages


def test_pip_argv_builders():
    base = ["PY", "-m", "pip", "--disable-pip-version-check"]              # silences the banner
    assert packages.pip_list_argv("PY") == base + ["list", "--format=json"]
    assert packages.pip_install_argv("PY", ["a", "b"]) == base + ["install", "a", "b"]
    assert packages.pip_install_argv("PY", ["a"], upgrade=True) == base + ["install", "--upgrade", "a"]
    assert packages.pip_uninstall_argv("PY", ["a"]) == base + ["uninstall", "-y", "a"]


def test_parse_pip_list_ignores_notice_banner():
    # pip prints a bracketed [notice] upgrade banner after the JSON - it must NOT break parsing
    out = ('[{"name": "numpy", "version": "2.5.0"}, {"name": "pip", "version": "23.0"}]\n'
           '\n[notice] A new release of pip is available: 23.0 -> 24.0\n'
           '[notice] To update, run: python -m pip install --upgrade pip\n')
    assert packages.parse_pip_list(out) == [{"name": "numpy", "version": "2.5.0"},
                                            {"name": "pip", "version": "23.0"}]
    assert packages.parse_pip_list("WARNING: x\n[{\"name\": \"a\", \"version\": \"1\"}]\n") == \
        [{"name": "a", "version": "1"}]
    assert packages.parse_pip_list("no json here") == []
    assert packages.parse_pip_list("[notice] only a notice") == []


def test_installed_versions():
    v = packages.installed_versions([{"name": "NumPy", "version": "2.5"}])
    assert v == {"numpy": "2.5"}


def test_valid_spec():
    for good in ("numpy", "numpy==2.1", "pkg[extra]", "a>=1,<2", "opencv-python", "torch~=2.0"):
        assert packages.valid_spec(good), good
    for bad in ("", "  ", "-U", "--index-url x", "a b", "; rm -rf", "pkg name",
                ".", "..", "./pkg", "../x", ".hidden"):
        assert not packages.valid_spec(bad), bad


def test_curated_shape():
    assert packages.CURATED and all(len(x) == 2 and x[0] and x[1] for x in packages.CURATED)


def test_curated_categories_shape_and_flat_alias():
    cats = packages.CURATED_CATEGORIES
    assert cats and all(key and isinstance(items, list) and items for key, items in cats)
    assert all(len(it) == 2 and it[0] and it[1] for _k, items in cats for it in items)
    # the flat CURATED alias is exactly every category's items in order
    flat = [it for _k, items in cats for it in items]
    assert flat == packages.CURATED
    names = [n for n, _d in packages.CURATED]
    assert len(names) == len(set(names))                 # no duplicate package across categories


def test_new_pip_argv_builders():
    base = ["PY", "-m", "pip", "--disable-pip-version-check"]
    assert packages.pip_freeze_argv("PY") == base + ["freeze"]
    assert packages.pip_install_req_argv("PY", "reqs.txt") == base + ["install", "-r", "reqs.txt"]
    assert packages.pip_outdated_argv("PY") == base + ["list", "--outdated", "--format=json"]
    assert packages.pip_check_argv("PY") == base + ["check"]
    assert packages.pip_show_argv("PY", "numpy") == base + ["show", "numpy"]
    assert packages.pip_cache_info_argv("PY") == base + ["cache", "info"]
    assert packages.pip_cache_purge_argv("PY") == base + ["cache", "purge"]


def test_parse_pip_show_and_requires():
    out = ("Name: numpy\nVersion: 2.5.0\nSummary: Fundamental package\n"
           "Home-page: https://numpy.org\nLocation: /site-packages\n"
           "Requires: \nRequired-by: scipy, pandas\n")
    show = packages.parse_pip_show(out)
    assert show["name"] == "numpy" and show["version"] == "2.5.0"
    assert show["required-by"] == "scipy, pandas"
    assert packages.show_requires(show) == []            # empty Requires -> no deps
    out2 = "Name: scipy\nRequires: numpy, pybind11\n"
    assert packages.show_requires(packages.parse_pip_show(out2)) == ["numpy", "pybind11"]


def test_parse_pip_show_continuation_lines():
    out = "Name: pkg\nClassifiers: A\n    B\n    C\nVersion: 1.0\n"
    show = packages.parse_pip_show(out)
    assert show["classifiers"] == "A B C"                 # indented continuation folded in
    assert show["version"] == "1.0"


def test_filter_rows():
    rows = [{"name": "numpy", "version": "2"}, {"name": "pandas", "version": "2"},
            {"name": "scipy", "version": "1"}]
    assert packages.filter_rows(rows, "") == rows
    assert [r["name"] for r in packages.filter_rows(rows, "pa")] == ["pandas"]
    # "PY" -> "py" is a substring of numpy and scipy (case-insensitive)
    assert [r["name"] for r in packages.filter_rows(rows, "PY")] == ["numpy", "scipy"]
    assert [r["name"] for r in packages.filter_rows(rows, "zzz")] == []     # true miss
    assert [r["name"] for r in packages.filter_rows(rows, "p")] == ["numpy", "pandas", "scipy"]


def test_pypi_helpers():
    assert packages.pypi_info_url("httpx") == "https://pypi.org/pypi/httpx/json"
    assert packages.pypi_search_url("a b") == "https://pypi.org/search/?q=a+b"
    body = ('{"info": {"name": "httpx", "version": "0.27.0", "summary": "HTTP client",'
            ' "home_page": "https://x"}}')
    assert packages.parse_pypi_info(body) == {"name": "httpx", "version": "0.27.0",
                                              "summary": "HTTP client", "home_page": "https://x"}
    assert packages.parse_pypi_info("<html>404</html>") is None     # not JSON -> None
    assert packages.parse_pypi_info('{"info": 5}') is None          # info not a dict -> None


def test_list_target_pythons_includes_current_and_conda_envs():
    conda = os.path.join("/opt/conda", "bin", "conda")   # -> base /opt/conda, envs /opt/conda/envs
    envs_root = os.path.join("/opt/conda", "envs")
    envs = {envs_root: ["foo", "bar"]}

    def fake_listdir(p):
        return envs.get(p, [])

    def fake_isfile(p):
        # the conda base python + the two env pythons "exist" (the .venv 'current' does not)
        return "conda" in p and p.endswith(("python", "python.exe"))

    got = envtype.list_target_pythons(environ={}, conda_exe=conda,
                                      isfile=fake_isfile, listdir=fake_listdir,
                                      isdir=lambda p: p.endswith("conda-meta"))  # base marker
    labels = [lbl for lbl, _py in got]
    assert labels[0] == "current"                        # running interpreter first
    assert "conda: base" in labels
    assert "conda: foo" in labels and "conda: bar" in labels
    assert len({py for _l, py in got}) == len(got)       # de-duplicated


def test_list_venvs_scans_workon_home_and_project_dir():
    proj = os.path.join("/work", "proj")
    workon = os.path.join("/home", "wh", "envs")
    dirs = {workon: ["ml", "web"]}                        # WORKON_HOME has two venvs

    def fake_listdir(p):
        return dirs.get(p, [])

    def fake_isfile(p):
        # pyvenv.cfg markers + the venv python for: workon/ml, workon/web, and proj/.venv
        if p.endswith("pyvenv.cfg"):
            return (workon in p) or (os.path.join(proj, ".venv") in p)
        if p.endswith(("python", "python.exe")):
            return (workon in p) or (os.path.join(proj, ".venv") in p)
        return False

    got = envtype.list_venvs(environ={"WORKON_HOME": workon}, isfile=fake_isfile,
                             isdir=lambda p: True, listdir=fake_listdir, cwd=proj)
    labels = [lbl for lbl, _py in got]
    assert "venv: ml" in labels and "venv: web" in labels
    assert "venv: ./.venv" in labels                      # project-local venv picked up
    assert len({py for _l, py in got}) == len(got)        # de-duplicated


def test_list_venvs_requires_pyvenv_cfg_marker():
    # a plain directory with a python but NO pyvenv.cfg is NOT a venv
    def fake_isfile(p):
        return p.endswith(("python", "python.exe"))       # python exists, marker does not

    got = envtype.list_venvs(environ={"WORKON_HOME": "/envs"}, isfile=fake_isfile,
                             isdir=lambda p: True, listdir=lambda p: ["notavenv"],
                             cwd="/nowhere")
    assert got == []                                       # rejected without the marker


def test_list_target_pythons_appends_venvs_after_conda(monkeypatch):
    # list_target_pythons should include venvs (via list_venvs) after the conda entries
    monkeypatch.setattr(envtype, "list_venvs",
                        lambda **kw: [("venv: ml", os.path.join("/venvs", "ml", "bin", "python"))])
    got = envtype.list_target_pythons(environ={}, conda_exe=None, isfile=lambda p: False,
                                      listdir=lambda p: [], isdir=lambda p: False)
    labels = [lbl for lbl, _py in got]
    assert labels[0] == "current"
    assert "venv: ml" in labels


def test_list_target_pythons_survives_unreadable_envs_root():
    def boom(p):
        raise PermissionError(p)                          # an existing-but-unreadable envs dir

    got = envtype.list_target_pythons(environ={}, conda_exe=None, isfile=lambda p: False,
                                      listdir=boom, isdir=lambda p: False)
    assert got and got[0][0] == "current"                 # does not crash - default listdir guards


def test_valid_conda_spec():
    for good in ("numpy", "numpy=1.26", "numpy=1.26=py312_0", "conda-forge::numpy",
                 "numpy>=1.20", "scikit-learn"):
        assert packages.valid_conda_spec(good), good
    for bad in ("", "  ", "-U", "--all", "a b", "; rm -rf", "numpy;1"):
        assert not packages.valid_conda_spec(bad), bad


def test_valid_env_name():
    for good in ("myenv", "env-1", "a.b_c", "kinelabel-label"):
        assert packages.valid_env_name(good), good
    for bad in ("", "base", "root", "BASE", "a b", "-x", "a/b"):
        assert not packages.valid_env_name(bad), bad


def test_valid_python_version():
    for good in ("3.12", "3.12.4", "3.9"):
        assert packages.valid_python_version(good), good
    for bad in ("", "3", "3.x", "py3.12", "3.12;rm", "3.12.4.1"):
        assert not packages.valid_python_version(bad), bad


def test_venv_create_argv():
    assert packages.venv_create_argv("PY", "/e") == ["PY", "-m", "venv", "/e"]
    assert packages.venv_create_argv("PY", "/e", system_site=True, upgrade_deps=True) == [
        "PY", "-m", "venv", "--system-site-packages", "--upgrade-deps", "/e"]
    assert packages.venv_create_argv("PY", "/e", with_pip=False) == [
        "PY", "-m", "venv", "--without-pip", "/e"]
    # target dir is always LAST, never in a flag slot
    argv = packages.venv_create_argv("PY", "/tmp/x", system_site=True)
    assert argv[-1] == "/tmp/x"


def test_conda_create_argv_pins_python_and_channels():
    from setup_ready import packages
    argv = packages.conda_create_argv("C", name="dev", python="3.12", specs=["pip"])
    assert argv[:3] == ["C", "create", "--name"]
    assert "dev" in argv and "--yes" in argv and "--json" in argv
    assert "--override-channels" in argv and "conda-forge" in argv
    assert "python=3.12" in argv and argv[-1] == "pip"


def test_conda_create_argv_prefix_flag():
    from setup_ready import packages
    argv = packages.conda_create_argv("C", prefix="/p", python="3.11")
    assert "--prefix" in argv and "/p" in argv and "--name" not in argv


def test_conda_create_argv_clone_short_circuits():
    from setup_ready import packages
    argv = packages.conda_create_argv("C", name="copy", clone="src",
                                      python="3.12", specs=["pip"], channels=("x",))
    assert argv == ["C", "create", "--name", "copy", "--yes", "--json", "--clone", "src"]
    assert "python=3.12" not in argv and "--channel" not in argv and "pip" not in argv


def test_conda_read_argv():
    assert packages.conda_list_argv("C", prefix="/e") == ["C", "list", "--prefix", "/e", "--json"]
    assert packages.conda_list_argv("C", name="dev") == ["C", "list", "--name", "dev", "--json"]
    assert packages.conda_search_argv("C", "numpy") == [
        "C", "search", "--json", "--override-channels", "--channel", "conda-forge", "numpy"]
    # search never targets an env
    assert "--prefix" not in packages.conda_search_argv("C", "numpy")


def test_conda_mutate_argv():
    inst = packages.conda_install_argv("C", ["numpy"], prefix="/e")
    assert inst == ["C", "install", "--prefix", "/e", "--yes", "--json",
                    "--override-channels", "--channel", "conda-forge", "numpy"]
    # remove is "remove", NOT "uninstall"
    rem = packages.conda_remove_argv("C", ["numpy"], name="dev")
    assert rem == ["C", "remove", "--name", "dev", "--yes", "--json", "numpy"]
    # update --all takes no names
    upd = packages.conda_update_argv("C", prefix="/e", all=True)
    assert upd[:6] == ["C", "update", "--prefix", "/e", "--yes", "--json"]
    assert "--all" in upd
    # dry-run + no-deps flags
    dr = packages.conda_install_argv("C", ["a"], name="d", dry_run=True, no_deps=True)
    assert "--dry-run" in dr and "--no-deps" in dr
    # custom channels + override off
    ch = packages.conda_install_argv("C", ["a"], name="d",
                                     channels=("bioconda", "conda-forge"), override_channels=False)
    assert "--override-channels" not in ch
    assert ch.count("--channel") == 2


def test_conda_clean_and_run_pip_argv():
    assert packages.conda_clean_argv("C", dry_run=True) == ["C", "clean", "--all", "--dry-run", "--json"]
    assert packages.conda_clean_argv("C") == ["C", "clean", "--all", "--yes", "--json"]
    # conda run pip: classic conda needs --no-capture-output so pip streams; micromamba rejects it
    r = packages.conda_run_pip_argv("C", ["install", "x"], name="dev")
    assert r == ["C", "run", "--no-capture-output", "--name", "dev",
                 "python", "-m", "pip", "--disable-pip-version-check", "install", "x"]
    rm = packages.conda_run_pip_argv("C", ["install", "x"], name="dev", micromamba=True)
    assert "--no-capture-output" not in rm


def test_conda_env_remove_argv():
    from setup_ready import packages
    argv = packages.conda_env_remove_argv("C", name="dev")
    assert argv[:3] == ["C", "env", "remove"]          # `env remove`, not `remove`
    assert "--name" in argv and "dev" in argv and "--yes" in argv and "--json" in argv
    p = packages.conda_env_remove_argv("C", prefix="/p")
    assert "--prefix" in p and "/p" in p


def test_conda_env_export_argv():
    from setup_ready import packages
    argv = packages.conda_env_export_argv("C", name="dev")
    assert argv[:3] == ["C", "env", "export"]
    assert "--name" in argv and "dev" in argv
    assert "--no-builds" in argv                        # default True (portable)
    assert "--yes" not in argv and "--json" not in argv  # read-only YAML to stdout
    h = packages.conda_env_export_argv("C", prefix="/p", from_history=True, no_builds=False)
    assert "--from-history" in h and "--no-builds" not in h and "--prefix" in h


def test_conda_env_flag_requires_name_or_prefix():
    # every env-targeting builder must fail loudly, never silently target the wrong env
    for build in (packages.conda_list_argv, packages.conda_install_argv,
                  packages.conda_remove_argv, packages.conda_update_argv,
                  packages.conda_env_remove_argv, packages.conda_env_export_argv,
                  packages.conda_env_update_argv):
        with pytest.raises(ValueError):
            # conda_list/env_remove/env_export take no positional; install/remove/update take a
            # specs/names positional; conda_env_update takes an env_file positional
            try:
                build("C")
            except TypeError:
                build("C", [])


def test_last_json_is_tolerant():
    # multiline pretty JSON preceded by a banner + stderr line, followed by nothing
    text = ('Warning: something\n'
            '[{\n  "name": "numpy",\n  "version": "2.1"\n}]\n')
    assert packages._last_json(text) == [{"name": "numpy", "version": "2.1"}]
    # streaming progress objects then the final result object -> last one wins
    stream = '{"fetch":"numpy","progress":0.5}\n{"fetch":"numpy","progress":1.0}\n{"success":true}\n'
    assert packages._last_json(stream) == {"success": True}
    assert packages._last_json("no json here") is None


def test_parse_conda_list():
    out = ('[{"name":"numpy","version":"2.1","build_string":"py312_0","channel":"conda-forge"},'
           '{"name":"requests","version":"2.31","build_string":"pyhd_0","channel":"pypi"}]')
    rows = packages.parse_conda_list(out)
    assert rows[0] == {"name": "numpy", "version": "2.1", "build": "py312_0",
                       "channel": "conda-forge", "is_pip": False}
    assert rows[1]["is_pip"] is True                      # channel == 'pypi'
    assert packages.has_pip_packages(rows) is True
    assert packages.conda_list_to_pip_rows(rows) == [
        {"name": "numpy", "version": "2.1"}, {"name": "requests", "version": "2.31"}]


def test_parse_conda_result_and_ok():
    # merged stderr banner + streaming progress + final success object
    ok_out = 'Collecting package metadata\n{"fetch":"x","progress":1}\n{"success":true,"actions":{}}\n'
    obj = packages.parse_conda_result(ok_out)
    assert packages.conda_result_ok(obj) is True
    fail = packages.parse_conda_result('{"success":false,"exception_name":"PackagesNotFoundError"}')
    assert packages.conda_result_ok(fail) is False
    assert packages.conda_result_ok(None) is False       # unparseable -> not ok
    assert packages.parse_conda_result("garbage") is None


def test_parse_conda_dry_run_and_search():
    dry = {"actions": {"LINK": [{"name": "numpy", "version": "1.26"}],
                       "UNLINK": [{"name": "numpy", "version": "2.1"}]}}
    assert packages.parse_conda_dry_run(dry) == (["numpy-1.26"], ["numpy-2.1"])
    hits = packages.parse_conda_search(
        '{"numpy":[{"version":"2.1","build":"py312_0","channel":"conda-forge"}]}')
    assert hits == {"numpy": [{"version": "2.1", "build": "py312_0", "channel": "conda-forge"}]}
    # PackagesNotFoundError -> {}
    assert packages.parse_conda_search('{"error":"nope","exception_name":"PackagesNotFoundError"}') == {}


def test_conda_env_create_file_argv():
    from setup_ready import packages
    a = packages.conda_env_create_file_argv("C", "/e.yml")
    assert a == ["C", "env", "create", "--file", "/e.yml"]   # no -n/-p: YAML names it
    b = packages.conda_env_create_file_argv("C", "/e.yml", name="dev")
    assert b[:5] == ["C", "env", "create", "--file", "/e.yml"] and "--name" in b and "dev" in b


def test_conda_env_update_argv_prune_off_by_default():
    from setup_ready import packages
    a = packages.conda_env_update_argv("C", "/e.yml", name="dev")
    assert a[:5] == ["C", "env", "update", "--file", "/e.yml"]
    assert "--name" in a and "dev" in a and "--prune" not in a   # default: NOT destructive
    b = packages.conda_env_update_argv("C", "/e.yml", prefix="/p", prune=True)
    assert "--prune" in b and "--prefix" in b


def test_extract_yaml_body_drops_echo_and_banner():
    from setup_ready import packages
    # the REAL PkgWorker stream: "$ <cmd>" echo, then a conda ToS/banner line, THEN the YAML
    raw = ("$ /opt/conda/bin/conda env export --name dev --no-builds\n"
           "Collecting package metadata (repodata.json): done\n"
           "name: dev\n"
           "channels:\n"
           "- conda-forge\n"
           "dependencies:\n"
           "- python=3.12\n")
    body = packages.extract_yaml_body(raw)
    assert body.startswith("name: dev")            # echo + banner stripped
    assert "$ " not in body and "Collecting package metadata" not in body
    assert "python=3.12" in body and body.endswith("\n")
    assert packages.extract_yaml_body("$ cmd\nno yaml here\n") == ""   # no body -> failure


def test_extract_freeze_body_keeps_only_requirements():
    from setup_ready import packages
    raw = ("$ /src/py -m pip freeze\n"
           "[notice] A new release of pip is available\n"
           "numpy==2.5\n"
           "requests @ https://example.com/req.whl\n"
           "-e git+https://example.com/x#egg=x\n"
           "localpkg @ file:///tmp/localpkg\n"
           "WARNING: something\n"
           "\n")
    body = packages.extract_freeze_body(raw)
    lines = body.splitlines()
    assert "numpy==2.5" in lines
    assert "requests @ https://example.com/req.whl" in lines
    assert "-e git+https://example.com/x#egg=x" in lines
    assert "localpkg @ file:///tmp/localpkg" in lines
    assert not any(ln.startswith(("$ ", "[notice]", "WARNING")) for ln in lines)
    assert packages.extract_freeze_body("$ cmd\n[notice] x\n") == ""


def test_freeze_unportable_lines_and_micromamba_detection():
    assert packages.freeze_has_unportable_lines("numpy==2.0\n-e git+https://x/y#egg=y\n")
    assert packages.freeze_has_unportable_lines("pkg @ file:///tmp/pkg\n")
    assert packages.freeze_has_unportable_lines("./dist/thing-1.0-py3-none-any.whl\n")
    assert not packages.freeze_has_unportable_lines("numpy==2.0\nscipy>=1.11\n")
    assert packages.is_micromamba(r"C:\tools\micromamba.exe")
    assert not packages.is_micromamba("/opt/conda/bin/mamba") and not packages.is_micromamba(None)
