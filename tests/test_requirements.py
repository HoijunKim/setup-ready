"""Tests for reading and judging a project's declared requirements (pure, temp files only)."""
import pytest

from setup_ready import requirements as reqmod


def _names(loaded):
    return [r.name for r in loaded.requirements]


def test_requirements_txt_lines_includes_and_skips(tmp_path):
    (tmp_path / "base.txt").write_text("einops\n-r requirements.txt\n", encoding="utf-8")  # cycle
    (tmp_path / "requirements.txt").write_text(
        "# a comment\n"
        "numpy>=1.25.0  # inline comment\n"
        "-r base.txt\n"
        "-r missing.txt\n"
        "torch \\\n    ==2.15.0\n"
        "--index-url https://example.invalid/simple\n"
        "-e ./local_pkg\n"
        "./wheels/thing.whl\n"
        "safetensors==0.4.2 --hash=sha256:abc\n"
        "triton; sys_platform == 'linux'\n",
        encoding="utf-8")
    loaded = reqmod.load(str(tmp_path))                   # a folder resolves to requirements.txt
    assert loaded.source.endswith("requirements.txt")
    assert _names(loaded) == ["einops", "numpy", "torch", "safetensors", "triton"]
    assert str(loaded.requirements[2].specifier) == "==2.15.0"   # the continuation joined
    assert "-r missing.txt" in loaded.skipped and "-e ./local_pkg" in loaded.skipped
    assert "./wheels/thing.whl" in loaded.skipped


def test_pyproject_dependencies(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\ndependencies = ["numpy>=2", "av[extra]==17.1.0"]\n',
        encoding="utf-8")
    loaded = reqmod.load(str(tmp_path))
    assert loaded.source.endswith("pyproject.toml") and _names(loaded) == ["numpy", "av"]
    assert reqmod.pip_spec(loaded.requirements[1]) == "av[extra]==17.1.0"
    (tmp_path / "pyproject.toml").write_text("[tool.other]\n", encoding="utf-8")
    assert reqmod.load(str(tmp_path / "pyproject.toml")).requirements == ()


def test_unreadable_inputs_raise_a_user_facing_error(tmp_path):
    with pytest.raises(reqmod.RequirementsError, match=r"no requirements\.txt or pyproject\.toml"):
        reqmod.load(str(tmp_path))
    with pytest.raises(reqmod.RequirementsError, match="not found"):
        reqmod.load(str(tmp_path / "nope.txt"))
    bad = tmp_path / "pyproject.toml"
    bad.write_text("[project\n", encoding="utf-8")
    with pytest.raises(reqmod.RequirementsError, match="cannot read"):
        reqmod.load(str(bad))


def test_evaluate_uses_the_target_markers_and_specifiers(tmp_path):
    (tmp_path / "requirements.txt").write_text(
        "numpy>=1.25\nfoo\nlinux-only; sys_platform == 'linux'\nodd>=1\nbare\n",
        encoding="utf-8")
    loaded = reqmod.load(str(tmp_path))
    versions = {"numpy": "1.21.0", "linux-only": "1", "odd": "not-a-version", "bare": "0.1"}
    win = {r.requirement.name: r for r in reqmod.evaluate(loaded, versions.get,
                                                          {"sys_platform": "win32"})}
    assert "linux-only" not in win                        # the target's platform, not ours
    assert not win["numpy"].ok and win["numpy"].installed == "1.21.0"
    assert not win["foo"].ok and win["foo"].installed is None
    assert win["odd"].ok and win["bare"].ok               # presence is all an odd version tells
    linux = reqmod.evaluate(loaded, versions.get, {"sys_platform": "linux"})
    assert "linux-only" in [r.requirement.name for r in linux]


def test_pip_spec_drops_the_marker(tmp_path):
    (tmp_path / "r.txt").write_text("numba>=0.60; python_version >= '3.10'\n", encoding="utf-8")
    req = reqmod.load(str(tmp_path / "r.txt")).requirements[0]
    assert reqmod.pip_spec(req) == "numba>=0.60"


def test_every_pip_include_form_is_followed(tmp_path):
    for i, form in enumerate(("-r {}", "-r{}", "--requirement {}", "--requirement={}")):
        d = tmp_path / str(i)
        d.mkdir()
        (d / "base.txt").write_text("einops\n", encoding="utf-8")
        (d / "requirements.txt").write_text(form.format("base.txt") + "\n-c pins.txt\n",
                                            encoding="utf-8")
        loaded = reqmod.load(str(d))
        assert _names(loaded) == ["einops"] and loaded.skipped == (), form


def test_utf16_requirements_from_powershell_pip_freeze(tmp_path):
    for enc in ("utf-16", "utf-16-be"):
        f = tmp_path / f"{enc}.txt"
        bom = b"\xfe\xff" if enc.endswith("be") else b""
        f.write_bytes(bom + "numpy==2.1.0\r\nscipy\r\n".encode(enc))
        assert _names(reqmod.load(str(f))) == ["numpy", "scipy"], enc


def test_pyproject_with_unlisted_dependencies_is_an_error_not_a_green(tmp_path):
    f = tmp_path / "pyproject.toml"
    f.write_text('[project]\nname = "x"\ndynamic = ["dependencies"]\n', encoding="utf-8")
    with pytest.raises(reqmod.RequirementsError, match="dynamic or Poetry"):
        reqmod.load(str(f))
    f.write_text('[tool.poetry.dependencies]\npython = "^3.11"\n', encoding="utf-8")
    with pytest.raises(reqmod.RequirementsError, match="dynamic or Poetry"):
        reqmod.load(str(f))
    f.write_text('[project]\nname = "x"\n', encoding="utf-8")      # genuinely no dependencies
    assert reqmod.load(str(f)).requirements == ()


def test_files_with_their_own_index_or_hashes_install_only_as_a_whole(tmp_path):
    cases = {"--index-url https://pkgs.example.invalid/simple\nacme-utils\n": True,
             "-ihttps://pkgs.example.invalid/simple\nacme-utils\n": True,
             "--extra-index-url=https://x.invalid\nacme-utils\n": True,
             "--find-links ./wheels\nacme-utils\n": True,
             "acme-utils==1.0 --hash=sha256:abc\n": True,
             "acme-utils==1.0\t--hash=sha256:abc\n": True,       # any whitespace before it
             "--require-hashes\nacme-utils==1.0\n": True,
             "-f./wheels\nacme-utils\n": True,                    # attached short form
             "--extra-index=https://x.invalid\nacme-utils\n": True,   # optparse abbreviation
             "-c pins.txt\nacme-utils\n": True,                   # constraints may set an index
             "--trusted-host x.invalid\nacme-utils\n": True,
             "--pre --index-url https://x.invalid\nacme-utils\n": True,   # several on a line
             "acme-utils -i https://x.invalid\n": True,               # short option after it
             "--pre\nacme-utils\n": False,
             "--pre --prefer-binary\nacme-utils\n": False,
             "--no-binary :all:\nacme-utils\n": False,
             "--only-binary=:all:\nacme-utils\n": False}
    for i, (text, whole) in enumerate(cases.items()):
        f = tmp_path / f"r{i}.txt"
        f.write_text(text, encoding="utf-8")
        loaded = reqmod.load(str(f))
        assert (loaded.whole_cmd is not None) is whole, text
        if whole:
            assert loaded.whole_cmd.startswith("pip install -r ")
        assert _names(loaded) == ["acme-utils"], text
    (tmp_path / "base.txt").write_text("-i https://x.invalid\n", encoding="utf-8")
    (tmp_path / "top.txt").write_text("-r base.txt\nacme-utils\n", encoding="utf-8")
    assert reqmod.load(str(tmp_path / "top.txt")).whole_cmd           # set in an included file
    (tmp_path / "gone.txt").write_text("-r missing.txt\nacme-utils\n", encoding="utf-8")
    assert reqmod.load(str(tmp_path / "gone.txt")).whole_cmd          # unread: fail closed


def test_pyproject_with_a_tool_package_index_installs_only_whole(tmp_path):
    f = tmp_path / "pyproject.toml"
    head = '[project]\nname = "x"\ndependencies = ["acme-utils"]\n'
    for table, cmd in (('[[tool.uv.index]]\nurl = "https://x.invalid"\n', "uv sync"),
                       ('[tool.uv.sources]\nacme-utils = { index = "corp" }\n', "uv sync"),
                       ('[[tool.poetry.source]]\nname = "corp"\n', "poetry install"),
                       ('[[tool.pdm.source]]\nname = "corp"\n', "pdm install")):
        f.write_text(head + table, encoding="utf-8")
        assert reqmod.load(str(f)).whole_cmd == cmd, table
    f.write_text(head + '[tool.ruff]\nline-length = 100\n', encoding="utf-8")
    assert reqmod.load(str(f)).whole_cmd is None


def test_pip_spec_keeps_a_direct_reference_url(tmp_path):
    (tmp_path / "r.txt").write_text("acme @ https://example.invalid/acme-1.0.whl\n",
                                    encoding="utf-8")
    req = reqmod.load(str(tmp_path / "r.txt")).requirements[0]
    assert reqmod.pip_spec(req) == "acme @ https://example.invalid/acme-1.0.whl"
