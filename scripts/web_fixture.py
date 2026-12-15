"""Regenerate frontend/src/mock-fixture.json: a real session snapshot (state + strings, en and ko)
that the web UI's mock backend replays in `npm run dev` and in the end-to-end tests.

Run after changing i18n strings or the session's state shape:  python scripts/web_fixture.py
Home-folder paths are replaced by C:\\Users\\you so no personal path lands in the repo.
"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "frontend" / "src" / "mock-fixture.json"


def main() -> int:
    os.environ["SETUP_READY_CONFIG_DIR"] = tempfile.mkdtemp(prefix="sr-fixture-")
    from setup_ready.core_envs import EnvService
    from setup_ready.core_packages import PackagesService
    from setup_ready.core_session import Session

    session = Session()
    packages, envs = PackagesService(session), EnvService(session)
    session.rescan()
    session.jobs.wait_idle(120)
    packages.refresh()
    session.jobs.wait_idle(120)
    envs.refresh()
    session.jobs.wait_idle(120)
    out: dict = {"state": {}, "strings": {}, "packages": {}, "envs": {}}
    for lang in ("en", "ko"):
        session.set_lang(lang)
        out["state"][lang] = session.state()
        out["strings"][lang] = session.strings()
        out["packages"][lang] = packages.state()
        out["envs"][lang] = envs.state()
    session.shutdown()

    names = [t["label"][len("conda: "):] for t in out["state"]["en"]["targets"]
             if t["label"].startswith("conda: ") and t["label"] != "conda: base"]
    generic = {name: f"ml-env-{i}" for i, name in enumerate(names, 1)}
    for lang in ("en", "ko"):                        # this machine's env names: generic ones
        for env in out["envs"][lang]["envs"]:
            env["name"] = generic.get(env["name"], env["name"])
    text = json.dumps(out, ensure_ascii=False, indent=1)
    for name, new in generic.items():                # labels and paths (never a package name)
        text = text.replace(f"conda: {name}", f"conda: {new}")
        text = re.sub(r"(envs(?:\\\\|/))" + re.escape(name) + r'(?=\\\\|/|")', r"\g<1>" + new, text,
                      flags=re.IGNORECASE)           # ids are lower-cased paths on Windows
    home = os.path.expanduser("~")
    for variant in {home, home.replace("\\", "/")}:
        text = re.sub(re.escape(json.dumps(variant)[1:-1]), lambda _m: "C:\\\\Users\\\\you", text,
                      flags=re.IGNORECASE)
        if json.dumps(variant)[1:-1].lower() in text.lower():
            raise SystemExit(f"the home folder is still in the fixture: {variant}")
    OUT.write_text(text, encoding="utf-8", newline="\n")   # LF: see .gitattributes
    print(f"wrote {OUT} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
