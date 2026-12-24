"""Install pinned dependencies outside this checkout. Each retains its license and notices."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
# GitHub repository IDs are stable across project renames. Resolve and show each origin.
SOURCES = {
    "kinglet-training": (1506472214, "8beda7e9079086fd5fe984f2c8de1e86fa985c25"),
    "opendive": (1498497661, "e9e71e06c66e8935154cc4015626950b9ede0bd5"),
    "earlybird": (1451851849, "ac67d66a4fde5bb6a371f1967cc5a7e6e4e212aa"),
}

def checkout(parent, name, repo_id, revision):
    origin = os.getenv("HANDS_FREE_LOCAL_SOURCES")
    if origin:
        url = str(Path(origin).resolve() / name)
    else:
        with urlopen(f"https://api.github.com/repositories/{repo_id}", timeout=30) as response:
            meta = json.load(response)
        url = meta["clone_url"]
        if (meta["id"] != repo_id or meta["name"].lower() != name or
                not url.startswith("https://github.com/") or not url.endswith(".git")):
            raise ValueError(f"Unexpected dependency origin for {name}")
    print(f"Installing {name} from {url} at {revision}", flush=True)
    project = parent/name
    project.mkdir()
    with tempfile.TemporaryDirectory(dir=parent) as work:
        def git(*args, **kw):
            return subprocess.run(["git", "-C", work, *args], check=True, **kw)
        git("init", "--quiet")
        git("fetch", "--quiet", "--no-tags", "--depth=1", url, revision)
        actual = git("rev-parse", "FETCH_HEAD", capture_output=True, text=True).stdout.strip()
        if actual != revision:
            raise ValueError(f"Wrong commit for {name}")
        archive = Path(work)/"source.tar"
        git("archive", "--format=tar", f"--output={archive}", actual)
        subprocess.run(["tar", "-xf", archive, "-C", project], check=True)
    if not (project/"LICENSE").is_file():
        raise RuntimeError(f"Missing license for {name}")
    if name == "opendive":
        subprocess.run(["git", "apply", "--unidiff-zero", str(HERE/"mac.patch")],
                       cwd=project, check=True)
        shutil.copyfile(HERE/"pilot.py", project/"fastcu/live/pilot.py")

def install():
    dest = Path(os.environ["HANDS_FREE_DEPS"]).expanduser().resolve()
    if dest.is_relative_to(HERE.parent):
        raise SystemExit("Choose a dependency cache outside the checkout")
    stamp = hashlib.sha256(json.dumps(SOURCES).encode() + (HERE/"mac.patch").read_bytes()
                           + (HERE/"pilot.py").read_bytes()).hexdigest()
    if dest.exists():
        if ((dest/".installed").is_file() and (dest/".installed").read_text()==stamp
                and all((dest/name/"LICENSE").is_file() for name in SOURCES)):
            print(f"Reusing external dependencies from {dest}")
            return
        raise SystemExit("Choose an unused HANDS_FREE_DEPS directory for these versions.")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/"dependencies"
        stage.mkdir()
        for name,(repo_id,revision) in SOURCES.items():
            checkout(stage,name,repo_id,revision)
        (stage/".installed").write_text(stamp)
        stage.rename(dest)
    print(f"Installed outside the project at {dest}")

if __name__=="__main__":
    install()
