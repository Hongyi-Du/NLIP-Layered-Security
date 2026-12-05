#!/usr/bin/env bash
# Fetch NLIP specs, reference code and datasets at the commits pinned in configs/datasets.yaml.
#   scripts/fetch_sources.sh                 # specs + nlip code + integrated datasets
#   scripts/fetch_sources.sh all             # every inventoried dataset (~5 GB)
#   scripts/fetch_sources.sh converse agentdojo
# Downloaded content is treated as untrusted data: nothing from it is executed.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 - "$@" <<'PY'
import subprocess, sys, pathlib, urllib.request, yaml
cfg = yaml.safe_load(open("configs/datasets.yaml"))
want = set(sys.argv[1:])
def run(*a): print("+", " ".join(a)); subprocess.run(a, check=True)
for s in cfg["specs"]:
    p = pathlib.Path(s["dest"]); p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists(): urllib.request.urlretrieve(s["url"], p); print("fetched", p)
def clone(repo, commit, dest, shallow=False):
    d = pathlib.Path(dest)
    if not d.exists():
        if shallow:
            d.mkdir(parents=True); run("git", "-C", dest, "init", "-q"); run("git", "-C", dest, "remote", "add", "origin", repo)
            run("git", "-C", dest, "fetch", "-q", "--depth", "1", "origin", commit); run("git", "-C", dest, "checkout", "-q", "FETCH_HEAD")
            return
        run("git", "clone", "-q", repo, dest)
    run("git", "-C", dest, "checkout", "-q", commit)
for c in cfg["nlip_code"]:
    clone(c["repo"], c["commit"], c["dest"])
for d in cfg["datasets"]:
    sel = ("all" in want) or (d["name"] in want) or (not want and d.get("integrate") is True)
    if not sel: continue
    dest = f"data/raw/{d['name']}"
    if "repo" in d:
        clone(d["repo"], d["commit"], dest, d.get("shallow", False))
    else:
        ext = pathlib.Path(dest, "_external"); ext.mkdir(parents=True, exist_ok=True)
        for f in d["files"]:
            p = ext / pathlib.Path(f).name
            if not p.exists():
                urllib.request.urlretrieve(f"https://huggingface.co/datasets/{d['hf_dataset']}/resolve/{d['revision']}/{f}", p); print("fetched", p)
PY
