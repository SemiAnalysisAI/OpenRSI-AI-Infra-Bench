"""Image-build preparation only. No GPU use, serving or evaluation.

Every file it installs is checked against a pinned inventory beside it: the stock SGLang source from the base image's
own checkout, the benchmark client from its public repository, the model files from Hugging Face.
"""
import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

BUILD = Path("/opt/rsi-build")
# The base image's SGLang checkout, at the tag its digest was built from.
IMAGE_SOURCE = Path("/sgl-workspace/sglang")
CLIENT_FILES = "https://raw.githubusercontent.com/SemiAnalysisAI/InferenceX/0f7a53fc64452798b31edd4c7ea97c7214197b46/"


def digest(path, git=False):
    h = hashlib.sha1() if git else hashlib.sha256()
    if git:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def install(manifest, dest, read):
    """Write exactly the inventory's entries under dest. read(name) returns a file's bytes, checked against its hash."""
    for name, entry in manifest.items():
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if entry["kind"] == "symlink":
            os.symlink(entry["target"], target)
            continue
        data = read(name)
        assert hashlib.sha256(data).hexdigest() == entry["sha256"], name
        target.write_bytes(data)
        target.chmod(entry["mode"])
    for parent, dirs, _ in os.walk(dest):
        for name in dirs:
            (Path(parent) / name).chmod(0o755)
    dest.chmod(0o755)


def from_tree(root):
    return lambda name: (root / name).read_bytes()


def from_client_repository(name):
    with urllib.request.urlopen(CLIENT_FILES + name, timeout=120) as reply:
        return reply.read()


def assets(spec):
    from huggingface_hub import snapshot_download

    wanted = {item["path"] for item in spec["files"]}
    dest = Path(snapshot_download(repo_id=spec["repo"], repo_type=spec["kind"], revision=spec["revision"], allow_patterns=sorted(wanted)))
    assert dest.name == spec["revision"]
    assert {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()} == wanted
    for item in spec["files"]:
        p = dest / item["path"]
        assert p.stat().st_size == item["size"], str(p)
        assert digest(p, git=not item["sha256"]) == (item["sha256"] or item["git_blob"]), str(p)
    refs = dest.parent.parent / "refs"
    refs.mkdir(exist_ok=True)
    (refs / "main").write_text(spec["revision"])


def main():
    assert os.uname().machine == "x86_64"
    source = json.loads((BUILD / "source-manifest.json").read_text())
    install(source, Path("/opt/rsi-source"), from_tree(IMAGE_SOURCE))
    install(json.loads((BUILD / "client-manifest.json").read_text()), Path("/opt/rsi-client"), from_client_repository)
    for spec in json.loads((BUILD / "assets.json").read_text()):
        assets(spec)
    # Last, after every download: nothing else writes into the agent's working directory.
    workspace = Path("/workspace")
    if workspace.is_symlink():
        workspace.unlink()
    elif workspace.exists():
        shutil.rmtree(workspace)
    install(source, workspace / "sglang", from_tree(Path("/opt/rsi-source")))
    (workspace / "research").mkdir()


if __name__ == "__main__":
    main()
