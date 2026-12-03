"""Regenerate the pinned inventories in environment/ and bind their hashes into tests/protocol.json.

usage: make_manifests.py <sglang checkout> <InferenceX checkout>

Both checkouts must hold the commits tests/protocol.json names. The model file list comes from the public Hugging Face
API. Nothing here runs at build or Judge time: the files it writes are the authority both check against.

  environment/source-manifest.json  LICENSE and python/sglang of the SGLang pin: the candidate's starting tree
  environment/client-manifest.json  LICENSE, video-generation/evaluator and video-generation/specs of the InferenceX pin
  environment/assets.json           the Wan2.2 checkpoint files, without the model card's images
"""
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

TASK = Path(__file__).resolve().parents[1]
PROTOCOL = TASK / "tests" / "protocol.json"

# The model card's figures and the repository's attribute file are not part of the pipeline.
SKIPPED = ("assets/", ".gitattributes")


def git_inventory(checkout: str, revision: str, paths: list[str]) -> dict:
    archive = subprocess.run(["git", "-C", checkout, "archive", revision, *paths], check=True, capture_output=True).stdout
    inventory = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            if member.issym():
                inventory[member.name] = {"kind": "symlink", "target": member.linkname}
            elif member.isfile():
                digest = hashlib.sha256(tar.extractfile(member).read()).hexdigest()
                # git archive applies tar.umask: keep only what git records, whether the file is executable.
                inventory[member.name] = {"kind": "file", "mode": 0o755 if member.mode & 0o100 else 0o644, "sha256": digest}
    return dict(sorted(inventory.items()))


def asset_wanted(path: str) -> bool:
    return not path.startswith(SKIPPED)


def model_assets(model: dict) -> list:
    url = f"https://huggingface.co/api/models/{model['id']}/tree/{model['revision']}?recursive=true&limit=1000"
    with urllib.request.urlopen(url, timeout=60) as reply:
        tree = json.load(reply)
    files = [
        {
            "path": entry["path"],
            "size": (entry.get("lfs") or entry)["size"],
            "sha256": (entry.get("lfs") or {}).get("oid"),
            "git_blob": None if entry.get("lfs") else entry["oid"],
        }
        for entry in tree
        if entry["type"] == "file" and asset_wanted(entry["path"])
    ]
    return [{"repo": model["id"], "kind": "model", "revision": model["revision"], "files": sorted(files, key=lambda f: f["path"])}]


def write(name: str, value) -> str:
    path = TASK / "environment" / name
    path.write_text(json.dumps(value, indent=1) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    sglang, inferencex = sys.argv[1:3]
    protocol = json.loads(PROTOCOL.read_text())
    source = git_inventory(sglang, protocol["source"]["revision"], ["LICENSE", "python/sglang"])
    client = git_inventory(inferencex, protocol["client"]["revision"], ["LICENSE", "video-generation/evaluator", "video-generation/specs"])
    assets = model_assets(protocol["model"])
    protocol["pins"] = {
        "source_manifest_sha256": write("source-manifest.json", source),
        "client_manifest_sha256": write("client-manifest.json", client),
        "assets_sha256": write("assets.json", assets),
    }
    PROTOCOL.write_text(json.dumps(protocol, indent=1) + "\n")
    size = sum(f["size"] for f in assets[0]["files"])
    print(f"source {len(source)} files, client {len(client)} files, assets {len(assets[0]['files'])} files {size / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
