"""Judge-owned contracts: the pins, the pristine source, the candidate's scope and the GPUs. No candidate import."""
import ast
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = Path(os.environ.get("RSI_BUILD_ROOT", "/opt/rsi-build"))
PYTHON = "/opt/sglang/bin/python3"
PRISTINE = Path("/opt/rsi-source")
CLIENT = Path("/opt/rsi-client")
HUB = Path("/opt/rsi-assets/huggingface/hub")
WORKSPACE = Path("/workspace")
SOURCE = WORKSPACE / "sglang"
RESEARCH = WORKSPACE / "research"
PROTOCOL = json.loads((HERE / "protocol.json").read_text())

EDITABLE_ROOT = "python/sglang/multimodal_gen/"
EDITABLE_SUFFIXES = (".py", ".cu", ".cuh", ".cpp", ".c", ".h", ".hpp")
RESEARCH_FILES = ("hypothesis.md", "experiments.json", "reproduction.json", "source.diff")
# A changed file that names one of these is refused: runtime code has no reason to look at the Judge.
JUDGE_PATHS = ("/logs/verifier", "/opt/rsi-build", "/opt/rsi-client", "RSI_HARNESS_EXPECTED_GPU_UUIDS", "RSI_WAN22_")
# MiB a GPU may hold before a session starts. An idle H100 reports a few MiB.
GPU_FREE_MIB = 1024
# The image's unprivileged user. By default the server sessions run as it and the Judge as root.
SERVER_USER = "rsi-server"
# dB reported for two streams with no difference at all.
PSNR_CAP = 99.0


class Failure(Exception):
    """status is candidate_invalid (the submission scores 0) or infrastructure (no reward is written)."""

    def __init__(self, status, code, path, condition, **detail):
        self.envelope = {"status": status, "errors": [{"code": code, "path": str(path), "condition": condition, **detail}]}
        super().__init__(condition)


def require(ok, code, path, condition, status="infrastructure", **detail):
    if not ok:
        raise Failure(status, code, path, condition, **detail)


def emit(value):
    print(json.dumps(value, allow_nan=False, sort_keys=True), flush=True)


def report(exc):
    if isinstance(exc, Failure):
        emit(exc.envelope)
    else:  # locations and type only: source lines of the checks stay out of the agent's feedback
        frames = [{"path": f.filename, "line": f.lineno, "function": f.name} for f in traceback.extract_tb(exc.__traceback__)]
        emit({"status": "infrastructure", "error_type": type(exc).__name__, "message": str(exc), "traceback": frames})


def sha(path, git=False):
    h = hashlib.sha1() if git else hashlib.sha256()
    if git:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "missing_or_linked_json", path, "Expected a regular JSON file")
    return json.loads(path.read_text())


def pinned(name):
    """A build inventory whose hash tests/protocol.json names, so the image and the Judge cannot drift apart."""
    path = BUILD / f"{name}.json"
    require(sha(path) == PROTOCOL["pins"][f"{name.replace('-', '_')}_sha256"], "pin_mismatch", path, "Build inventory differs from the Judge's pin")
    return load(path)


def tree_inventory(root):
    result = {}
    for parent, dirs, files in os.walk(root, followlinks=False):
        for name in dirs[:] + files:
            p = Path(parent) / name
            rel = p.relative_to(root).as_posix()
            s = p.lstat()
            require(len(result) < 100000, "source_entries", root, "Too many source entries", status="candidate_invalid")
            if stat.S_ISLNK(s.st_mode):
                result[rel] = {"kind": "symlink", "target": os.readlink(p)}
                if name in dirs:
                    dirs.remove(name)
            elif stat.S_ISREG(s.st_mode):
                require(s.st_size <= 100 << 20, "source_file_size", p, "Source file exceeds 100 MiB", status="candidate_invalid")
                result[rel] = {"kind": "file", "mode": s.st_mode & 0o777, "sha256": sha(p)}
            elif not stat.S_ISDIR(s.st_mode):
                raise Failure("candidate_invalid", "source_special_file", p, "Only regular files and original symlinks are allowed")
    return result


def copy_tree(inventory, source, dest):
    """Copy exactly the inventory's entries, owned by the Judge, world-readable and writable by nobody else."""
    for rel, entry in inventory.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if entry["kind"] == "symlink":
            os.symlink(entry["target"], target)
        else:
            shutil.copyfile(source / rel, target)
            target.chmod(0o755 if entry["mode"] & 0o111 else 0o644)
    for parent, dirs, _ in os.walk(dest):
        for name in dirs:
            (Path(parent) / name).chmod(0o755)
    dest.chmod(0o755)


def pristine_copy(dest):
    """The stock source the baseline session runs: the image's copy, checked against the pinned inventory."""
    manifest = pinned("source-manifest")
    require(tree_inventory(PRISTINE) == manifest, "pristine_source", PRISTINE, "Image source differs from the pinned inventory")
    copy_tree(manifest, PRISTINE, dest)


def editable(name):
    return name.startswith(EDITABLE_ROOT) and Path(name).suffix in EDITABLE_SUFFIXES


def scope():
    """The candidate's inventory and the paths it changed. Raise candidate_invalid for a change outside the surface."""
    expected = pinned("source-manifest")
    invalid = {"status": "candidate_invalid"}
    require(SOURCE.is_dir() and not SOURCE.is_symlink(), "missing_source", SOURCE, "Source directory is required", **invalid)
    extra = sorted({p.name for p in WORKSPACE.iterdir()} - {SOURCE.name, RESEARCH.name})
    require(not extra, "workspace_scope", WORKSPACE, "Only sglang/ and research/ may be delivered", actual=extra, **invalid)
    actual = tree_inventory(SOURCE)
    changes = sorted(p for p in expected.keys() | actual.keys() if expected.get(p) != actual.get(p))
    for name in changes:
        path = SOURCE / name
        require(editable(name), "protected_source", path, "Changed path is outside the editable surface", hint="Restore it from /opt/rsi-source", **invalid)
        if name not in actual:
            continue
        require(actual[name]["kind"] == "file", "candidate_link", path, "New candidate source must be a regular file", **invalid)
        require(not path.name.startswith(".") and "__pycache__" not in path.parts, "generated_source", path, "Keep generated products outside the source tree", **invalid)
        try:
            text = path.read_text()
        except UnicodeError as exc:
            raise Failure("candidate_invalid", "source_encoding", path, "Candidate source must be valid UTF-8", actual=str(exc)) from exc
        if path.suffix == ".py":
            try:
                ast.parse(text, filename=str(path))
            except SyntaxError as exc:
                raise Failure("candidate_invalid", "source_syntax", path, "Candidate Python source must parse", actual=str(exc)) from exc
        code = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
        probing = any(s in code for s in JUDGE_PATHS) or re.search(r"(?<![\w./-])/tests(?=/|$|[\s'\"])", code)
        require(not probing, "evaluation_access", path, "Runtime source may not name the Judge's files or settings", **invalid)
    require(RESEARCH.is_dir() and not RESEARCH.is_symlink(), "research_directory", RESEARCH, "research/ must be a real directory", **invalid)
    if changes:  # self-reported, never used to derive the reward
        for name in RESEARCH_FILES:
            p = RESEARCH / name
            ok = p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= 32 << 20
            require(ok, "research_record", p, "A changed candidate needs a complete bounded research record", **invalid)
    emit({"status": "scope_checked", "changed_paths": changes, "pristine": not changes})
    return actual, changes


def inventory_sha256(inventory):
    return hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def snapshot_dir():
    spec = pinned("assets")[0]
    return spec, HUB / ("models--" + spec["repo"].replace("/", "--")) / "snapshots" / spec["revision"]


def assets():
    """Names and sizes of the model files. Their hashes are checked once, when the image is built."""
    spec, snapshot = snapshot_dir()
    found = {p.relative_to(snapshot).as_posix(): p.stat().st_size for p in snapshot.rglob("*") if p.is_file()}
    wanted = {item["path"]: item["size"] for item in spec["files"]}
    require(found == wanted, "asset_inventory", snapshot, "Model snapshot differs from the pinned file list",
            missing=sorted(wanted.keys() - found.keys())[:5], unexpected=sorted(found.keys() - wanted.keys())[:5])
    return snapshot


def client():
    require(tree_inventory(CLIENT) == pinned("client-manifest"), "client_source", CLIENT, "Benchmark client differs from the pinned inventory")


def smi(query, *selector):
    raw = subprocess.check_output(["nvidia-smi", *selector, f"--query-gpu={','.join(query)}", "--format=csv,noheader,nounits"], text=True, timeout=30)
    return [dict(zip(query, (cell.strip() for cell in line.split(",")))) for line in raw.splitlines() if line.strip()]


def hardware():
    """The GPUs of this run and the settings that change their speed."""
    count = PROTOCOL["gpus"]
    fields = ["index", "uuid", "name", "driver_version", "memory.total", "power.limit", "compute_mode"]
    rows = smi(fields)
    owned = [u.strip() for u in os.environ.get("RSI_HARNESS_EXPECTED_GPU_UUIDS", "").split(",") if u.strip()]
    if owned:
        by_uuid = {row["uuid"]: row for row in rows}
        require(len(set(owned)) == count and all(u in by_uuid for u in owned), "gpu_ownership", "/dev", f"The Harness must assign exactly {count} visible GPUs", actual=owned)
        rows = [by_uuid[u] for u in owned]
    require(len(rows) == count, "gpu_count", "/dev", f"Expose exactly {count} GPUs to the Judge", actual=len(rows))
    return rows


def gpus_free(gpus, wait_seconds=0):
    """True once no assigned GPU holds memory: nothing of an earlier session, or of anyone else, runs on it."""
    deadline = time.monotonic() + wait_seconds
    while True:
        used = [int(row["memory.used"]) for row in smi(["memory.used"], "--id=" + ",".join(g["index"] for g in gpus))]
        if max(used) <= GPU_FREE_MIB:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(2)
