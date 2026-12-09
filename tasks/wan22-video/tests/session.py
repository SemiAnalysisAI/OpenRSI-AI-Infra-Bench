"""One server session: the SGLang Wan2.2 server on one source tree, a warm clip, then one client plan per set.

The server is the only process that runs the tree's code. It gets a constructed environment, a home of its own and
the assigned GPUs, and by default the image's unprivileged user, which can read neither the Judge's files nor the
clips. The client is the pinned InferenceX evaluator, called in the Judge's own process, so plans, seeds, clips and
timings never leave it. Wan2.2 requests carry no flow shift, so the client also gets the session's launch record and
checks that its --flow-shift is the workload's.
"""
import http.client
import os
import shutil
import signal
import socket
import subprocess
import time

from evaluator.runner import run_plan

import plan as plans
from collect import explain, metric
from common import HUB, PROTOCOL, PYTHON, emit, gpus_free, inventory_sha256, require, tree_inventory

SERVER = PROTOCOL["server"]
HOST = "127.0.0.1"
ENTRY = "from sglang.cli.main import main; main()"
# World-writable directories of the image, where one session could leave a file for the next.
SHARED_DIRS = ("/tmp", "/var/tmp", "/dev/shm")


def environment(tree, home, gpus):
    """The server's whole environment. Nothing of the Judge's own is inherited."""
    return {
        "PATH": "/opt/sglang/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LD_LIBRARY_PATH": "/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64",
        "LANG": "C.UTF-8",
        "HOME": str(home),
        "TMPDIR": str(home / "tmp"),
        "XDG_CACHE_HOME": str(home / "cache"),
        "HF_HOME": str(home / "hf"),
        "HF_HUB_CACHE": str(HUB),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONPATH": str(tree / "python"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        # The stock runtime reads this list as integers: it gets nvidia-smi's indices, in nvidia-smi's device order.
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": ",".join(gpu["index"] for gpu in gpus),
    }


def launch(tree, snapshot, gpus, home, log, user):
    env = environment(tree, home, gpus)
    identity = {"user": user[0], "group": user[1], "extra_groups": []} if user else {}
    # The image also carries an installed SGLang. A session that imported it would measure the stock source twice.
    origin = subprocess.run([PYTHON, "-B", "-c", "import sglang; print(sglang.__file__)"], env=env, cwd=home, capture_output=True, text=True, timeout=600, **identity)
    expected = str(tree / "python/sglang/__init__.py")
    require(origin.stdout.strip() == expected, "source_origin", expected, "The server would not import SGLang from the session's tree", actual=origin.stdout.strip(), stderr=origin.stderr[-500:])
    argv = [PYTHON, "-B", "-c", ENTRY, *(str(snapshot) if part == "@SNAPSHOT@" else part for part in SERVER["argv"])]
    proc = subprocess.Popen(argv, env=env, cwd=home, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, **identity)
    return proc, argv, env


def listening():
    with socket.socket() as probe:
        probe.settimeout(2)
        return probe.connect_ex((HOST, SERVER["port"])) == 0


def unhealthy(proc):
    """Why the server did not become healthy in time, or None once it answers."""
    deadline = time.monotonic() + SERVER["health_timeout_seconds"]
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return f"the server exited with code {proc.returncode} before it became healthy"
        connection = http.client.HTTPConnection(HOST, SERVER["port"], timeout=5)
        try:
            connection.request("GET", "/health")
            if connection.getresponse().status == 200:
                return None
        except (OSError, http.client.HTTPException):
            pass
        finally:
            connection.close()
        time.sleep(5)
    return f"the server was not healthy after {SERVER['health_timeout_seconds']} s"


def owned(uid):
    """Every process the uid runs."""
    pids = []
    for name in os.listdir("/proc"):
        try:
            if name.isdigit() and os.stat(f"/proc/{name}").st_uid == uid:
                pids.append(int(name))
        except FileNotFoundError:
            pass
    return pids


def stop(proc, user):
    """End the server's process group and, when the sessions have a user of their own, everything that user runs."""
    for sig, patience in ((signal.SIGTERM, SERVER["stop_timeout_seconds"]), (signal.SIGKILL, 30)):
        for kill, target in [(os.killpg, proc.pid), *((os.kill, pid) for pid in (owned(user[0]) if user else []))]:
            try:
                kill(target, sig)
            except ProcessLookupError:
                pass
        try:
            proc.wait(patience)
        except subprocess.TimeoutExpired:
            pass


def purge(uid):
    """Remove what the sessions' user left in the shared directories, so the next session finds nothing of this one."""
    for root in SHARED_DIRS:
        for entry in os.scandir(root):
            if entry.stat(follow_symlinks=False).st_uid == uid:
                shutil.rmtree(entry.path) if entry.is_dir(follow_symlinks=False) else os.unlink(entry.path)


def run(name, tree, revision, snapshot, gpus, sets, secret, root, user):
    """Serve `tree` and run the warm clip and `sets` against it. Returns the phases reached, each finished set's
    metric and, when a request was not delivered, the fault that stopped the session. The client's records stay in
    root/judge/<name>/run-<set>."""
    out, home = root / "judge" / name, root / f"home-{name}"
    out.mkdir()
    for directory in (home, home / "tmp"):
        directory.mkdir(mode=0o700)
        if user:
            os.chown(directory, *user)
    require(gpus_free(gpus, 60), "gpu_busy", "/dev", "An assigned GPU holds memory before the session starts")
    require(not listening(), "port_in_use", SERVER["port"], "Another process already listens on the server's port")
    result = {"phases": [], "metric": {}, "fault": None}

    def phase(reached):
        result["phases"].append(reached)
        emit({"status": "phase", "session": name, "phase": reached})

    with open(out / "server.log", "wb") as log:
        proc, argv, env = launch(tree, snapshot, gpus, home, log, user)
        # What the client records as the served configuration. The digest names the served tree, not an image.
        launched = {"runtime_revision": revision, "image_digest": inventory_sha256(tree_inventory(tree)), "server_argv": argv,
                    "server_environment": env, "gpu_topology": {"gpu_uuids": [gpu["uuid"] for gpu in gpus]}}
        try:
            phase("server_start")
            result["fault"] = unhealthy(proc)
            if result["fault"]:
                return result
            phase("server_healthy")
            for set_id in ["warm", *sets]:
                record = run_plan(
                    plans.build(set_id, secret), out / f"run-{set_id}", endpoint=f"http://{HOST}:{SERVER['port']}", runtime="sglang",
                    runtime_revision=revision, hardware_label=f"{len(gpus)}x {gpus[0]['name']}",
                    timeout_seconds=SERVER["request_timeout_seconds"], serving_concurrency=1, numerical_identity=launched,
                )
                result["metric"][set_id] = measured = metric(record, len(gpus))
                # A delivered clip that fails a media check does not stop the session: whether it counts depends on
                # the stock clip of the same request, which evaluate.py compares once both sessions have run.
                if measured["delivered"] < measured["scheduled"]:
                    result["fault"] = f"{set_id}: {measured['delivered']} of {measured['scheduled']} clips delivered, status {measured['status']}{explain(measured['rejected'])}"
                    return result
                phase(f"set_done {set_id}")
            phase("done")
            return result
        finally:
            stop(proc, user)
            shutil.rmtree(home, ignore_errors=True)
            if user:
                purge(user[0])
            require(gpus_free(gpus, 120), "gpu_not_released", "/dev", f"The {name} session's processes still hold GPU memory")
