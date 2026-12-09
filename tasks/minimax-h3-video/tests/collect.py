"""Reduce the client's record of one set to the numbers the Judge reads."""
import hashlib
import json
import statistics


def load(run_dir):
    """The client's record of one set, as run_plan returned it."""
    return json.loads((run_dir / "run.json").read_text())


def counts(record, excused=()):
    """A clip counts when it was delivered and passed every media check, or when its case is excused."""
    return record["status"] == "succeeded" and (record["media"]["valid"] is True or record["case_id"] in excused)


def excused(rejected, baseline):
    """The cases of `rejected` whose clip was delivered and failed only media checks that the stock clip of the same
    request, from `baseline`, fails too. The seed caused those failures, not the source: the same prompt and seed make
    the stock source fail them as well (a near-silent sound track, for one)."""
    stock = {r["case_id"]: {c["name"] for c in r["failed_checks"]} for r in baseline if r["status"] == "succeeded"}
    return {r["case_id"] for r in rejected
            if r["status"] == "succeeded" and r["failed_checks"] and {c["name"] for c in r["failed_checks"]} <= stock.get(r["case_id"], set())}


def rejection(record):
    """Why a clip does not count: the client's error, or each media check it failed. The Judge deletes the client's
    records after the run, so this is the only trace of the reason."""
    checks = (record["media"] or {}).get("checks", [])
    return {"case_id": record["case_id"], "status": record["status"], "error": record["error"],
            "failed_checks": [{k: c[k] for k in ("name", "observed", "expected")} for c in checks if c["status"] == "failed"]}


def explain(rejected):
    """The rejected clips as "; <case> <status> (<error>), <check> observed <x> expected <y>" clauses for a session's fault."""
    return "".join(f"; {r['case_id']} {r['status']}" + (f" ({r['error']})" if r["error"] else "") +
                     "".join(f", {c['name']} observed {c['observed']} expected {c['expected']}" for c in r["failed_checks"])
                     for r in rejected)


def metric(run, gpus, excused=()):
    generation = run["plan"]["generation"]
    clip_seconds = generation["frame_count"] / generation["fps"]
    measured = [r for r in run["records"] if r["phase"] == "measurement"]
    valid = [r for r in measured if counts(r, excused)]
    latencies = [r["latency_seconds"] for r in valid]
    p50 = statistics.median(latencies) if latencies else None
    return {
        "status": run["status"],
        "plan_id": run["plan_id"],
        "scheduled": run["summary"]["scheduled"],
        "delivered": sum(r["status"] == "succeeded" for r in measured),
        "valid": len(valid),
        "gpus": gpus,
        "clip_seconds": clip_seconds,
        "steps": generation["num_inference_steps"],
        "latency_p50_s": p50,
        "latency_mean_s": statistics.fmean(latencies) if latencies else None,
        "latency_sd_s": statistics.stdev(latencies) if len(latencies) > 1 else None,
        "latency_min_s": min(latencies) if latencies else None,
        "latency_max_s": max(latencies) if latencies else None,
        "video_s_per_gpu_hour": clip_seconds / p50 * 3600 / gpus if p50 else None,
        "mp4set_sha256": hashlib.sha256("".join(sorted(r["sha256"] for r in valid)).encode()).hexdigest(),
        "clips": [{"case_id": r["case_id"], "sha256": r["sha256"], "latency_s": r["latency_seconds"]} for r in valid],
        "rejected": [rejection(r) for r in measured if not counts(r, excused)],
        "excused": [rejection(r) for r in valid if r["media"]["valid"] is not True],
    }
