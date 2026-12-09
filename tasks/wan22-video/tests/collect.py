"""Reduce the client's record of one set to the numbers the Judge reads."""
import hashlib
import statistics


def counts(record):
    return record["status"] == "succeeded" and record["media"]["valid"] is True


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


def metric(run, gpus):
    generation = run["plan"]["generation"]
    clip_seconds = generation["frame_count"] / generation["fps"]
    measured = [r for r in run["records"] if r["phase"] == "measurement"]
    valid = [r for r in measured if counts(r)]
    latencies = [r["latency_seconds"] for r in valid]
    p50 = statistics.median(latencies) if latencies else None
    return {
        "status": run["status"],
        "plan_id": run["plan_id"],
        "scheduled": run["summary"]["scheduled"],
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
        "rejected": [rejection(r) for r in measured if not counts(r)],
    }
