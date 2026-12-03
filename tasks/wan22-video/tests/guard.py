"""Compare a set's clips with the clips another run made from the same prompts and seeds, frame by frame.

Every clip must have its reference's frame count and geometry. Wan2.2 clips are silent. A clip that cannot be decoded
fails its set like a clip of the wrong shape. judge.py owns the thresholds: this reports, per clip, the mean and the
lowest frame PSNR, and per set the mean of the clip means over the clips that differ from their reference. A
byte-identical clip counts as PSNR_CAP dB without decoding.
"""
import hashlib
import json
import math
from itertools import zip_longest

import av
import numpy as np

from common import PSNR_CAP


def psnr(a, b, peak):
    diff = a.astype(np.float32) - b.astype(np.float32)
    mse = float(np.mean(diff * diff))
    return PSNR_CAP if mse == 0 else min(PSNR_CAP, 10 * math.log10(peak * peak / mse))


def pictures(path):
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def compare(ref, clip):
    if hashlib.sha256(ref.read_bytes()).digest() == hashlib.sha256(clip.read_bytes()).digest():
        return {"identical": True, "shape_ok": True, "psnr_min_db": PSNR_CAP, "psnr_mean_db": PSNR_CAP}
    values = []
    try:
        for a, b in zip_longest(pictures(ref), pictures(clip)):
            if a is None or b is None or a.shape != b.shape:
                return {"identical": False, "shape_ok": False, "reason": "frame count or geometry"}
            values.append(psnr(a, b, 255.0))
    except Exception as error:  # PyAV raises its own error classes for a file it cannot read
        return {"identical": False, "shape_ok": False, "reason": f"undecodable: {type(error).__name__}"}
    if not values:
        return {"identical": False, "shape_ok": False, "reason": "no frames"}
    return {"identical": False, "shape_ok": True, "frames": len(values), "psnr_min_db": min(values), "psnr_mean_db": sum(values) / len(values)}


def summarize(clips):
    """A set's result from its clips' comparisons. The mean is over the clips that differ from their reference: at
    PSNR_CAP dB each, three identical clips would carry one destroyed clip over any threshold."""
    scored = [c for c in clips.values() if c["shape_ok"]]
    differing = [c["psnr_mean_db"] for c in scored if not c["identical"]]
    return {
        "clips": clips,
        "compared": len(scored),
        "identical": len(scored) - len(differing),
        "worst_psnr_db": min((c["psnr_min_db"] for c in scored), default=None),
        "mean_psnr_db": sum(differing) / len(differing) if differing else PSNR_CAP if scored else None,
        "worst_clip_psnr_db": min((c["psnr_mean_db"] for c in scored), default=None),
        "pass": bool(clips) and len(scored) == len(clips),
    }


def measured(run_dir):
    """The valid measured clips of a client run, by case."""
    records = json.loads((run_dir / "run.json").read_text())["records"]
    return {
        r["case_id"]: run_dir / r["artifact_path"]
        for r in records
        if r["phase"] == "measurement" and r["status"] == "succeeded" and r["media"]["valid"] is True
    }


def compare_runs(ref_dir, run_dir):
    refs = measured(ref_dir)
    clips = {case: compare(refs[case], clip) if case in refs else {"identical": False, "shape_ok": False, "reason": "no reference clip"}
             for case, clip in measured(run_dir).items()}
    return summarize(clips)
