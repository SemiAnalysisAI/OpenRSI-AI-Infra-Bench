"""Compare a set's clips with the clips another run made from the same prompts and seeds, stream by stream.

Every clip must have its reference's frame count, geometry and audio length. A clip that cannot be decoded fails its
set like a clip of the wrong shape. judge.py owns the thresholds: this reports, per clip, the mean and the lowest
frame PSNR of the picture and the PSNR of the decoded sound, and per set the mean of the picture means over the clips
that differ from their reference. A byte-identical clip counts as PSNR_CAP dB without decoding.
"""
import hashlib
import math
from itertools import zip_longest

import av
import numpy as np

from collect import counts, load
from common import PSNR_CAP


def psnr(a, b, peak):
    diff = a.astype(np.float32) - b.astype(np.float32)
    mse = float(np.mean(diff * diff))
    return PSNR_CAP if mse == 0 else min(PSNR_CAP, 10 * math.log10(peak * peak / mse))


def pictures(path):
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


def sound(path):
    """Every decoded sample, one row per sample and one column per channel."""
    with av.open(str(path)) as container:
        channels = container.streams.audio[0].codec_context.channels
        frames = [frame.to_ndarray() for frame in container.decode(audio=0)]
    # A planar frame is (channels, samples) and a packed one (1, samples * channels): make both (samples, channels).
    return np.concatenate([f.T if f.shape[0] == channels else f.reshape(-1, channels) for f in frames]).astype(np.float32)


def compare(ref, clip):
    if hashlib.sha256(ref.read_bytes()).digest() == hashlib.sha256(clip.read_bytes()).digest():
        return {"identical": True, "shape_ok": True, "psnr_min_db": PSNR_CAP, "psnr_mean_db": PSNR_CAP, "audio_psnr_db": PSNR_CAP}
    try:
        heard, values = sound(clip), []
        for a, b in zip_longest(pictures(ref), pictures(clip)):
            if a is None or b is None or a.shape != b.shape:
                return {"identical": False, "shape_ok": False, "reason": "frame count or geometry"}
            values.append(psnr(a, b, 255.0))
    except Exception as error:  # PyAV raises its own error classes for a file it cannot read
        return {"identical": False, "shape_ok": False, "reason": f"undecodable: {type(error).__name__}"}
    expected = sound(ref)
    if heard.shape != expected.shape or not values:
        return {"identical": False, "shape_ok": False, "reason": "audio length or channels"}
    return {
        "identical": False,
        "shape_ok": True,
        "frames": len(values),
        "psnr_min_db": min(values),
        "psnr_mean_db": sum(values) / len(values),
        # Decoded float samples lie in [-1, 1]: the peak is 1.
        "audio_psnr_db": psnr(expected, heard, 1.0),
    }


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
        "worst_audio_psnr_db": min((c["audio_psnr_db"] for c in scored), default=None),
        "pass": bool(clips) and len(scored) == len(clips),
    }


def measured(run_dir, excused):
    """The measured clips of a client run that count, by case."""
    return {r["case_id"]: run_dir / r["artifact_path"] for r in load(run_dir)["records"] if r["phase"] == "measurement" and counts(r, excused)}


def compare_runs(ref_dir, run_dir, ref_excused=(), run_excused=()):
    refs = measured(ref_dir, ref_excused)
    clips = {case: compare(refs[case], clip) if case in refs else {"identical": False, "shape_ok": False, "reason": "no reference clip"}
             for case, clip in measured(run_dir, run_excused).items()}
    return summarize(clips)
