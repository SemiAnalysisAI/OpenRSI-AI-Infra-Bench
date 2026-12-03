"""The client plans of one Judge run, built from the pinned workload spec.

  warm         one clip of the spec's warmup prompt at the full step count. It triggers every lazy load and compile
               before a measured request. Never timed, never compared.
  main         the protocol's cases at the spec's step count: the timed set.
  probe<N>     the same cases at N denoising steps. After N steps rounding differences have not been amplified yet,
               so similarity to the stock probe clips separates rounding drift from changed math.
  cal<N>-g<K>  probe<N> with the same seeds and both guidance scales multiplied by 1 + K/1000: an error of known size.
               Only the stock session renders it, to measure on this run's prompts and seeds how far a tolerated
               error moves the clips. SGLang reads Wan2.2's flow shift from its launch, not from a request, so the
               error is put on the guidance scales, which every request carries.

Every seed is derived from the run's secret, the set and the case. No two clips of a candidate's session then share
a prompt and a seed, and nobody without the secret knows a seed before its request arrives, so a server can neither
replay a stored clip nor compute one ahead. Both sessions of a run get the same secret and request the same clips.
"""
import hashlib
import re

from evaluator.runner import validate_plan
from specs import video_spec

from common import CLIENT, PROTOCOL, require


def seed(secret, set_id, label):
    return int(hashlib.sha256(f"{secret}/{set_id}/{label}".encode()).hexdigest()[:8], 16) >> 1


def build(set_id, secret):
    short = re.fullmatch(r"probe(\d+)|cal(\d+)-g(\d+)", set_id)
    require(short or set_id in ("warm", "main"), "unknown_set", set_id, "The protocol names a set no plan exists for")
    spec = video_spec.load_spec(CLIENT / PROTOCOL["client"]["spec"])
    plan = video_spec.plan_for(spec, PROTOCOL["client"]["base_set"])
    by_id = {case["case_id"]: case for case in plan["cases"]}
    warmup = plan.pop("warmup_case")
    cases = [warmup] if set_id == "warm" else [by_id[case_id] for case_id in PROTOCOL["cases"]]
    # A cal set repeats its probe set's seeds: only the guidance scales differ between the two.
    seeds_of = f"probe{short[2]}" if short and short[2] else set_id
    plan["cases"] = [{**case, "seed": seed(secret, seeds_of, case["case_id"])} for case in cases]
    plan["plan_id"] = f"wan22-rsi-{set_id}"
    plan["warmup_runs"] = 0
    generation = plan["generation"]
    if short:
        generation["num_inference_steps"] = int(short[1] or short[2])
    if short and short[3]:
        for scale in ("guidance_scale", "guidance_scale_2"):
            generation[scale] *= 1 + int(short[3]) / 1000
    return validate_plan(plan)
