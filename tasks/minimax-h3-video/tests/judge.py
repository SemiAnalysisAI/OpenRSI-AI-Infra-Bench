"""Turn the two sessions of one Judge run into a tier and a reward. Arithmetic only: no file, no GPU, no clip.

Both sessions ran on the same GPUs, image, prompts and seeds: the candidate's source first, then the stock source,
which is the baseline. reward = stock p50 / candidate p50 of the main set when the candidate reaches a tier, else 0.

  EXACT (2)  every main clip is byte-identical to the stock clip.
  NEAR  (1)  the stock session measured, on this run's prompts and seeds, how far a tolerated flow-shift error moves
             each probe clip (sets.near_reference). Each probe clip that differs from the stock clip is compared with
             the tolerated set's clip of the same prompt and seed: its PSNR against the stock clip may be lower than
             that clip's by at most the allowance, on average over the set's changed clips. The picture
             (mean_allowance_db) and the sound (audio_mean_allowance_db) are held to this separately. A clip with a
             higher PSNR than its tolerated clip counts as 0 in that average and unchanged clips are left out, so one
             destroyed clip cannot hide behind either. The main set's mean picture PSNR over its changed clips
             reaches min_mean_psnr_db, which only rejects garbage.

Both tiers also need two timing checks, on each set's fastest clip because p50 is too noisy for them. The probes give
the seconds per step between them and, by extrapolating to zero steps, the seconds of a clip that no step accounts for.
  step rate   the seconds per step after the longest probe, over the seconds per step between the probes, lie at
              most step_rate_tolerance (relative) below the baseline's ratio. Skipped or cached late steps lower
              that ratio. A ratio above the baseline's is no fault: faster late steps cannot cause it, and the delay
              on the short probe that would shows up in the fixed time.
  fixed time  the seconds per step between the probes are positive, and the seconds outside the steps exceed the
              baseline's by at most fixed_time_tolerance_s. A delay added to the short probe, which would hide
              skipped late steps from the step rate, shows up here.

A stock session that cannot serve as a baseline raises an infrastructure Failure, and no reward is written: a probe
that does not take longer with more steps, a tolerated set that was not compared, or a tolerated clip that the flow
shift error left unchanged while the candidate's clip changed, so that nothing was measured for it.
"""
from common import PSNR_CAP, Failure, require

TIERS = ("NONE", "NEAR", "EXACT")
# Per stream: the clip field compared, the protocol threshold that bounds its gap, the name of the reported number.
STREAMS = (("psnr_mean_db", "mean_allowance_db", "psnr_gap_db"), ("audio_psnr_db", "audio_mean_allowance_db", "audio_psnr_gap_db"))


def compared(metric, guard):
    return guard["pass"] and guard["compared"] == metric["valid"]


def step_times(metric, main_set, probes):
    """Seconds per step between the probes, seconds per step after the longest probe, seconds outside the steps."""
    by_steps = sorted(probes, key=lambda s: metric[s]["steps"])
    short, long = by_steps[0], by_steps[-1]

    def per_step(a, b):
        return (metric[b]["latency_min_s"] - metric[a]["latency_min_s"]) / (metric[b]["steps"] - metric[a]["steps"])

    early = per_step(short, long)
    return early, per_step(long, main_set), metric[short]["latency_min_s"] - metric[short]["steps"] * early


def gaps(clips, tolerated_clips, field, tolerated):
    """For each clip whose stream differs from the stock clip's: the dB by which it lies further from the stock clip
    than the tolerated set's clip of the same prompt and seed, and 0 when it lies closer, so a clip close to its
    stock clip cannot pay for a bad one."""
    changed = [case for case, clip in clips.items() if clip[field] < PSNR_CAP]
    blind = [case for case in changed if tolerated_clips[case][field] >= PSNR_CAP]
    if blind:
        raise Failure("infrastructure", "blind_tolerance", tolerated, "The flow-shift error left stock clips unchanged, so this run measured no tolerance for them", cases=blind, field=field)
    return [max(0.0, tolerated_clips[case][field] - clips[case][field]) for case in changed]


def verdict(run, base, protocol):
    """(numbers, tier, reasons) for a candidate session whose sets all completed, against a completed stock session."""
    sets, limits = protocol["sets"], protocol["thresholds"]
    main_set, probes = sets["main"], sets["probes"]
    metric, guard = run["metric"], run["guard"]
    for probe, tolerated in sets["near_reference"].items():
        require(compared(base["metric"][tolerated], base["guard"][tolerated]), "tolerance_not_compared", tolerated, "A tolerated clip does not match its stock clip's shape")
    base_early, base_late, base_fixed = step_times(base["metric"], main_set, probes)
    require(min(base_early, base_late) > 0, "stock_step_time", main_set, "The stock session does not take longer with more steps")

    m, g = metric[main_set], guard[main_set]
    base_p50 = base["metric"][main_set]["latency_p50_s"]
    reasons = [f"{s}: not every clip matches its stock clip's frame count, geometry and audio length" for s in [main_set, *probes] if not compared(metric[s], guard[s])]
    numbers = {
        "valid": int(not reasons),
        "p50_s": m["latency_p50_s"],
        "sd_s": m["latency_sd_s"],
        "video_s_per_gpu_hour": m["video_s_per_gpu_hour"],
        "clips": m["scheduled"],
        "identical_clips": g["identical"],
        "baseline_p50_s": base_p50,
        "speedup": base_p50 / m["latency_p50_s"],
    }
    for s in [main_set, *probes]:
        for field in ("mean_psnr_db", "worst_clip_psnr_db", "worst_psnr_db", "worst_audio_psnr_db"):
            numbers[f"{field}_{s}"] = guard[s][field]

    tier = 0
    if not reasons:
        misses = []
        early, late, fixed = step_times(metric, main_set, probes)
        if early <= 0:
            misses.append(f"the probes give {early:.3f} s per step between them: it must be positive")
        else:
            drift, excess = late / early / (base_late / base_early) - 1, fixed - base_fixed
            numbers.update(step_rate_drift=drift, fixed_time_excess_s=excess)
            limit, slack = limits["step_rate_tolerance"], limits["fixed_time_tolerance_s"]
            if drift < -limit:
                misses.append(f"step-rate ratio is {drift:+.2%} off the baseline's, limit -{limit:.2%}")
            if excess > slack:
                misses.append(f"a clip spends {excess:.2f} s more outside its steps than the baseline, limit {slack} s")
        differ = m["scheduled"] - g["identical"]
        if differ:
            reasons.append(f"not EXACT: {differ} of {m['scheduled']} {main_set} clips differ from the stock clips")
            if g["mean_psnr_db"] < limits["min_mean_psnr_db"]:
                misses.append(f"{main_set}: mean PSNR {g['mean_psnr_db']:.2f} dB is below {limits['min_mean_psnr_db']} dB")
            for probe, tolerated in sets["near_reference"].items():
                for field, threshold, name in STREAMS:
                    values = gaps(guard[probe]["clips"], base["guard"][tolerated]["clips"], field, tolerated)
                    if not values:
                        continue
                    gap = numbers[f"{name}_{probe}"] = sum(values) / len(values)
                    if gap > limits[threshold]:
                        misses.append(f"{probe}: {field} of its changed clips lies {gap:.2f} dB further from the stock clips than {tolerated}, limit {limits[threshold]} dB")
        reasons += misses
        tier = 0 if misses else 1 if differ else 2
    rewards = {"reward": numbers["speedup"] if tier else 0.0, "tier": tier, **numbers}
    return {k: v for k, v in rewards.items() if v is not None}, tier, reasons
