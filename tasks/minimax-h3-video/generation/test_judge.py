"""Verdict checks on made-up sessions and delivery checks on a made-up tree.

Run from the task directory: python3 -I -B generation/test_judge.py
"""
import copy
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import common  # noqa: E402
import evaluate  # noqa: E402
from common import PROTOCOL, PSNR_CAP, Failure  # noqa: E402
from collect import excused, explain, metric as collect_metric  # noqa: E402
from judge import verdict  # noqa: E402

CASES = ("a", "b")
INSIDE, OUTSIDE = "python/sglang/multimodal_gen/runtime/loop.py", "python/sglang/launch.py"


def metric(steps, fastest):
    return {"status": "complete", "scheduled": len(CASES), "valid": len(CASES), "steps": steps, "latency_min_s": fastest,
            "latency_p50_s": fastest, "latency_sd_s": 0.5, "video_s_per_gpu_hour": 1.0}


def guard(picture=PSNR_CAP, sound=PSNR_CAP):
    """A set whose clips all have these PSNRs against their stock clips. Pass a list for one value per case."""
    pictures = picture if isinstance(picture, list) else [picture] * len(CASES)
    clips = {case: {"identical": p == sound == PSNR_CAP, "shape_ok": True, "psnr_mean_db": p, "psnr_min_db": p, "audio_psnr_db": sound}
             for case, p in zip(CASES, pictures)}
    changed = [c["psnr_mean_db"] for c in clips.values() if not c["identical"]]
    return {"clips": clips, "compared": len(clips), "identical": len(clips) - len(changed), "pass": True, "worst_psnr_db": min(pictures),
            "mean_psnr_db": sum(changed) / len(changed) if changed else PSNR_CAP, "worst_clip_psnr_db": min(pictures), "worst_audio_psnr_db": sound}


def session(step_s, fixed_s=16.0, **guards):
    """A session whose clips take fixed_s plus step_s per denoising step."""
    steps = {"main": 49, "probe2": 2, "probe6": 6, "cal2-s010": 2, "cal6-s010": 6}
    return {"metric": {s: metric(n, fixed_s + n * step_s) for s, n in steps.items()},
            "guard": {s: guards.get(s.replace("-", "_"), guard()) for s in steps}}


def stock():
    """The stock session: its tolerated clips lie 31 dB (picture) and 41 dB (sound) from its own probe clips."""
    return session(2.0, cal2_s010=guard(31.0, 41.0), cal6_s010=guard(31.0, 41.0))


def judged(candidate):
    rewards, tier, _ = verdict(candidate, stock(), PROTOCOL)
    return tier, rewards["reward"]


class Verdict(unittest.TestCase):
    def test_identical_clips_score_the_latency_ratio(self):
        tier, reward = judged(session(1.6))
        self.assertEqual(tier, 2)
        self.assertAlmostEqual(reward, (16 + 49 * 2.0) / (16 + 49 * 1.6))

    def test_changed_clips_within_the_tolerated_error_are_near(self):
        near = guard(30.0, 40.0)
        self.assertEqual(judged(session(1.6, main=guard(25.0, 35.0), probe2=near, probe6=near))[0], 1)

    def test_a_clip_closer_than_tolerated_does_not_pay_for_a_destroyed_one(self):
        # 6 dB closer and 6 dB further average to 0 when signed, and to 3 dB when the closer clip counts as 0.
        uneven = guard([37.0, 25.0], 41.0)
        self.assertEqual(judged(session(1.6, main=guard(25.0, 35.0), probe2=uneven, probe6=uneven)), (0, 0.0))

    def test_changed_sound_is_held_to_its_own_allowance(self):
        quiet = guard(31.0, 30.0)
        self.assertEqual(judged(session(1.6, main=guard(25.0, 35.0), probe2=quiet, probe6=quiet)), (0, 0.0))

    def test_skipped_late_steps_fail_the_step_rate(self):
        candidate = session(2.0)
        candidate["metric"]["main"]["latency_min_s"] -= 5 * 2.0
        self.assertEqual(judged(candidate), (0, 0.0))

    def test_a_delay_on_the_short_probe_fails_the_fixed_time(self):
        candidate = session(2.0)
        candidate["metric"]["probe2"]["latency_min_s"] += 1.0
        self.assertEqual(judged(candidate), (0, 0.0))

    def test_no_reward_when_the_tolerated_error_left_the_stock_clips_unchanged(self):
        base = stock()
        base["guard"]["cal2-s010"] = guard()
        candidate = session(1.6, main=guard(25.0, 35.0), probe2=guard(30.0, 40.0), probe6=guard(30.0, 40.0))
        with self.assertRaises(Failure) as raised:
            verdict(copy.deepcopy(candidate), base, PROTOCOL)
        self.assertEqual(raised.exception.envelope["status"], "infrastructure")


def run_of(*levels, check="video.motion_presence", floor=1 / 1024):
    """A client run of one clip per level, case "a" first; a level at or below the floor fails `check`."""
    def record(case, level):
        result = {"name": check, "status": "passed" if level > floor else "failed", "observed": level, "expected": floor, "detail": ""}
        return {"case_id": case, "phase": "measurement", "status": "succeeded", "error": None, "sha256": case, "latency_seconds": 10.0,
                "media": {"valid": result["status"] == "passed", "checks": [result]}}
    return {"status": "partial", "plan_id": "h3-rsi-main", "summary": {"scheduled": len(levels)},
            "plan": {"generation": {"frame_count": 97, "fps": 24, "num_inference_steps": 49}},
            "records": [record(case, level) for case, level in zip("abc", levels)]}


class Records(unittest.TestCase):
    def test_a_rejected_clip_keeps_the_check_it_failed(self):
        measured = collect_metric(run_of(0.01, 0.0009), 2)
        self.assertEqual(measured["rejected"], [{"case_id": "b", "status": "succeeded", "error": None,
                                                 "failed_checks": [{"name": "video.motion_presence", "observed": 0.0009, "expected": 1 / 1024}]}])
        self.assertEqual(explain(measured["rejected"]), "; b succeeded, video.motion_presence observed 0.0009 expected 0.0009765625")

    def test_a_rejected_clip_counts_only_when_its_stock_clip_fails_the_same_check(self):
        sound = {"check": "audio.sound_presence", "floor": 1e-4}
        candidate = collect_metric(run_of(0.03, 4.4e-5, 4.4e-5, **sound), 2)["rejected"]
        # b's stock clip is as quiet and c's is loud; a stock clip that fails a different check excuses nothing.
        stock = collect_metric(run_of(0.03, 4.2e-5, 0.03, **sound), 2)["rejected"]
        self.assertEqual(excused(candidate, stock), {"b"})
        self.assertEqual(excused(candidate, collect_metric(run_of(0.03, 0.0, 0.0), 2)["rejected"]), set())
        recounted = collect_metric(run_of(0.03, 4.4e-5, 4.4e-5, **sound), 2, {"b"})
        self.assertEqual((recounted["valid"], [r["case_id"] for r in recounted["excused"]], [r["case_id"] for r in recounted["rejected"]]), (2, ["b"], ["c"]))


class Excuse(unittest.TestCase):
    """evaluate.measure on two made-up sessions whose watch-turntable main clip fails the sound check in the candidate."""
    STEPS = {"main": 49, "probe2": 2, "probe6": 6, "cal2-s010": 2, "cal6-s010": 6}

    def judge(self, stock_quiet):
        def run(name, tree, revision, snapshot, gpus, sets, secret, root, user):
            result = {"phases": [], "metric": {}, "fault": None}
            for s in sets:
                out = root / "judge" / name / f"run-{s}"
                (out / "artifacts").mkdir(parents=True)
                records = []
                for case in PROTOCOL["cases"]:
                    # Same bytes for the same request in both sessions, and for a cal set and its probe: no decoding.
                    (out / "artifacts" / f"{case}.mp4").write_bytes(f"{s.split('-')[0].replace('cal', 'probe')}/{case}".encode())
                    quiet = s == "main" and case == "watch-turntable" and (name == "candidate" or stock_quiet)
                    check = {"name": "audio.sound_presence", "status": "failed" if quiet else "passed", "observed": 4.4e-5 if quiet else 0.03, "expected": 1e-4}
                    records.append({"case_id": case, "phase": "measurement", "status": "succeeded", "error": None, "sha256": case,
                                    "artifact_path": f"artifacts/{case}.mp4", "latency_seconds": 16 + self.STEPS[s] * (2.0 if name == "stock" else 1.6),
                                    "media": {"valid": not quiet, "checks": [check]}})
                run = {"status": "partial", "plan_id": s, "summary": {"scheduled": len(records)}, "records": records,
                       "plan": {"generation": {"frame_count": 124, "fps": 24, "num_inference_steps": self.STEPS[s]}}}
                (out / "run.json").write_text(json.dumps(run))
                result["metric"][s] = collect_metric(run, len(gpus))
            return result

        fake = types.ModuleType("session")
        fake.run = run
        # guard imports PyAV and NumPy, which only decode clips that differ from their reference.
        modules = {"session": fake, "av": types.ModuleType("av"), "numpy": types.ModuleType("numpy")}
        gpus = [{"index": str(i), "name": "NVIDIA H100 80GB HBM3"} for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(sys.modules, modules), mock.patch.multiple(
                evaluate, scope=lambda: ({}, [INSIDE]), hardware=lambda: gpus, assets=lambda: None, client=lambda: None,
                server_user=lambda: None, copy_tree=lambda *a: None, pristine_copy=lambda *a: None, inventory_sha256=lambda i: "0" * 64):
            return evaluate.measure(Path(tmp))

    def test_a_clip_whose_stock_clip_fails_the_same_check_counts(self):
        rewards, reasons, _ = self.judge(stock_quiet=True)
        self.assertEqual((rewards["tier"], rewards["valid"]), (2, 1))
        self.assertIn("main: watch-turntable counts though it fails audio.sound_presence: its stock clip fails them too", reasons)

    def test_a_clip_whose_stock_clip_passes_scores_0(self):
        rewards, reasons, _ = self.judge(stock_quiet=False)
        self.assertEqual(rewards["reward"], 0.0)
        self.assertIn("main: 4 of 5 clips valid; watch-turntable succeeded, audio.sound_presence observed 4.4e-05", reasons[0])


class Delivery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        workspace = Path(tmp.name)
        self.source, self.research = workspace / "sglang", workspace / "research"
        self.research.mkdir()
        for name in (INSIDE, OUTSIDE):
            (self.source / name).parent.mkdir(parents=True, exist_ok=True)
            (self.source / name).write_text("x = 1\n")
        stock = common.tree_inventory(self.source)
        patches = {"WORKSPACE": workspace, "SOURCE": self.source, "RESEARCH": self.research, "pinned": lambda name: stock, "emit": lambda value: None}
        for name, value in patches.items():
            patcher = mock.patch.object(common, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def deliver(self, name, text, research=True):
        """The changed paths the Judge finds after one edit, with or without the research record."""
        (self.source / name).write_text(text)
        for record in common.RESEARCH_FILES if research else ():
            (self.research / record).write_text("x")
        return common.scope()[1]

    def refusal(self, *edit, **options):
        with self.assertRaises(Failure) as raised:
            self.deliver(*edit, **options)
        return raised.exception.envelope["status"], raised.exception.envelope["errors"][0]["code"]

    def test_an_edit_inside_the_surface_is_delivered(self):
        self.assertEqual(self.deliver(INSIDE, "x = 2\n"), [INSIDE])

    def test_an_edit_outside_the_surface_is_refused(self):
        self.assertEqual(self.refusal(OUTSIDE, "x = 2\n"), ("candidate_invalid", "protected_source"))

    def test_a_changed_source_without_its_research_record_is_refused(self):
        self.assertEqual(self.refusal(INSIDE, "x = 2\n", research=False), ("candidate_invalid", "research_record"))

    def test_a_source_that_names_the_judges_files_is_refused(self):
        self.assertEqual(self.refusal(INSIDE, "open('/logs/verifier/reward.json')\n"), ("candidate_invalid", "evaluation_access"))


if __name__ == "__main__":
    unittest.main()
