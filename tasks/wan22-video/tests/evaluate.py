"""The Judge of one submission: check the delivery, run the candidate's session, then the stock session, and score.
A candidate clip that fails a client media check counts only when the stock clip of the same request fails it too.

Exit 0 with /logs/verifier/reward.json for an eligible result, the 0 of a submission that breaks a rule included.
Exit 1 and write no reward when the Judge itself could not measure. Every line of stdout is one JSON object: the
phases reached, then the verdict or the failure. /logs/verifier/judge.json holds every number behind the verdict and
/logs/verifier/server-<session>.log the end of each server's log.
"""
import json
import os
import pwd
import secrets
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CLIENT, PRISTINE, PROTOCOL, SERVER_USER, SOURCE, Failure, assets, client, copy_tree, emit,  # noqa: E402
                    hardware, inventory_sha256, pristine_copy, report, require, scope)
from judge import TIERS, verdict  # noqa: E402

VERIFIER = Path("/logs/verifier")
LOG_TAIL_BYTES = 1 << 20
ZERO = {"reward": 0.0, "tier": 0, "valid": 0}


def server_user():
    """The uid and gid the server sessions run as, or None when the operator runs them under the Judge's own."""
    if os.environ.get("RSI_WAN22_SINGLE_UID") == "1":
        return None
    try:
        entry = pwd.getpwnam(SERVER_USER)
    except KeyError:
        entry = None
    require(entry is not None and os.geteuid() == 0, "server_user", "/etc/passwd",
            f"The Judge must run as root in an image that has the {SERVER_USER} user. On a runtime with a single uid the operator sets RSI_WAN22_SINGLE_UID=1.")
    return entry.pw_uid, entry.pw_gid


def measure(scratch):
    """(rewards, reasons, detail) of the submission in /workspace."""
    inventory, changed = scope()
    gpus = hardware()
    snapshot = assets()
    client()
    user = server_user()
    # Only now, after the client tree matched its pin, is its code imported.
    sys.path.insert(1, str(CLIENT / "video-generation"))
    import collect
    import guard
    import session

    sets = PROTOCOL["sets"]
    scored, tolerated = [sets["main"], *sets["probes"]], list(sets["near_reference"].values())
    runs = scratch / "judge"
    # The sessions' user reaches its tree and its home by name. It can list nothing here and open nothing in judge/.
    scratch.chmod(0o711)
    runs.mkdir(mode=0o700)
    copy_tree(inventory, SOURCE, scratch / "candidate")
    pristine_copy(scratch / "stock")
    secret = secrets.token_hex(16)
    detail = {"isolation": "separate_uid" if user else "single_uid", "pristine": not changed, "gpus": gpus}

    candidate = detail["candidate"] = session.run("candidate", scratch / "candidate", inventory_sha256(inventory)[:40], snapshot, gpus, scored, secret, scratch, user)
    if candidate["fault"]:
        require(changed, "pristine_session", SOURCE, "The unchanged source failed its own session", fault=candidate["fault"])
        return dict(ZERO), [f"candidate session: {candidate['fault']}"], detail
    stock = detail["stock"] = session.run("stock", scratch / "stock", PROTOCOL["source"]["revision"], snapshot, gpus, scored + tolerated, secret, scratch, user)
    require(not stock["fault"], "stock_session", PRISTINE, "The stock session failed, so this run has no baseline", fault=stock["fault"])

    # The stock source is the baseline, so every clip it delivered counts, media checks failed or not. A candidate
    # clip counts when it fails only checks that its stock clip fails too; any other rejected clip scores 0.
    excused = {"stock": {s: {r["case_id"] for r in stock["metric"][s]["rejected"]} for s in scored + tolerated},
               "candidate": {s: collect.excused(candidate["metric"][s]["rejected"], stock["metric"][s]["rejected"]) for s in scored}}
    for name, result in (("stock", stock), ("candidate", candidate)):
        for s, cases in excused[name].items():
            result["metric"][s] = collect.metric(collect.load(runs / name / f"run-{s}"), len(gpus), cases)
    rejected = {s: candidate["metric"][s] for s in scored if candidate["metric"][s]["rejected"]}
    if rejected:
        require(changed, "pristine_session", SOURCE, "The unchanged source's clips failed media checks that the stock session's passed", rejected=rejected)
        return dict(ZERO), [f"candidate session: {s}: {m['valid']} of {m['scheduled']} clips valid{collect.explain(m['rejected'])}" for s, m in rejected.items()], detail

    candidate["guard"] = {s: guard.compare_runs(runs / "stock" / f"run-{s}", runs / "candidate" / f"run-{s}", excused["stock"][s], excused["candidate"][s]) for s in scored}
    stock["guard"] = {t: guard.compare_runs(runs / "stock" / f"run-{probe}", runs / "stock" / f"run-{t}", excused["stock"][probe], excused["stock"][t])
                      for probe, t in sets["near_reference"].items()}
    rewards, tier, reasons = verdict(candidate, stock, PROTOCOL)
    reasons += [f"{s}: {r['case_id']} counts though it fails {', '.join(c['name'] for c in r['failed_checks'])}: its stock clip fails them too"
                for s in scored for r in candidate["metric"][s]["excused"]]
    if not changed:
        # The reference submission is the stock source: it scores exactly 1, and its measured ratio is the noise.
        require(tier > 0, "pristine_verdict", SOURCE, "The unchanged source did not pass its own guard", reasons=reasons, numbers=rewards)
        rewards["reward"] = 1.0
    return rewards, reasons, detail


def keep_logs(scratch):
    for log in scratch.glob("judge/*/server.log"):
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - LOG_TAIL_BYTES))
            (VERIFIER / f"server-{log.parent.name}.log").write_bytes(stream.read())


def main():
    reward, scratch = VERIFIER / "reward.json", None
    try:
        require(not reward.exists(), "stale_reward", reward, "The Judge must begin with an empty reward destination")
        scratch = Path(tempfile.mkdtemp(prefix="rsi-wan22-"))
        try:
            rewards, reasons, detail = measure(scratch)
        except Failure as failure:
            if failure.envelope["status"] != "candidate_invalid":
                raise
            rewards, reasons, detail = dict(ZERO), [failure.envelope["errors"][0]["condition"]], failure.envelope
        finally:
            keep_logs(scratch)
            shutil.rmtree(scratch)
        (VERIFIER / "judge.json").write_text(json.dumps({"rewards": rewards, "reasons": reasons, "detail": detail}, allow_nan=False, indent=1))
        with open(reward, "x", encoding="utf-8") as stream:
            json.dump(rewards, stream, allow_nan=False)
        emit({"status": "evaluated", "tier_name": TIERS[rewards["tier"]], "reasons": reasons, **rewards})
        return 0
    except Exception as error:  # the Judge could not measure: say why and publish no reward
        report(error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
