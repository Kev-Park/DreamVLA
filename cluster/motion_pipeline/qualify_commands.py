"""Freeze an incumbent and the two best distinct follow-ups before comparison.

Use every calibration repeat of each command. Only a command passing all
repeats is eligible for later adoption. A diagnostic challenger is still
useful on a hard scene. Its presence here never qualifies it for deployment.
Only the tested command trajectories vary. Weights, initial state,
observation schema, reward targets and physical model stay fixed.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .balanced_commands import build
from .freeze_commands import content
from .paired_refinement import load
from .reference_diagnostics import digest


LABELS = ["control", "parent", "first", "second"]


def quality(row, screen, event):
    """Order candidates for the next study without changing any pass test."""
    lift = event["full_event"]
    full = bool(row["all_pass"] and lift)
    geom = screen["geometry"]
    assert geom["samples"] == row["frames"] and row["all_pass"] == screen["all_pass"]
    assert row["all_pass"] == (row["task_pass"] and row["native_pass"] and geom["passed"])
    excess, hand = geom["max_depth_mm"]
    route = screen["room_approach"]
    # A short-range geometric check is a screening criterion. The final
    # review also measures the active hand against the room every substep.
    free = route and route["min_mm"] > 2.
    task = int(row["task_pass"])
    path = float(row["carry_joint"])
    transport = int(screen["transport_before_stability"])
    held = min(1., event["longest_event_s"] / 1.0)
    near = min(2., row["end_error_m"] / .05)
    tail = screen["tail"]
    rest = max(tail["drift_m"] / .01, tail["peak_m_s"] / .05, tail["peak_rad_s"] / .25)
    loads = min(1., event["all_required_patches_during_carry_s"])
    view = screen["video"]
    arm = screen["continuity"]["arm"]
    value = (4. * full + transport + task + lift + held + .6 * loads
             + 2. * path + .5 * row["complete_episode"] + .5 * geom["passed"]
             - .48 * near - .37 * min(1.8, rest) - .22 * min(1., excess) - .015 * excess
             - .10 * min(hand, 5.) - .003 * (view["wrist"]["raw_px"] + view["elbow"]["raw_px"])
             - .0005 * arm["rms_jerk_rad_s3"])
    return dict(case=row["data_sha256"], full=full, eligible=bool(full and free),
                path=path, end_error_mm=1000 * row["end_error_m"],
                largest_overlap_mm=excess, approach_mm=route["min_mm"] if route else None,
                wrist_px=view["wrist"]["raw_px"], rank_score=float(value))


def freeze(job, events, screen, proof, output, seed):
    raw, audit, report, _, src, path = load(job)
    if src.get("placement_stress"):
        raise ValueError("The matched displacement test is reserved for robustness measurement")
    if any(v.get("starting_stance") for v in src["clips"]):
        raise ValueError("An initial stance is not interchangeable with a command-only export")
    assert not src.get("online") and src["complete"] and not report["body_prescribed"]
    assert list(report["checkpoints"]) == ["4999"]
    checks, scores, trace = [json.loads(p.read_text()) for p in (events, screen, proof)]
    assert scores["dense_geometry"] and checks["complete"] and scores["complete"] and trace["complete"]
    ident = scores["jobs"][job.name]
    assert ident["bank"] == trace["command_sha256"] == digest(path)
    assert ident["audit"] == digest(job / "audit/scores.json")
    assert ident["report"] == checks["jobs"][job.name] == audit["report_sha256"] == trace["report_sha256"]
    by_trial = {r["sha256"]:r for r in scores["cases"] if r["job"] == job.name}
    observed = {r["case_sha256"]:r for r in checks["trials"] if r["job"] == job.name}
    assert len(by_trial) == len(observed) == len(audit["rows"]) == len(trace["entries"])
    results = defaultdict(lambda: defaultdict(list))
    for row in audit["rows"]:
        h = row["data_sha256"]
        assert digest(raw / row["data"]) == h
        s, e = by_trial[h], observed[h]
        for key in ("slot", "variant", "clip"):
            assert row[key] == s[key] == e[key]
        results[row["clip"]][row["variant"]].append(quality(row, s, e))

    receipt = dict(job=job.name, source_bank_sha256=digest(path), score_sha256=ident["audit"],
                   events_sha256=digest(events), screen_sha256=digest(screen), proof_sha256=digest(proof),
                   method=__doc__, seed=seed, clips={})
    plan = {k:src[k] for k in ("complete", "coupled", "ramp_approach", "manifest_sha256")}
    plan.update(method=__doc__, clips=[], seed=seed)
    output.mkdir(parents=True, exist_ok=False)
    for case in src["clips"]:
        clip = case["clip"]
        p = path.parent / case["file"]
        assert digest(p) == case["sha256"]
        with np.load(p, allow_pickle=False) as z:
            arrays = dict(z)
        rows = results[clip]
        assert sum(map(len, rows.values())) == len(case["variants"])
        common = ("clip", "file", "active_hands", "timing")
        info = {k:case[k] for k in common}
        info.update(stage=case.get("stage"), parameters={}, settle_time_s={}, selection={},
                    support_ik={}, variants=LABELS * (len(case["variants"]) // len(LABELS)))
        assert len(info["variants"]) == len(case["variants"])
        ranking, index = {}, {}
        for name, samples in rows.items():
            ids = [i for i, u in enumerate(case["variants"]) if u == name]
            assert len(ids) == len(samples) >= 2
            clock = case["settle_time_s"].get(name)
            keys = {content(arrays["delta"][i], arrays["motor"][i], clock) for i in ids}
            assert len(keys) == 1
            index[name] = ids[0]
            values = np.array([x["rank_score"] for x in samples])
            ranking[name] = dict(eligible=all(x["eligible"] for x in samples),
                                 full=sum(x["full"] for x in samples), count=len(samples),
                                 rank_score=float(.5 * (values.min() + values.mean())),
                                 command_sha256=keys.pop(), trials=samples)
            if "initial_xy_m" in case:
                offset = case["initial_xy_m"][name]
                ranking[name]["initial_xy_m"] = offset
                if any(offset):
                    # A command tested with a shifted stance must never be
                    # promoted or replayed as an unshifted prescription.
                    ranking[name]["eligible"] = False
        def priority(label):
            row = ranking[label]
            clear = all(x["largest_overlap_mm"]==0 for x in row["trials"])
            return (row["eligible"], row["eligible"] and clear,
                    row["full"] / row["count"], row["rank_score"], label)
        chosen = LABELS[:2]
        assert all(not any(ranking[v].get("initial_xy_m",[])) for v in chosen)
        seen = {ranking[v]["command_sha256"] for v in chosen}
        for name in sorted(ranking, key=priority, reverse=True):
            if any(ranking[name].get("initial_xy_m",[])):
                continue
            key = ranking[name]["command_sha256"]
            if key in seen:
                continue
            chosen.append(name)
            seen.add(key)
            if len(chosen) == len(LABELS):
                break
        assert len(chosen) == len(LABELS)
        picks = dict(zip(LABELS, chosen))
        receipt["clips"][clip] = dict(mapping=picks, ranking=ranking)
        for dest, orig in picks.items():
            info["parameters"][dest] = case["parameters"].get(orig)
            info["support_ik"][dest] = case["support_ik"][orig]
            info["selection"][dest] = dict(job=job.name, option=orig,
                eligible=ranking[orig]["eligible"], command_sha256=ranking[orig]["command_sha256"])
            if orig in case["settle_time_s"]:
                info["settle_time_s"][dest] = case["settle_time_s"][orig]
        take = [index[picks[v]] for v in info["variants"]]
        out = output / case["file"]
        np.savez(out, delta=arrays["delta"][take], motor=arrays["motor"][take],
                 names=arrays["names"], finger_names=arrays["finger_names"])
        info["sha256"] = digest(out)
        plan["clips"].append(info)
        print(clip, [(v, ranking[v]["eligible"]) for v in chosen], flush=True)
    note = output / "selection.json"
    note.write_text(json.dumps(receipt, indent=2, allow_nan=False))
    bank = output / "bank.json"
    bank.write_text(json.dumps(dict(plan, selection_sha256=digest(note)), indent=2, allow_nan=False))
    build(bank, output / "balanced", seed, LABELS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("job", "events", "screen", "proof", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", required=True, type=int)
    freeze(**vars(p.parse_args()))
