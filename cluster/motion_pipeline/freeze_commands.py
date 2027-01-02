"""Freeze two calibration choices and exact controls for prospective replay.

No optimization on the confirmation episodes. Retain ALL repeats, even early
terminations. The two selections emphasize different things; if they pick
the same command, the duplicate is a replicate and must be identified as such.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from .balanced_commands import build
from .clearance_design import read_calibration, signature
from .paired_refinement import load
from .reference_diagnostics import digest


LABELS = ("control", "replay", "progress", "clearance")


def content(delta, motor, clock):
    """Hash executed commands, including their physical time parameterization."""
    h = hashlib.sha256()
    for a in (delta, motor, [] if clock is None else clock):
        x = np.ascontiguousarray(a, dtype="<f8")
        assert np.isfinite(x).all()
        h.update(str(x.shape).encode("ascii"))
        h.update(x.tobytes())
    return h.hexdigest()


def rank(samples):
    # The first rule gives priority to a complete pickup. The second seeks
    # a route with clearance, requiring some evidence of a lift whenever
    # there is one. Both use camera and collision data from the entire trial.
    # Give no credit for using shorter traces as a way of avoiding overlap.
    def grade(k):
        v = samples[k]
        z = np.array(v["metrics"])
        contact, transport, goal, geom, video, full = z.T
        lift, end, clear, task, path, gap = np.array(v["observed"], float).T
        def conservative(x):
            return float(x.mean() - .25*x.std())
        success = 2.*lift + 1.2*path + 1.7*task + 5.*full
        body = .65*contact + transport + goal + video
        return dict(repeats=len(z), lifted=int(lift.sum()), task=int(task.sum()),
                    full=int(full.sum()), clear=int(clear.sum()),
                    progress=conservative(body + success + .8*geom),
                    clearance=conservative(.58*body + .37*success + 2.*geom
                                    + 2.6*clear + 1.35*end + 1.45*gap))
    report = {k:grade(k) for k in samples}
    lifted = [k for k,v in report.items() if v["lifted"]]
    choose = lambda score:max(lifted or list(report), key=lambda k:(report[k][score], k))
    return {k:choose(k) for k in LABELS[2:]}, report


def freeze(history, output, seed):
    banks, clips, receipt = {}, defaultdict(dict), []
    parent = {}
    for job, events, screen, proof in history:
        spec, source, pool, identity = read_calibration(job, events, screen, proof)
        _, audit, doc, _, bank, path = load(job)
        assert not bank.get("online")
        assert job.name not in banks
        eligibility = (signature(spec), source, bank["manifest_sha256"],
                       bank["ramp_approach"], bank["coupled"], doc["assets_sha256"],
                       doc["checkpoints"], doc["observation_noise"], doc["sonic_sha256"])
        if receipt:
            assert eligibility == baseline
        else:
            baseline = eligibility
        receipt.append(dict(identity, path=str(path.absolute())))
        banks[job.name] = (bank, path, spec)
        e = {v["case_sha256"]:v for v in json.loads(events.read_text())["trials"] if v["job"]==job.name}
        g = {v["sha256"]:v for v in json.loads(screen.read_text())["cases"] if v["job"]==job.name}
        for clip, z in spec.items():
            data = path.parent / z["file"]
            assert digest(data) == z["sha256"]
            with np.load(data, allow_pickle=False) as a:
                by_label = defaultdict(list)
                for i, label in enumerate(z["variants"]):
                    key = content(a["delta"][i], a["motor"][i], z["settle_time_s"].get(label))
                    by_label[label].append(key)
                assert all(len(set(k)) == 1 for k in by_label.values())
            for label in LABELS[:2]:
                assert parent.setdefault((clip,label), by_label[label][0]) == by_label[label][0]
            for row in pool[clip]:
                label = row["label"]
                k = by_label[label][0]
                dest = clips[clip].setdefault(k, dict(job=job.name, label=label, metrics=[],
                                                      observed=[], episodes=[]))
                assert len(row["hashes"]) == len(row["metric"]) == len(by_label[label])
                for h, metric in zip(row["hashes"], row["metric"]):
                    assert h not in dest["episodes"]
                    trial = g[h]
                    gap = trial["table_approach"]
                    room = 0. if not gap else min(1., gap["min_mm"]/35.) - gap["fraction_below_15mm"]
                    assert trial["variant"] == label and e[h]["variant"] == label
                    complete = next(r["complete_episode"] for r in audit["rows"] if r["data_sha256"] == h)
                    dest["observed"].append([e[h]["full_event"], complete,
                         complete and trial["native"] and trial["geometry"]["passed"],
                         trial["task"], trial["transport_before_stability"], room])
                    dest["metrics"].append(metric)
                    dest["episodes"].append(h)

    first = next(iter(banks))
    d = dict(banks[first][0], method=__doc__, seed=seed, calibration=receipt, clips=[])
    report = dict(inputs=receipt, seed=seed, clips={})
    output.mkdir(exist_ok=False, parents=True)
    for clip, pool in sorted(clips.items()):
        picks, ranking = rank(pool)
        report["clips"][clip] = dict(picks=picks, identical=len(set(picks.values()))==1,
            ranking={k:dict(row, job=pool[k]["job"], label=pool[k]["label"],
                            episodes=pool[k]["episodes"]) for k,row in ranking.items()})
        src = banks[first][2][clip]
        copies = len(src["variants"])
        assert copies % len(LABELS) == 0
        out = {k:src[k] for k in ("clip","file","active_hands","timing","stage")}
        out.update(variants=list(LABELS)*(copies//len(LABELS)), support_ik={}, parameters={},
                   settle_time_s={}, selection={})
        body, hand = {}, {}
        for label in LABELS:
            if label in picks:
                row = pool[picks[label]]
                job, option, key = row["job"], row["label"], picks[label]
            else:
                job, option, key = first, label, parent[clip,label]
            _, path, spec = banks[job]
            source = spec[clip]
            assert source["timing"] == src["timing"] and source["active_hands"] == src["active_hands"]
            i = source["variants"].index(option)
            with np.load(path.parent/source["file"], allow_pickle=False) as a:
                if label == "control":
                    names, fingers = a["names"], a["finger_names"]
                np.testing.assert_array_equal(a["names"], names)
                np.testing.assert_array_equal(a["finger_names"], fingers)
                body[label], hand[label] = a["delta"][i], a["motor"][i]
            out["support_ik"][label] = source["support_ik"][option]
            out["parameters"][label] = source["parameters"][option]
            if option in source["settle_time_s"]:
                out["settle_time_s"][label] = source["settle_time_s"][option]
            assert content(body[label], hand[label], out["settle_time_s"].get(label)) == key
            out["selection"][label] = dict(job=job, option=option, command_sha256=key)
        dest = output / out["file"]
        np.savez(dest, delta=np.stack([body[k] for k in out["variants"]]),
                 motor=np.stack([hand[k] for k in out["variants"]]),
                 names=names, finger_names=fingers)
        out["sha256"] = digest(dest)
        d["clips"].append(out)
        print(clip, " ".join(f"{k}={pool[v]['job']}/{pool[v]['label']}" for k,v in picks.items()))
    note = output/"selection.json"
    note.write_text(json.dumps(report, indent=2, allow_nan=False))
    bank_path = output/"bank.json"
    bank_path.write_text(json.dumps(dict(d,selection_sha256=digest(note)), indent=2, allow_nan=False))
    build(bank_path, output/"balanced", seed, list(LABELS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--history",nargs=4,type=Path,action="append",required=True,
                        metavar=("JOB","EVENTS","SCREEN","TRACE"))
    parser.add_argument("--seed",type=int,required=True)
    freeze(**vars(parser.parse_args()))
