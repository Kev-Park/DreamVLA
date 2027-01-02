"""Balanced replays of a fixed prescription, without refitting.

Every condition occurs once at each scene/physical slot. Every launch
contains all conditions equally often for each scene, in randomized order.
A slot is a matching key, not an independent demonstration.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from .reference_diagnostics import digest


def balanced(labels, copies, rng):
    size = len(labels)
    assert copies % size == 0 and len(set(labels)) == size
    # Randomly permute both axes of a Latin square per block. Shuffle the
    # physical slots across the entire clip to avoid adjacent-slot patterns.
    blocks = []
    for _ in range(copies // size):
        offsets = rng.permutation(size)
        order = rng.permutation(labels)
        blocks.append(np.stack([np.roll(order, k) for k in offsets]))
    rows = np.concatenate(blocks, axis=1)[:, rng.permutation(copies)]
    assert all(set(col) == set(labels) for col in rows.T)
    assert all(set(Counter(row).values()) == {copies // size} for row in rows)
    return rows.tolist()


def build(bank, output, seed, choices):
    src = json.loads(bank.read_text())
    assert src["complete"] and not src.get("online") and "control" in choices
    copies, k = len(src["clips"][0]["variants"]), len(choices)
    assert len(src["clips"]) == 6 and k >= 2
    rng = np.random.default_rng(seed)
    output.mkdir(parents=True, exist_ok=False)
    folders = [output / f"period{i+1}" for i in range(k)]
    for f in folders:
        f.mkdir()
    meta = dict(method=__doc__, seed=seed, source=str(bank.resolve()),
                source_sha256=digest(bank), choices=choices, copies=copies)
    out = [dict(src, clips=[], balanced=meta, period=i+1) for i in range(k)]
    for clip in src["clips"]:
        case = bank.parent / clip["file"]
        assert digest(case) == clip["sha256"]
        arr = np.load(case, allow_pickle=False)
        assert set(arr.files) == {"delta", "motor", "names", "finger_names"}, arr.files
        ids = {}
        for label in choices:
            slots = [i for i,v in enumerate(clip["variants"]) if v == label]
            assert slots
            for key in ("delta", "motor"):
                assert np.isfinite(arr[key][slots]).all()
                assert np.all(arr[key][slots] == arr[key][slots[0]])
            ids[label] = slots[0]
        if set(choices) == {"control","body","digits","paired"}:
            for key, label in (("delta","body"), ("motor","digits")):
                for v in choices:
                    np.testing.assert_array_equal(arr[key][ids[v]],
                        arr[key][ids["paired" if v in (label, "paired") else "control"]])
        for doc, folder, row in zip(out, folders, balanced(choices,copies,rng)):
            idx = [ids[v] for v in row]
            dest = folder / case.name
            np.savez(dest, delta=arr["delta"][idx], motor=arr["motor"][idx],
                     names=arr["names"], finger_names=arr["finger_names"])
            doc["clips"].append(dict(clip, file=dest.name, variants=row, sha256=digest(dest)))
        arr.close()
    reports = []
    for doc,folder in zip(out,folders):
        receipt = folder / "bank.json"
        receipt.write_text(json.dumps(doc,indent=2,allow_nan=False))
        study = dict(copies=copies, checkpoints=["4999"],
                     command_bank=dict(path=str(receipt.resolve()), sha256=digest(receipt)))
        (folder / "study.json").write_text(json.dumps(study,indent=2))
        reports.append(study["command_bank"])
    (output/"plan.json").write_text(json.dumps(dict(meta,banks=reports),indent=2))
    print("CROSSOVER", seed, choices, copies, "slots per clip", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--choices",nargs="+",default=["control","body","digits","paired"])
    build(**vars(p.parse_args()))
