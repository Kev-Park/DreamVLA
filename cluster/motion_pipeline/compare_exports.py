"""Compare two sealed exports on paired, previously unused initial placements.

A and B run once in each slot. Allocate a stratified uniform disk in the
original horizontal plane. Only the initial robot position changes. Lock the
two video slots by radius and order before simulation. Primary outcome is
paired strict pickup count, secondary is paired full pickup count. Report
both discordant directions. These are synthetic perturbations of one scene
per included clip, not independent human demonstrations.
"""
import argparse
from pathlib import Path

import numpy as np

from .confirm_commands import COMMON, ROLES, checked, digest, lookup, put, read, take
from .placement_table import offsets
from .support_margin import stance_evidence


LABELS = ("primary", "narrow")
COUNT = 30
SEED = 714397


def design():
    rng = np.random.default_rng(SEED)
    # One observation in each equal-area annulus and angular stratum.
    radius = 9.0 * np.sqrt((np.arange(COUNT) + rng.random(COUNT)) / COUNT)
    theta = 2*np.pi * (rng.permutation(COUNT) + rng.random(COUNT)) / COUNT
    perm = rng.permutation(COUNT)
    xy = .001 * radius[perm, None] * np.column_stack((np.cos(theta), np.sin(theta)))[perm]
    order = rng.permutation(np.repeat([0, 1], COUNT // 2))
    results = []
    for slot, (x, first) in enumerate(zip(xy, order, strict=True), start=1):
        results.append(dict(slot=slot, xy_m=x.tolist(), radius_mm=float(1000*np.linalg.norm(x)),
                            order=[LABELS[first], LABELS[1-first]]))
    views = []
    for first, target in zip(LABELS, [4.5, 8.5], strict=True):
        group = [r for r in results if r["order"][0] == first]
        entry = min(group, key=lambda r: abs(r["radius_mm"]-target))
        views.append(dict(target_mm=target, slot=entry["slot"], first=first))
    return results, views


def compare(output, folders, registration):
    banks = [read(f/"bank.json") for f in folders]
    reviews = [checked(f/"acceptance.json", b["acceptance_sha256"])
               for f, b in zip(folders, banks, strict=True)]
    common = {k: banks[0][k] for k in COMMON}
    assert all(b["complete"] and all(b[k] == v for k, v in common.items())
               and not b.get("online") for b in banks)
    identity = reviews[0]["identity"]
    assert identity == reviews[1]["identity"] and identity["manifest_sha256"] == common["manifest_sha256"]
    assert list(identity["checkpoints"]) == ["4999"]
    selected = [[c["clip"] for c in b["clips"] if c["selected"]] for b in banks]
    assert selected[0] and selected[0] == selected[1]
    cases, views = design()
    info = dict(seed=SEED, copies=COUNT+2, method=__doc__, identity=identity, clips=selected[0],
                starts=cases, views=views, control_slots=[0, COUNT+1],
                sources={key: dict(path=str((f/"bank.json").resolve()), sha256=digest(f/"bank.json"))
                         for key, f in zip(LABELS, folders, strict=True)})
    output.mkdir(parents=True, exist_ok=False)
    paths = [output/("period%d" % j) for j in (1, 2)]
    docs = [dict(common, complete=True, clips=[], period=j, placement_stress=info) for j in (1, 2)]
    for path in paths:
        path.mkdir()
    for template in banks[0]["clips"]:
        clip = template["clip"]
        rows = [lookup(b["clips"], clip) for b in banks]
        enabled = template["selected"]
        source = {}
        for folder, row, review, key in zip(folders, rows, reviews, LABELS, strict=True):
            assert all(row[k] == template[k] for k in ROLES)
            assert "initial_xy_m" not in row and "starting_stance" not in row
            receipt = review["clips"][clip]
            assert enabled == receipt["retained"] == row["selected"]
            zero = take(folder, row, "control")
            if "control" in source:
                assert source["control"][0][-1] == zero[-1]
            source["control"] = zero, row["support_ik"]["control"]
            label = "paired" if enabled else "control"
            value = take(folder, row, label)
            assert value[-1] == row["applied_command_sha256"]
            if enabled:
                assert value[-1] == receipt["selection"]["command_sha256"]
            source[key] = value, row["support_ik"][label]
        columns = source["control"][0][2]
        for item, _ in source.values():
            assert all(np.array_equal(item[2][k], v) for k, v in columns.items())
        proof = stance_evidence(registration, common["manifest_sha256"], clip) if enabled else {}
        if enabled:
            assert len({entry["job"] for entry in proof["arm_only"]}) >= 2
            assert len({item[-1] for item, _ in source.values()}) == 3
        for j, (path, doc) in enumerate(zip(paths, docs, strict=True)):
            row = {k: template[k] for k in ROLES}
            row.update(variants=[], initial_xy_m={}, placement_evidence=proof, condition={},
                       support_ik={}, settle_time_s={}, selected=enabled)
            arms, hands = [], []
            for slot in range(COUNT+2):
                role, tag, xy = "control", "control", [0., 0.]
                if enabled and slot not in info["control_slots"]:
                    case = cases[slot-1]
                    assert slot == case["slot"]
                    role, xy = case["order"][j], case["xy_m"]
                    tag = "%s_s%02d" % (role, slot)
                (body, drive, _, query, key), support = source[role]
                row["variants"].append(tag)
                row["condition"][tag] = dict(role=role, command_sha256=key)
                row["initial_xy_m"][tag] = xy
                row["support_ik"][tag] = support
                if query is not None:
                    row["settle_time_s"][tag] = query
                arms.append(body)
                hands.append(drive)
            file = path/row["file"]
            assert file.parent.resolve() == path.resolve() and not file.exists()
            np.savez(file, **columns, delta=np.stack(arms), motor=np.stack(hands))
            row["sha256"] = digest(file)
            doc["clips"].append(row)
    a, b = [offsets(doc, COUNT+2) for doc in docs]
    assert np.array_equal(a, b) and np.max(np.linalg.norm(a, axis=-1)) <= .009
    records = []
    for doc, path in zip(docs, paths, strict=True):
        file = path/"bank.json"
        put(file, doc)
        check = dict(path=str(file.resolve()), sha256=digest(file))
        put(path/"study.json", dict(copies=COUNT+2, checkpoints=["4999"], command_bank=check))
        records.append(check)
    put(output/"plan.json", dict(info, banks=records))
    print("Matched starts", a.shape, views, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("primary", "narrow", "registration", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    compare(args.output, [args.primary, args.narrow], args.registration)
