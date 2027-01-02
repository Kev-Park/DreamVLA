"""Improve the elbow route without prescribing another wrist trajectory.

For each measured reach, sample a local set of exact SSIK wrist solutions
at regular intervals. Compare with a local numerical solver on identical
locks. Search across knots for a smooth sequence that follows the observed
elbow in the calibrated camera. Verify the interpolation again using the
independent robot model. The result only modifies the pre-contact arm cue.
"""
from pathlib import Path
import argparse
import json

import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
import ssik

from .camera_reach import camera_targets
from .carry_refinement import fade
from .collision_routes import movable
from .coupled_patch import fit_cubic, run_proposals
from .execution_probes import core
from .grip_clock import measured_grip
from .reference_diagnostics import RegisteredModel, digest
from .ssik_arms import chain, local_pose


def best_sequence(nodes):
    """Exact pairwise dynamic program over joint changes, not joint positions."""
    costs = np.array([x[0] for x in nodes[0]])
    back = []
    for prior, nxt in zip(nodes, nodes[1:]):
        a = np.stack([x[1] for x in prior])
        b = np.stack([x[1] for x in nxt])
        a_to_b = b[None] - a[:, None]
        steps = np.max(np.abs(a_to_b), axis=-1)
        transition = 14. * (a_to_b**2).sum(-1)
        transition[steps > .205] = np.inf
        links = costs[:, None] + transition
        costs = links.min(0) + np.array([x[0] for x in nxt])
        back.append(links.argmin(0))
    assert np.isfinite(costs).any()
    i = np.argmin(costs)
    route = [i]
    for edges in reversed(back):
        i = edges[i]
        route.append(i)
    return [layer[j] for layer, j in zip(nodes, reversed(route))]


def frame_error(prediction, goal):
    rot = Rotation.from_matrix(prediction[:3, :3] @ goal[:3, :3].T)
    return np.linalg.norm(prediction[:3, 3] - goal[:3, 3]), rot.magnitude()


def numerical_locks(arm, x, goal, pivot, samples, tangent, limits):
    """Solve the constrained wrist problem locally, with no swivel jumps."""
    from scipy.optimize import least_squares

    free = np.arange(7) != pivot
    for s in samples:
        y = x.copy()
        y[pivot] = s
        def residual(u):
            y[free] = u
            T = arm.fk(y)
            angle = Rotation.from_matrix(T[:3, :3] @ goal[:3, :3].T).as_rotvec()
            return np.r_[T[:3, 3] - goal[:3, 3], .2 * angle]
        init = x + tangent * (s - x[pivot]) / tangent[pivot]
        guess = np.clip(init, *limits.T)[free]
        res = least_squares(residual, guess, bounds=tuple(limits[free].T),
                            method="dogbox", gtol=1.e-9, max_nfev=14)
        y[free] = res.x
        yield y


def curve(m, side, names, t, obs, q, prior, stop, camera):
    arm, cols, limits = chain(m, side, names)
    assert "jointlock" in str(arm.solver_name).lower(), arm.solver_name
    eye, R, K, uv = camera
    pixel = uv[:, 18 + int(side == "right")]
    elbow = m.m.body(side + "_elbow_link").id
    wrist = m.m.body(side + "_wrist_yaw_link").id
    dofs = [int(m.m.jnt_dofadr[m.m.joint(names[j - 7]).id]) for j in cols]
    cmd = prior[:, cols - 7]
    lo = np.maximum(-.4, limits[:, 0] - q[:, cols]) - cmd
    hi = np.minimum(.4, limits[:, 1] - q[:, cols]) - cmd
    # Preserve an unchanged component on the numerical boundary.
    assert lo.max() < .0011 and hi.min() > -.0011
    lo, hi = np.minimum(lo, 0.), np.maximum(hi, 0.)

    def read(i):
        p = (m.R @ m.d.xpos[elbow] + m.t - eye) @ R @ K.T
        assert p[2] > .01
        d = np.linalg.norm(pixel[i] - p[:2] / p[2])
        conflicts = {}
        for hit in m.collisions():
            if not any(movable(b, side) for b in hit["bodies"]):
                continue
            pair = tuple(sorted(hit["geoms"]))
            conflicts[pair] = max(conflicts.get(pair, 0.), hit["depth_m"] * 1.e3)
        return float(d), conflicts

    def excess(base, actual):
        return max([0.] + [v - base.get(k, 0.) for k, v in actual.items()])

    indices = np.arange(5, stop - 5, 6, dtype=int)
    assert len(indices) >= 5
    layers = {"numerical": [], "ssik": []}
    totals = {key: dict(proposals=0, verified=0) for key in layers}
    meta = dict(indices=indices.tolist(), solver=str(arm.solver_name),
                pivot=[], proposals=totals, interpolation={})
    for i in indices:
        live = obs["q"][i]
        obj = obs["o"][i]
        x = live[cols]
        m.pose(live, obj, names)
        target = local_pose(m, side)
        assert abs(target - arm.fk(x)).max() < 1.e-5
        err0, base = read(i)
        stationary = (0., np.zeros(7), err0)
        for graph in layers.values():
            graph.append([stationary])
        if i in (indices[0], indices[-1]):
            continue
        jac = np.zeros((6, m.m.nv))
        mj.mj_jacBody(m.m, m.d, jac[:3], jac[3:], wrist)
        tangent = np.linalg.svd(jac[:, dofs], full_matrices=True)[2][-1]
        pivot = int(np.argmax(abs(tangent)))
        meta["pivot"].append(pivot)
        # Lock the strongest null-space coordinate, which may vary smoothly
        # or switch at a singularity. The graph always connects in joint space.
        shifts = np.array([-.32, -.225, -.14, -.075, -.032, .032, .075, .14, .225, .32])
        lock = x[pivot] + shifts
        lock = lock[(lock >= limits[pivot, 0]) & (lock <= limits[pivot, 1])]
        if not len(lock):
            continue
        seed = np.clip(x, *limits.T)
        samples = arm.solve(target, lock_samples=lock, lock_idx=pivot, q_seed=seed,
                            respect_limits=True, allow_rescue=False)
        for tag, candidates in (("ssik", (s.q for s in samples)),
                                 ("numerical", numerical_locks(arm, x, target, pivot, lock, tangent, limits))):
            layer = layers[tag][-1]
            for y in candidates:
                totals[tag]["proposals"] += 1
                step = y - x
                if not np.isfinite(y).all() or abs(step).max() > .38:
                    continue
                if (y < limits[:, 0] - 1.e-6).any() or (y > limits[:, 1] + 1.e-6).any():
                    continue
                if np.min(step - lo[i]) < -1.e-5 or np.min(hi[i] - step) < -1.e-5:
                    continue
                if any(abs(step - z[1]).max() < .004 for z in layer):
                    continue
                test = live.copy()
                test[cols] = y
                m.pose(test, obj, names)
                pos, angle = frame_error(local_pose(m, side), target)
                if pos > .00008 or angle > .0005:
                    continue
                err, hits = read(i)
                if excess(base, hits) > .1:
                    continue
                totals[tag]["verified"] += 1
                relief = max(base.values(), default=0.) - max(hits.values(), default=0.)
                loss = (err - err0) / 16. + .34 * np.dot(step, step) - .3 * min(4., relief)
                layer.append((float(loss), step, err))

    result = {}
    # The independent verification uses all reference samples between
    # knots and the measured palm frames, including the ends of the ramp.
    span = np.arange(4, stop)
    originals = []
    for i in span:
        m.pose(obs["q"][i], obs["o"][i], names)
        originals.append((local_pose(m, side), *read(i)))
    for tag, nodes in layers.items():
        chosen = best_sequence(nodes)
        u = np.stack([x[1] for x in chosen])
        y = np.stack([np.interp(t, t[indices], v) for v in u.T], axis=1)
        y = fit_cubic(t, y) * (fade((t - t[4]) / .28) * fade((t[stop] - t) / .38))[:, None]
        y = np.clip(y, lo, hi)
        baseline = float(np.mean([x[1] for x in originals]))
        status = dict(baseline_px=baseline, chosen_knots=int(np.sum(np.any(u != 0., axis=1))),
                      knot_improvement_px=float(np.mean([x[0][2] - z[2] for x, z in zip(nodes, chosen)])),
                      trials=[])
        for gain in [1., .74, .5, .25, 0.]:
            pred = []
            for i, (target, err, contacts) in zip(span, originals):
                test = obs["q"][i].copy()
                test[cols] += y[i] * gain
                m.pose(test, obs["o"][i], names)
                p, a = frame_error(local_pose(m, side), target)
                d, hits = read(i)
                pred.append((p * 1.e3, a, d, excess(contacts, hits)))
            dp, dr, residual, excess_mm = np.array(pred).T
            pass_check = bool(dp.max() < 8. and dr.max() < .055 and excess_mm.max() < .20
                              and (baseline - residual.mean() >= .45 or gain == 0.))
            status["trials"].append(dict(gain=gain, elbow_px=float(residual.mean()),
                peak_palm_mm=float(dp.max()), peak_rotation_rad=float(dr.max()),
                overlap_increase_mm=float(excess_mm.max()), passed=pass_check))
            if pass_check:
                break
        assert pass_check
        result[tag] = y * gain
        meta["interpolation"][tag] = status
    return cols - 7, result, meta


def plan(source, selection, refs, c, records, manifest, blocks, limits):
    prior = next(v for v in selection["clips"] if v["clip"] == c["clip"])
    variants = {b["variant"]: b for b in blocks}
    b = variants[prior["source_variant"]]
    assert b["root"] == prior["source"] and len(blocks) == len(variants)
    assert sorted(prior["parent_cases"]) == sorted(r["data_sha256"] for r, _ in b["cases"])
    m = RegisteredModel(refs, c)
    t, q, obj, names = m.load()
    assert b["names"] == names
    report = json.loads((b["path"] / "report.json").read_text())
    bank = Path(report["study"]["command_bank"]["path"])
    assert digest(bank) == report["command_bank_sha256"]
    base = next(k for k in json.loads(bank.read_text())["clips"] if k["clip"] == c["clip"])
    timing = measured_grip(records, manifest, c, t, obj)
    assert timing == prior["timing"] == base["timing"]
    start = [e["first_any_contact_s"] for _, e in b["cases"] if e["first_any_contact_s"] is not None]
    end = min(t[timing["closure_frame"]], min(start, default=np.inf)) - .16
    stop = int(np.searchsorted(t, end, side="right")) - 1
    assert 41 < stop < len(t), (c["clip"], stop)
    ids = np.array([m.m.joint(s).id for s in names[:29] if "wrist" in s or "elbow" in s or "shoulder" in s])
    obs = core(m, c, t, names, b, ids)
    camera = camera_targets(refs, c, t)
    meta = dict(clip=c["clip"], source=b["root"], source_variant=b["variant"],
                selection_sha256=digest(source), prior_bank_sha256=digest(bank), timing=timing,
                active_hands=c["active_hands"], measured_sample_sha256=obs["rep_sha"],
                stop_s=float(t[stop]), ssik_version=ssik.__version__, arms={},
                support_ik={}, settle_time_s={}, parameters={})
    edits = {k: np.zeros_like(b["arms"], dtype=float) for k in ("numerical", "ssik")}
    for side in c["active_hands"]:
        cols, curves, status = curve(m, side, names, t, obs, q, b["arms"], stop, camera)
        for k in edits:
            edits[k][:, cols] = curves[k]
        meta["arms"][side] = status
        print(c["clip"], side, {k: (v["chosen_knots"], round(v["baseline_px"] -
            v["trials"][-1]["elbow_px"], 2)) for k, v in status["interpolation"].items()}, flush=True)
    out = {}
    def keep(label, donor, delta, params):
        assert not delta[:4].any() and abs(delta).max() <= .4000001
        assert np.isfinite(delta).all()
        if donor == b["variant"]:
            np.testing.assert_array_equal(delta[stop:], b["arms"][stop:])
        out[label] = (delta.copy(), variants[donor]["hands"].copy())
        meta["support_ik"][label] = base["support_ik"][donor]
        meta["parameters"][label] = params
        if donor in base["settle_time_s"]:
            meta["settle_time_s"][label] = base["settle_time_s"][donor]
    keep("control", "control", variants["control"]["arms"], {})
    keep("parent", b["variant"], b["arms"], {})
    for k, delta in edits.items():
        for suffix, gain in (("", 1.), ("Half", .5), ("Soft", .25)):
            change = b["arms"].astype(float) + delta * gain
            keep(k + suffix, b["variant"], change, dict(method=k, gain=gain))
    return out, names, meta


def main(assets, records, output, parents, history, seed):
    assert len(history) == 1
    selection = json.loads(parents.read_text())
    assert selection["complete"]
    def propose(*args):
        return plan(parents, selection, *args)
    run_proposals(assets, records, history, output, seed, propose, __doc__, pairs=2, early_ramp=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "records", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--parents", type=Path, required=True)
    p.add_argument("--history", type=Path, nargs=2, action="append", required=True)
    p.add_argument("--seed", type=int, required=True)
    main(**vars(p.parse_args()))
