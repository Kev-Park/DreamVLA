"""Fit a smooth, obstacle-aware approach to a demonstrated grasp.

The visual specification supplies a reach direction and sparse progress/height
observations only when the dense prior follows the wrong route. Redistribute
the incoming wrist discontinuity over free motion. Pose costs are hierarchical,
with a fixed root, stance, finger posture, drive schedule, object and clock.
Loaded wrist frames can be retained while smoothing redundant arm coordinates.
This produces an unqualified geometric proposal for a new native replay.
"""
import argparse
import copy
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
import osqp
from scipy import sparse as sp
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from .assemble_reference_context import validate_six_scene_references
from .reference_diagnostics import RegisteredModel, digest
from .stance_lock import audit


def fade(x):
    u = np.clip(x, 0., 1.)
    return u**3 * (10. + u * (-15. + 6. * u))


def difference(n, order):
    coeff = np.diff(np.eye(order + 1), n=order, axis=0)[0]
    return sp.diags(coeff, np.arange(order + 1), shape=(n-order, n), format="csr")


def arm(name):
    return any(x in name for x in ("shoulder_", "elbow_", "wrist_"))


def ends(model, q, objs, names, sides):
    points, bases = [], []
    ids = [model.m.body(s + "_wrist_yaw_link").id for s in sides]
    for pose, obj in zip(q, objs):
        model.pose(pose, obj, names, collisions=False)
        points.append(model.d.xpos[ids] @ model.R.T + model.t)
        bases.append(model.R @ model.d.xmat[ids].reshape(-1, 3, 3))
    return np.asarray(points), np.asarray(bases)


def join_prior(times, points, arrival, spec):
    """Connect the free path to the open grip, preserving loaded samples."""
    target = points.copy()
    if arrival is None:
        return target
    if "approach" in spec:
        # Human observations are relative to the start and measured grasp,
        # so a human-sized reach does not force a robot-specific world anchor.
        marks = np.asarray(spec["approach"], float)
        assert marks.shape[1] == 3 and np.all(np.diff(marks[:, 0]) > 0)
        assert np.allclose(marks[[0, -1]], [[0, 0, 0], [1, 1, 0]])
        u = (times[:arrival] - times[0]) / (times[arrival] - times[0])
        progress, rise = PchipInterpolator(marks[:, 0], marks[:, 1:], axis=0)(u).T
        target[:arrival] = points[0] + progress[:, None, None] * (points[arrival] - points[0])
        target[:arrival, :, 2] += rise[:, None]
    else:
        # Extrapolate the contact-side path backwards across the edit region.
        # Blend on the approach side, without dragging a closing hand backward.
        seconds = spec.get("join_s", .65)
        weight = fade(1. + (times[:arrival] - times[arrival]) / seconds)
        target[:arrival] += weight[:, None, None] * (points[arrival] - points[:arrival])
    return target


def intervals(n, width):
    return [sp.kron(difference(n, j), sp.eye(width), format="csr") for j in (1, 2, 3)]


def released_guide(times, xyz, start, end, marks):
    """Guide a reviewed, unloaded return between fixed endpoints.

    Position hints use fractions of the measured displacement and a world
    height above the chord. The parent, object and source clock stay fixed.
    """
    marks = np.asarray(marks, dtype=float)
    if not (0 <= start < end < len(times) and marks.ndim == 2 and marks.shape[1] == 3
            and np.isfinite(marks).all() and np.all(np.diff(marks[:, 0]) > 0)
            and np.all(np.diff(marks[:, 1]) >= 0)
            and np.allclose(marks[[0, -1]], [[0, 0, 0], [1, 1, 0]])):
        raise ValueError("Withdrawal must connect the measured endpoints in order")
    s = slice(start+1, end)
    u = (times[s] - times[start]) / (times[end] - times[start])
    progress, rise = PchipInterpolator(marks[:, 0], marks[:, 1:], axis=0)(u).T
    out = xyz.copy()
    out[s] = xyz[start] + progress[:, None, None] * (xyz[end] - xyz[start])
    out[s, :, 2] += rise[:, None]
    return out


def route_seed(times, measured, guide, joints):
    """Keep the elbow branch and redistribute pauses using both wrist paths.

    Transfer *progress* over the unloaded interval only. A time component
    keeps stationary stretches invertible. A single progress coordinate
    preserves bilateral coordination, even if one hand moves very little.
    """
    normalized = (times-times[0])/(times[-1]-times[0])
    if not np.all(np.diff(normalized) > 0.):
        raise ValueError("Expected increasing motion times")
    def progress(points):
        distance = np.linalg.norm(np.diff(points, axis=0).reshape(len(times)-1, -1), axis=1)
        arc = np.r_[0., distance.cumsum()]
        if arc[-1] < 1.e-6:
            return normalized
        return .18*normalized + .82*arc/arc[-1]
    old, new = progress(measured), progress(guide)
    result = np.column_stack([np.interp(new, old, x) for x in joints.T])
    result[[0,-1]] = joints[[0,-1]]
    return result


class Reach:
    def __init__(self, model, t, q, obj, names, spec):
        self.model, self.t, self.parent, self.obj, self.names = model, t, q, obj, names
        self.spec = spec
        self.m, self.d = model.m, model.d
        self.active = model.clip["active_hands"]
        self.sides = self.active + [s for s in ("left", "right") if s not in self.active]
        self.nhands = len(self.active)
        self.bodies = [self.m.body(s + "_wrist_yaw_link").id for s in self.sides]
        self.arrival = None
        if spec.get("approach_fit", True):
            a = model.clip.get("grasp_motion_targets") or model.clip["approach_refit"]["historical_grasp_motion_targets"]
            assert digest(a["path"]) == a["sha256"]
            md = json.loads(Path(a["metadata"]).read_text())
            self.arrival = int(md["wrist_arrival_frame"])
            assert md["clip"] == model.clip["clip"] and 2 < self.arrival < len(t) - 2
        self.start, self.end = np.searchsorted(t, [spec.get("start_s", t[0]), spec.get("end_s", t[-1])])
        self.end = min(len(t)-1, self.end)
        self.waist = "waist_evidence" in spec
        def use(x):
            return (arm(x) and (self.waist or x.split("_")[0] in self.active)) or (self.waist and x.startswith("waist_"))
        self.cols = np.array([j+7 for j, x in enumerate(names[:29]) if use(x)])
        self.labels = [names[k-7] for k in self.cols]
        self.joints = np.array([self.m.joint(x).id for x in self.labels])
        self.dofs = self.m.jnt_dofadr[self.joints]
        self.n, self.k = len(t), len(self.cols)
        self.N = self.k * self.n
        self.pos, self.rot = ends(model, q, obj, names, self.sides)
        self.guide = self.pos.copy()
        self.video_path = None
        if spec.get("video_path"):
            from .video_approach import VideoPath
            assert "approach" not in spec and self.arrival is not None
            self.video_path = VideoPath(model.clip, self.pos[:, :self.nhands], t, self.arrival)
            self.guide[:, :self.nhands] = self.video_path.guide
        else:
            self.guide[:, :self.nhands] = join_prior(t, self.pos[:, :self.nhands], self.arrival, spec)
        self.orientation_guide = self.rot.copy()
        if "preshape_progress" in spec:
            # Fit the finger direction early enough to enter beside the object.
            # Preserve the original wrist frames after the preshape.
            j = self.arrival
            schedule = np.asarray(spec["preshape_progress"], float)
            assert np.allclose(schedule[[0, -1]], [[0, 0], [1, 1]])
            phase = PchipInterpolator(*schedule.T)((t[:j]-t[0])/(t[j]-t[0]))
            for h in range(self.nhands):
                a, b = self.rot[[0, j], h]
                axis = Rotation.from_matrix(b @ a.T).as_rotvec()
                self.orientation_guide[:j,h] = Rotation.from_rotvec(phase[:,None] * axis).as_matrix() @ a
        self.free = np.arange(len(t)) < (self.arrival if self.arrival else 0)
        self.edit = (np.arange(len(t)) > self.start) & (np.arange(len(t)) < self.end)
        self.seed = q.copy()
        self.seed_report = {}
        self.withdrawal = "withdrawal" in spec
        if self.withdrawal:
            if self.arrival is not None or not spec.get("unloaded_evidence"):
                raise ValueError("Use a separate, observed unloaded interval after support")
            self.free = self.edit.copy()
            self.guide[:, :self.nhands] = released_guide(
                t, self.pos[:, :self.nhands], self.start, self.end, spec["withdrawal"])
            # Interpolating two legal poses can put the arm on the wrong side
            # of an obstacle. Compare this shortcut with the demonstrated
            # route before local contact linearization fixes a branch.
            amount = fade((t - t[self.start]) / (t[self.end] - t[self.start]))
            a, b = q[[self.start, self.end]][:, self.cols]
            self.seed[np.ix_(self.edit, self.cols)] = a + amount[self.edit, None]*(b-a)
            s = slice(self.start, self.end+1)
            via = q.copy()
            via[s,self.cols] = route_seed(t[s], self.pos[s,:self.nhands],
                                           self.guide[s,:self.nhands], q[s,self.cols])
            def overlap(x):
                depth = 0.
                for i in np.flatnonzero(self.edit):
                    model.pose(x[i], obj[i], names)
                    for hit in self.d.contact:
                        u,v = int(hit.geom1), int(hit.geom2)
                        if not (model.enabled(u) and model.enabled(v)):
                            continue
                        if "robot" in (model.kinds[u], model.kinds[v]) and any(
                            arm(self.m.body(self.m.geom_bodyid[g]).name)
                            or "hand" in self.m.body(self.m.geom_bodyid[g]).name for g in (u,v)):
                            depth = max(depth, -float(hit.dist))
                return depth
            chord, route = overlap(self.seed), overlap(via)
            if route < chord:
                self.seed = via
            self.seed_report = dict(chord_depth_m=chord, route_depth_m=route,
                                    used_route=route < chord)
            for h in range(self.nhands):
                r0, r1 = self.rot[[self.start, self.end], h]
                axis = Rotation.from_matrix(r1 @ r0.T).as_rotvec()
                self.orientation_guide[self.edit, h] = Rotation.from_rotvec(
                    amount[self.edit, None]*axis).as_matrix() @ r0
        self.room = np.array([i for i, category in enumerate(model.kinds) if category == "room" and model.enabled(i)])
        self.lower = np.array([i for i, category in enumerate(model.kinds)
            if category == "robot" and model.enabled(i) and any(x in
                self.m.body(self.m.geom_bodyid[i]).name for x in ("hip_", "knee_", "ankle_", "pelvis"))], int)
        self.hand = np.unique(np.concatenate([ids for s in self.active for ids in model.hands[s].values()]))
        self.retention = np.array([self.width(x) for x in self.labels])
        self.diffs = intervals(len(t), self.k)
        self.wdiff = intervals(len(t), self.nhands*3)
        self.base = self.seed[:, self.cols].ravel()
        self.reg = sp.diags(np.tile(1./self.retention, self.n))
        self.qcost = sp.vstack([self.reg, self.diffs[0]*4., self.diffs[1]*46., self.diffs[2]*90.], format="csr")
        self.prev_pairs = {}
        self._table_gap = spec.get("approach_room_gap_m", .01)
        self.guard = None
        if "measured_guard" in spec:
            from .approach_guard import margin
            assert self.arrival is not None
            self.guard, self.seed_report["guard"] = margin(
                spec["measured_guard"], model, t, q, obj, names, self.arrival)

    def width(self, name):
        if name.startswith("waist_"):
            return .038
        if name.split("_")[0] not in self.active:
            return .075
        return .22 if "shoulder" in name else .38

    def gap(self, a, b, limit, gradient=True):
        witness = np.zeros(6)
        value = mj.mj_geomDistance(self.m, self.d, int(a), int(b), limit, witness)
        if value >= limit - 1e-9 or not gradient:
            return value, None
        normal = witness[3:] - witness[:3]
        length = np.linalg.norm(normal)
        if length < 1.e-10:
            return value, None
        normal *= (1. if value >= 0 else -1.) / length
        jac = np.zeros((2, 3, self.m.nv))
        for j, g in enumerate((a, b)):
            if self.model.kinds[g] == "robot":
                mj.mj_jac(self.m, self.d, jac[j], None, witness[3*j:3*j+3], self.m.geom_bodyid[g])
        return value, normal @ (jac[1] - jac[0])[:, self.dofs]

    def surface_pairs(self, prop):
        # Broad-phase oriented AABBs, including mesh centers and thin planes.
        others = np.r_[self.room, self.model.object_geoms, self.lower] if prop else self.room
        ids = np.r_[self.hand, others]
        A = self.d.geom_xmat[ids].reshape(-1, 3, 3)
        x = self.d.geom_xpos[ids] + np.einsum("nij,nj->ni", A, self.m.geom_aabb[ids, :3])
        size = np.einsum("nij,nj->ni", abs(A), self.m.geom_aabb[ids, 3:])
        n = len(self.hand)
        nearby = abs(x[:n, None] - x[None, n:]) - size[:n, None] - size[None, n:]
        span = max(.065, self._table_gap+.02)
        if prop and self.guard is not None:
            span = max(.108,span)
        ii, jj = np.nonzero(np.max(nearby, axis=2) < span)
        return zip(self.hand[ii], others[jj])

    def geometry(self, i, u, update=True):
        alpha = (self.arrival - i - u) if self.arrival else -1.
        if self.withdrawal:
            alpha = i + u - self.start
        room_gap = .0006 + (self._table_gap - .0006) * fade(alpha/12)
        obj_gap = .00035 + .003 * fade(alpha/7)
        if self.guard is not None and alpha > 0:
            width = (1.-u)*self.guard[i]+u*self.guard[i+1]
            obj_gap += width*fade(alpha/21)
        observed = {}
        if alpha > 0:
            for a, b in self.surface_pairs(True):
                category = self.model.kinds[b]
                goal = room_gap if category == "room" else obj_gap
                if category == "robot":
                    goal = .0006 + self.spec.get("free_digit_allowance_m", .008) * fade(alpha/12)
                if self.gap(a, b, goal + .012, False)[0] < goal + .012:
                    observed[(int(a), int(b))] = goal
        # Include newly discovered collisions for the entire upper body.
        for hit in self.d.contact:
            a, b = int(hit.geom1), int(hit.geom2)
            kinds = {self.model.kinds[v] for v in [a, b]}
            if "robot" not in kinds or "object" in kinds and (a in self.hand or b in self.hand):
                continue
            if hit.dist < 0 and self.model.enabled(a) and self.model.enabled(b):
                if (b,a) not in observed:
                    observed.setdefault((a, b), .0006)
        if update:
            cache = self.prev_pairs.setdefault((i, u), {})
            cache.update(observed)
            observed = cache
        for (a, b), goal in observed.items():
            value, grad = self.gap(a, b, goal + .018)
            if grad is None or np.linalg.norm(grad) < 1e-7:
                continue
            yield a, b, goal - value, grad

    def at(self, Q, i, u):
        if u == 0.:
            self.model.pose(Q[i], self.obj[i], self.names)
        else:
            pose = (1-u)*Q[i] + u*Q[i+1]
            obj = (1-u)*self.obj[i] + u*self.obj[i+1]
            pose[3:7] /= np.linalg.norm(pose[3:7])
            obj[3:] /= np.linalg.norm(obj[3:])
            self.model.pose(pose, obj, self.names)

    def linearize(self, Q, dense=False):
        positions, angles, P, A = [], [], [], []
        starts, normals, residuals, safety = [], [], [], []
        for i in range(self.n):
            self.at(Q, i, 0.)
            pos = self.d.xpos[self.bodies] @ self.model.R.T + self.model.t
            rot = self.model.R @ self.d.xmat[self.bodies].reshape(-1, 3, 3)
            positions.append(pos)
            angles.append(Rotation.from_matrix(rot @ self.orientation_guide[i].transpose(0, 2, 1)).as_rotvec())
            jac = np.zeros((2, len(self.bodies), 3, self.m.nv))
            for h, b in enumerate(self.bodies):
                mj.mj_jacBody(self.m, self.d, jac[0, h], jac[1, h], b)
            J = self.model.R @ jac[:, :, :, self.dofs]
            P.append(J[0].reshape(-1, self.k))
            A.append(J[1].reshape(-1, self.k))
            if i < self.start or i >= self.end:
                continue
            samples = [0., .5] if dense else [0.]
            for u in samples:
                if u:
                    self.at(Q, i, u)
                for a, b, err, grad in self.geometry(i, u):
                    starts.append(i*self.k)
                    normals.append(np.r_[(1-u)*grad, u*grad])
                    residuals.append(err)
                    safety.append((err, i+u, self.m.geom(a).name, self.m.geom(b).name))
        n = len(residuals)
        Jg = sp.csr_matrix((np.asarray(normals).ravel(),
            (np.repeat(np.arange(n), 2*self.k), (np.asarray(starts, dtype=int)[:, None]+np.arange(2*self.k)).ravel())),
            shape=(n, self.N))
        return (np.array(positions), np.array(angles), sp.block_diag(P, format="csr"),
                sp.block_diag(A, format="csr"), Jg, np.asarray(residuals), max(safety, default=None))

    def step(self, Q, iteration, dense):
        pos, theta, J, A, C, deficit, worst = self.linearize(Q, dense)
        x = Q[:, self.cols].ravel()
        act = np.arange(pos.size).reshape(pos.shape)[:, :self.nhands].ravel()
        rows = np.arange(pos.size).reshape(pos.shape)
        loaded = rows[~self.free & self.edit, :self.nhands].ravel()
        diff = pos - self.guide
        cost = [self.qcost]
        values = [np.r_[self.reg @ (x - self.base), *(f*(D @ x) for f, D in zip((4., 46., 90.), self.diffs))]]
        def add(M, value, weight):
            cost.append(M * weight)
            values.append(np.asarray(value).ravel() * weight)
        add(J, diff, 38. if "approach" in self.spec or self.video_path is not None or self.withdrawal else 21.)
        add(A, theta, 2.5)
        if "preshape_progress" in self.spec:
            preshape = rows[self.free, :self.nhands].ravel()
            add(A[preshape], theta.ravel()[preshape], 11.)
        if self.waist and self.nhands < len(self.sides):
            passive = rows[:, self.nhands:].ravel()
            add(J[passive], diff.ravel()[passive], 90.)
        for D, weight in zip(self.wdiff, (18., 220., 380.)):
            add(D @ J[act], D @ pos.ravel()[act], weight)
        # A wrist equality is local. Penalize the size of late updates to
        # prevent oscillation between distant redundant arm configurations.
        if iteration >= 3:
            add(sp.eye(self.N), np.zeros(self.N), min(180., 6. * 1.6**(iteration-3)))
        B = sp.vstack(cost, format="csr")
        H = B.T @ B
        grad = B.T @ np.concatenate(values)
        # Loaded wrist constraints are nonlinear. Keep each linearized step
        # on the wrist task and reproject the small curvature error each pass.
        lo, hi = self.m.jnt_range[self.joints].T
        trust = min(.185, self.spec.get("max_step_rad", .185))
        widths = np.where(np.array([s.startswith("waist_") for s in self.labels]), .12,
                          np.where(self.retention < .1, .22, 1.35))
        low = np.maximum.reduce([np.tile(lo, self.n)-x, self.base-np.tile(widths, self.n)-x, np.full(self.N,-trust)])
        high = np.minimum.reduce([np.tile(hi, self.n)-x, self.base+np.tile(widths, self.n)-x, np.full(self.N,trust)])
        low[~self.edit.repeat(self.k)] = high[~self.edit.repeat(self.k)] = 0.
        v = self.diffs[0] @ x
        # A faster initial guess must never authorize a faster final path.
        parent = self.parent[:,self.cols].ravel()
        limit = np.maximum(7.2*np.diff(self.t).repeat(self.k), abs(self.diffs[0] @ parent)+1e-8)
        mats = [sp.eye(self.N), self.diffs[0]]
        lower, upper = [low, -limit-v], [high, limit-v]
        if len(loaded):
            for M, err, w in [(J, diff, 8.), (A, theta, 1.)]:
                rhs = -w*err.ravel()[loaded]
                mats.append(w*M[loaded])
                lower.append(rhs)
                upper.append(rhs)
        hard = sp.vstack(mats, format="csc")
        n = len(deficit)
        # Slack is used during restoration only. A nonlinear audit and native
        # replay judge the result even when the numerical optimizer converges.
        G = sp.bmat([[hard, None], [C*5., sp.eye(n)], [None, sp.eye(n)]], format="csc")
        L, U = np.r_[np.concatenate(lower), 5.*deficit, np.zeros(n)], np.r_[np.concatenate(upper), np.full(2*n, np.inf)]
        penalty = 8.e3 if iteration < 4 else 1.e5
        quad = sp.block_diag([H, sp.eye(n)*penalty], format="csc")
        qp = osqp.OSQP()
        qp.setup(P=quad, q=np.r_[grad, np.full(n, 4. if iteration < 4 else 35.)], A=G, l=L, u=U,
                 verbose=False, eps_abs=1e-6, eps_rel=1e-6, max_iter=6000, polishing=True)
        result = qp.solve()
        if result.info.status_val not in [1, 2, 7] or result.info.prim_res > .0002:
            raise RuntimeError((result.info.status, result.info.prim_res, result.info.dual_res, worst))
        delta = result.x[:self.N]
        Q[np.ix_(self.edit, self.cols)] += delta.reshape(self.n, self.k)[self.edit]
        return dict(iteration=iteration, worst=worst, maximum_step_rad=float(abs(delta).max()),
                    max_pre_step_wrist_drift_m=float(abs(diff.ravel()[loaded]).max(initial=0.)),
                    qp_status=result.info.status, primal=float(result.info.prim_res), cost=float(np.linalg.norm(np.concatenate(values))))

    def diagnostics(self, Q):
        pos, rot = ends(self.model, Q, self.obj, self.names, self.active)
        speed = np.diff(Q[:, self.cols], axis=0) / np.diff(self.t)[:, None]
        dv = np.diff(speed, axis=0)
        acc = np.diff(pos, n=2, axis=0)
        step = np.linalg.norm(np.diff(pos, axis=0), axis=-1)
        mean = lambda x: float(np.sqrt(np.mean(x*x)))
        loaded = ~self.free
        rel = rot[loaded] @ self.rot[loaded, :self.nhands].transpose(0,1,3,2)
        gap, near, worst_time, worst_pair = .3, 0, None, None
        for i in np.flatnonzero(self.free):
            self.at(Q, i, 0.)
            d = .3
            for a, b in self.surface_pairs(False):
                value = self.gap(a,b,.1,False)[0]
                if value < gap:
                    gap, worst_time, worst_pair = value, float(self.t[i]), [self.m.geom(a).name,self.m.geom(b).name]
                d = min(d,value)
            near += int(d < .005)
        result = dict(max_joint_speed_rad_s=float(abs(speed).max()), max_joint_velocity_change_rad_s=float(abs(dv).max()),
            rms_joint_acceleration_rad_s2=mean(30.*dv), rms_joint_jerk_rad_s3=mean(900.*np.diff(dv, axis=0)),
            max_wrist_step_m=float(step.max()), max_wrist_velocity_change_m_s=float(np.linalg.norm(acc,axis=-1).max()*30.),
            maximum_loaded_wrist_drift_m=float(np.linalg.norm(pos[loaded]-self.pos[loaded,:self.nhands],axis=-1).max()),
            maximum_loaded_angular_drift_rad=float(Rotation.from_matrix(rel.reshape(-1,3,3)).magnitude().max()),
            approach_room_gap_m=gap, approach_frames_within_5mm=near,
            smallest_room_gap_time=worst_time, smallest_room_gap_pair=worst_pair)
        if self.withdrawal:
            i = self.start
            result.update(departure_frame=int(i),
                          max_return_wrist_step_m=float(step[i:self.end].max()),
                          departure_wrist_step_m=float(step[i].max()))
            for key in ("room_gap_m", "frames_within_5mm"):
                result["withdrawal_"+key] = result.pop("approach_"+key)
        if self.arrival:
            j = self.arrival
            result.update(arrival_wrist_step_m=float(step[j-1].max()),
                largest_wrist_step_within_400ms_m=float(step[max(0,j-12):j+12].max()),
                approach_path_m=float(step[:j].sum()), arrival_frame=j)
        if self.video_path is not None:
            result["video_path"] = self.video_path.diagnostics(pos)
        if self.guard is not None:
            before = self.t[self.arrival]-.40
            distance = []
            for i in np.flatnonzero(self.t < before):
                self.at(Q,i,0.)
                distance.append(min([self.gap(a,b,.15,False)[0] for a,b in self.surface_pairs(True)
                                     if self.model.kinds[b]=="object"]+[.108]))
            result["early_approach"] = dict(before_s=float(before), samples=len(distance),
                minimum_object_gap_m=float(min(distance)), below_25_mm=int((np.array(distance)<.025).sum()),
                worst_time_s=float(self.t[np.argmin(distance)]),distance_ceiling_m=.108)
        return result

    def solve(self):
        q = self.seed.copy()
        history = []
        for it in range(16):
            result = self.step(q, it, it >= 5)
            history.append(result)
            print("REACH", self.model.clip["clip"], result, flush=True)
            if it >= 6 and result["maximum_step_rad"] < 8.e-5:
                break
        fixed = np.setdiff1d(np.arange(q.shape[1]), self.cols)
        np.testing.assert_array_equal(self.parent[:,fixed],q[:,fixed])
        np.testing.assert_array_equal(self.parent[~self.edit],q[~self.edit])
        assert np.isfinite(q).all()
        return q, history


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("assets", "output", "spec"):
        p.add_argument("--"+k, type=Path, required=True)
    args = p.parse_args()
    plan = json.loads(args.spec.read_text())
    bundle = json.loads(args.assets.read_text())
    refs = Path(bundle["reference_dir"])
    manifest = copy.deepcopy(validate_six_scene_references(bundle))
    args.output.mkdir(parents=True, exist_ok=False)
    outrefs, states = args.output/"references", args.output/"states"
    outrefs.mkdir()
    states.mkdir()
    report = dict(complete=False, accepted=False, training_gate_passed=False, method=__doc__,
        revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        spec=plan, spec_sha256=digest(args.spec), source_bundle_sha256=digest(args.assets),
        parent_manifest_sha256=digest(refs/"manifest.json"), clips=[])
    cases = []
    selected = {v["clip"]:v for v in plan["motions"]}
    assert set(selected) <= {c["clip"] for c in manifest["clips"]}
    for c in manifest["clips"]:
        path = refs/c["reference"]
        dest = outrefs/c["reference"]
        clip = c["clip"]
        if clip not in selected:
            dest.symlink_to(path.resolve())
            continue
        m = RegisteredModel(refs, copy.deepcopy(c))
        t, Q, O, names = m.load()
        opt = Reach(m, t, Q, O, names, selected[clip])
        candidate, history = opt.solve()
        details = dict(parent_reference_sha256=digest(path), spec=selected[clip], joint_names=opt.labels,
                       withdrawal_seed=opt.seed_report,
                       root_feet_object_finger_and_time_channels_preserved=True)
        with np.load(path) as data:
            new = dict(data)
        new["body_joint_positions"] = candidate[:, 7:36]
        np.savez(dest, **new)
        if "approach_refit" in c:
            details["previous_fit"] = c["approach_refit"]
            old = c["approach_refit"].get("historical_grasp_motion_targets")
            if old:
                details["historical_grasp_motion_targets"] = old
        c.update(reference_sha256=digest(dest), approach_refit=details)
        for key in ("native_tracking_clearance", "grasp_motion_targets", "local_repair_dofs"):
            if key in c:
                details["historical_"+key] = c.pop(key)
        metrics = {}
        for label, X in [("parent", Q), ("candidate", candidate)]:
            state = states/(clip+"_"+label+".npz")
            np.savez(state, time=t, qpos=X, object_pose_wxyz=O, joint_names=np.array(names))
            metrics[label] = dict(transition=opt.diagnostics(X), full_motion=audit(m, t, X, O, names, True))
            print("CHECK",clip,label,metrics[label]["transition"],flush=True)
            folder = refs if label=="parent" else outrefs
            cases.append(dict(clip=clip, label=label, motion=int(clip[-2:]), data=state.name, data_sha256=digest(state),
                reference_dir=str(folder.resolve()), kinematic_calibration=c["kinematic_calibration"],
                review_note="Geometric refit / independent object reference / pending native verification",
                termination=["Kinematic comparison only, no policy"]))
        report["clips"].append(dict(clip=clip, metrics=metrics, history=history, evidence=details))
        (args.output/"report.json").write_text(json.dumps(report,indent=2))
    manifest.update(status="Unqualified transition refit for review", training_started=False,
                    approach_refit_parent_sha256=digest(refs/"manifest.json"))
    (outrefs/"manifest.json").write_text(json.dumps(manifest, indent=2))
    for case in cases:
        case["reference_manifest_sha256"] = digest(Path(case["reference_dir"])/"manifest.json")
    (states/"report.json").write_text(json.dumps(dict(complete=True, cases=cases, policy_evaluated=False),indent=2))
    bundle.pop("full_pickup_validation",None)
    bundle.update(reference_dir=str(outrefs.resolve()),source_manifest_sha256=digest(outrefs/"manifest.json"),
                  physics_validated=False, pickup_probe=dict(
                      record_env_ids=[i for i in range(192) if manifest["clips"][i%6]["clip"] in selected],
                      profiles=[
                      dict(label=f"fixed_reference_{i}",parameters=[0.]*8, ramp=False, playback_rate=1.) for i in range(32)]))
    validate_six_scene_references(bundle)
    (args.output/"bundle.json").write_text(json.dumps(bundle,indent=2))
    report["complete"] = True
    (args.output/"report.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
