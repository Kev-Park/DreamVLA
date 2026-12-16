"""Generic robot model loader: MJCF tree, limits, end effectors, sphere-chain self-collision, and symmetry."""
import json, os, re, xml.etree.ElementTree as ET
from pathlib import Path
import casadi as ca, numpy as np
from scipy.spatial.transform import Rotation as Rot
from .dynamics import G, RigidBodyTree, _quat_to_mat_sx, _rodrigues_sx, mjcf_expand_includes, mjcf_joint_limits
from .math import KS_BETA, sx_ks_min


class EndEffector:
    def __init__(self, spec, tree: RigidBodyTree):
        self.name, self.kind, self.frame = spec['name'], spec['kind'], tree.get_frame_id(spec['frame'])
        if self.kind == 'wheel':
            self.radius, self.points, self.m, self.rank = float(spec['radius']), [self.frame], 3, 1
        elif self.kind in ('foot', 'line'):
            self.points = [tree.get_frame_id(n) for n in spec['points']]
            self.m, self.rank = (6, min(3, len(self.points))) if self.kind == 'foot' else (5, min(2, len(self.points)))
        else:
            raise ValueError(self.kind)
        self.k = len(self.points)


def _write_json_atomic(path: Path, obj) -> None:
    """Write a JSON cache file via rename so concurrent readers only ever see complete files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def _mjcf_fingerprint(path: Path) -> str:
    """Content-hash top-level MJCF plus any recursively <include>-d XMLs for cache invalidation."""
    import hashlib
    p = Path(path).resolve()
    inc: list[Path] = []
    mjcf_expand_includes(ET.parse(p).getroot(), p.parent, included_out=inc)
    h = hashlib.sha256()
    for f in sorted({p, *(x.resolve() for x in inc)}):
        h.update(str(f).encode())
        h.update(b'\0')
        h.update(f.read_bytes())
        h.update(b'\0')
    return h.hexdigest()[:16]


def mjcf_spheres(path, max_n=3):
    import hashlib
    from .nlp import _jit_dir
    p = Path(path).resolve()
    fp = _mjcf_fingerprint(p)
    key = hashlib.sha256(f'{fp}:{max_n}'.encode()).hexdigest()[:16]
    cpath = _jit_dir() / f'mjsph_{key}.json'
    if cpath.is_file():
        return [(bn, np.asarray(c, float), float(r)) for bn, c, r in json.loads(cpath.read_text())]
    import mujoco
    m, gt, out = mujoco.MjModel.from_xml_path(str(p)), mujoco.mjtGeom, []
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            continue
        typ, sz, R = m.geom_type[g], m.geom_size[g], Rot.from_quat(m.geom_quat[g][[1, 2, 3, 0]]).as_matrix()
        if typ == gt.mjGEOM_SPHERE:
            ax, r, seg = 2, sz[0], 0.0
        elif typ == gt.mjGEOM_CAPSULE:
            ax, r, seg = 2, sz[0], sz[1]
        elif typ == gt.mjGEOM_CYLINDER:
            ax, r, seg = (2, sz[0], sz[1] - sz[0]) if sz[1] > sz[0] else (2, float(np.hypot(sz[0], sz[1])), 0.0)
        elif typ == gt.mjGEOM_BOX:
            ax = int(np.argmax(sz))
            r = float(np.linalg.norm(np.delete(sz, ax)))
            seg = max(sz[ax] - r, 0.0)
        else:
            continue
        n = 1 if seg <= 0 else min(max_n, int(np.ceil(seg / (1.35 * r))) + 1)
        bname = m.body(m.geom_bodyid[g]).name
        out.extend((bname, m.geom_pos[g] + t * R[:, ax], float(r)) for t in np.linspace(-seg, seg, n))
    _write_json_atomic(cpath, [(bn, c.tolist(), r) for bn, c, r in out])
    return out


def _compress_spheres(items, max_n=3, max_grow=0.020, eps=0.004):
    kept = []
    for c, r in sorted(items, key=lambda x: -x[1]):
        if not any(np.linalg.norm(c - pc) + r <= pr + eps for pc, pr, _ in kept):
            kept.append((np.array(c, float), float(r), float(r)))
    while len(kept) > max_n:
        best = None
        for i, (ci, ri, oi) in enumerate(kept):
            for j in range(i + 1, len(kept)):
                cj, rj, oj = kept[j]
                d = float(np.linalg.norm(ci - cj))
                if d + rj <= ri:
                    cn, rn = ci, ri
                elif d + ri <= rj:
                    cn, rn = cj, rj
                else:
                    cn = ci + ((0.5 * (d + ri + rj) - ri) / max(d, 1e-12)) * (cj - ci)
                    rn = 0.5 * (d + ri + rj)
                if (grow := rn - max(oi, oj)) <= max_grow and (best is None or (grow, rn, i, j) < best[:4]):
                    best = (grow, rn, i, j, cn, max(oi, oj))
        if best is None:
            break
        _, rn, i, j, cn, on = best
        kept[i] = (cn, rn, on)
        kept.pop(j)
    return [(c, r) for c, r, _ in kept]


def _resolve_asset(rel: str | Path, config_path: Path | None, asset_root: Path | None) -> Path:
    p = Path(rel)
    if p.is_absolute() and p.exists():
        return p
    candidates = []
    if asset_root is not None:
        candidates.append(Path(asset_root) / p)
    if config_path is not None:
        for anc in (config_path.parent, *config_path.parents[:3]):
            candidates.append(anc / p)
    candidates.append(Path.cwd() / p)
    for c in candidates:
        if c.exists():
            return c.resolve()
    return (Path(asset_root) / p) if asset_root is not None else p


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if k == 'extends':
            continue
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_robot_spec(spec_or_path: str | Path | dict, asset_root: str | Path | None = None) -> dict:
    """Load a robot JSON spec, recursively resolving optional 'extends' base robot assets."""
    if isinstance(spec_or_path, dict):
        cfg_path, spec = None, dict(spec_or_path)
    else:
        cfg_path = Path(spec_or_path).resolve()
        spec = json.loads(cfg_path.read_text())
    aroot = Path(asset_root).resolve() if asset_root is not None else None
    if 'extends' in spec:
        base_p = _resolve_asset(spec['extends'], cfg_path, aroot)
        return _deep_merge(load_robot_spec(base_p, asset_root=aroot), spec)
    return spec


class _LazySymDict(dict):
    """Dict that lazily materializes expensive optional symbolic graphs (e.g. CRBA-based `impact`) on first access."""

    def __init__(self, base: dict, lazy: dict):
        super().__init__(base)
        self._lazy = lazy

    def __getitem__(self, key):
        if key in self._lazy and not super().__contains__(key):
            super().__setitem__(key, self._lazy.pop(key)())
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in self._lazy and not super().__contains__(key):
            super().__setitem__(key, self._lazy.pop(key)())
        return super().get(key, default)

    def __contains__(self, key):
        return super().__contains__(key) or key in self._lazy


class Robot:
    """Generic JSON-configured rigid-body robot for trajectory optimization."""

    def __init__(self, spec_or_path: str | Path | dict, *, asset_root: str | Path | None = None,
                 extra_limit_overrides: dict | None = None, use_limit_overrides: bool = True,
                 symmetrize: bool = True):
        cfg_path = None if isinstance(spec_or_path, dict) else Path(spec_or_path).resolve()
        aroot = Path(asset_root).resolve() if asset_root is not None else None
        spec = load_robot_spec(spec_or_path, asset_root=aroot)
        self.spec, self.name = spec, spec['name']
        self.mjcf_path = _resolve_asset(spec['mjcf'], cfg_path, aroot)
        mj_root = mjcf_expand_includes(ET.fromstring(self.mjcf_path.read_text()), self.mjcf_path.parent)
        self.tree = t = RigidBodyTree(mj_root)
        self.nq, self.nv, self.mass, self.names = t.nq, t.nv, t.mass, spec['joints']
        self.nj = n = len(self.names)
        self.iq = np.array([t.joints[t.get_joint_id(nm)].idx_q for nm in self.names])
        self.iv = np.array([t.joints[t.get_joint_id(nm)].idx_v for nm in self.names])
        match_val = lambda tbl, nm, default=None: next((float(v) for p, v in reversed(list(tbl.items())) if re.fullmatch(p, nm)), default)
        arm_spec, eff_spec, vel_spec = spec.get('armature', {}), spec.get('effort_limits', {}), spec.get('velocity_limits', {})
        for nm in self.names:
            t.set_armature(nm, match_val(arm_spec, nm, 0.0))
        mj_lim = mjcf_joint_limits(mj_root)
        ov = dict(spec.get('limit_overrides', {})) if use_limit_overrides else {}
        for k_ov, v_ov in (extra_limit_overrides or {}).items():
            ov[k_ov] = {**ov.get(k_ov, {}), **v_ov}
        self.qlo, self.qhi = np.full(n, -np.inf), np.full(n, np.inf)
        self.tau_max, self.w_max = np.zeros(n), np.zeros(n)
        cont_names = set(spec.get('continuous', []))
        for i, nm in enumerate(self.names):
            L, o = mj_lim.get(nm, {}), ov.get(nm, {})
            if 'lower' in L and 'upper' in L and nm not in cont_names:
                u_lo, u_hi = L['lower'], L['upper']
                lo_v, hi_v = float(o.get('lower', u_lo)), float(o.get('upper', u_hi))
                if extra_limit_overrides and nm in extra_limit_overrides:
                    lo_v, hi_v = max(u_lo, lo_v), min(u_hi, hi_v)
                if lo_v > hi_v:
                    raise ValueError(f'Inverted joint limits on {self.name}.{nm}: {lo_v} > {hi_v}')
                self.qlo[i], self.qhi[i] = lo_v, hi_v
            eff = o.get('effort', L.get('effort', match_val(eff_spec, nm)))
            vel = o.get('velocity', match_val(vel_spec, nm))
            if eff is None:
                raise ValueError(f'Missing effort limit on {self.name}.{nm}')
            if vel is None:
                raise ValueError(f'Missing velocity limit on {self.name}.{nm}')
            self.tau_max[i], self.w_max[i] = float(eff), float(vel)
        pd = spec.get('pd', {})
        self.pd = (
            np.array([pd[nm]['kp'] if nm in pd else 0.7 * self.tau_max[i] for i, nm in enumerate(self.names)], float),
            np.array([pd[nm]['kd'] if nm in pd else 0.07 * self.tau_max[i] for i, nm in enumerate(self.names)], float),
        )
        self.ee = [EndEffector(s, t) for s in spec.get('end_effectors', [])]
        self.npts = sum(e.k for e in self.ee)
        self.fslice, self.cslice, f0, c0 = [], [], 0, 0
        for e in self.ee:
            self.fslice.append(slice(f0, f0 + e.k))
            self.cslice.append(slice(c0, c0 + e.m))
            f0 += e.k
            c0 += e.m
        self.ncon, self.mu, self.stances = c0, float(spec.get('friction', 0.6)), {}
        for sname, s in spec.get('stances', {}).items():
            q = np.zeros(n)
            for jn, val in s['joints'].items():
                q[self.names.index(jn)] = val
            self.stances[sname] = dict(contact=tuple(self.ee_index(c) for c in s['contact']), pitch=float(s['pitch']), joints=q)
        self._build_collision(spec.get('collision', {}))
        self.joint_axes = self.tree.neutral_joint_axes(self.names)
        self.mirror = self._mirror_map()
        if self.mirror:
            if symmetrize:
                self.sym_delta = t.symmetrize([(t.get_joint_id(self.names[i]), t.get_joint_id(self.names[j])) for i, j, _ in self.mirror])
            self.ee_mirror = self._ee_mirror_map() if self.ee else []
        self._sym_cached = None

    @property
    def foot_link_names(self) -> set[str]:
        return {self.tree.frames[e.frame].name for e in self.ee if e.kind in ('foot', 'line', 'point')}

    def ee_index(self, name): return next(i for i, e in enumerate(self.ee) if e.name == name)
    def q_from(self, pos, quat_xyzw, joints): q = np.zeros(self.nq); q[:3], q[3:7], q[self.iq] = pos, quat_xyzw, joints; return q
    def impact_scale(self) -> np.ndarray: return np.concatenate([np.full(6, self.mass * G), self.tau_max])
    def q_to_mj(self, q: np.ndarray) -> np.ndarray: return np.concatenate([q[:3], q[3:7][[3, 0, 1, 2]], q[self.iq]]).astype(float)

    def add_contact_frame(self, name: str, parent_frame: str | int, offset) -> int:
        pfid = self.tree.get_frame_id(parent_frame) if isinstance(parent_frame, str) else int(parent_frame)
        return self.tree.add_frame(name, self.tree.frames[pfid].parent_joint, pfid, np.asarray(offset, float))

    def _build_collision(self, col):
        import hashlib
        from .nlp import _jit_dir
        t = self.tree
        ee_joints = {t.frames[e.frame].parent_joint for e in self.ee}
        comp_by_link: dict[str, list[tuple[np.ndarray, float]]] = {}
        if self.mjcf_path is not None and self.mjcf_path.is_file():
            p = self.mjcf_path.resolve()
            fp = _mjcf_fingerprint(p)
            ck = hashlib.sha256(f'comp:{fp}'.encode()).hexdigest()[:16]
            cpath = _jit_dir() / f'mjsph_c_{ck}.json'
            if cpath.is_file():
                comp_by_link = {lk: [(np.asarray(c, float), float(r)) for c, r in items] for lk, items in json.loads(cpath.read_text()).items()}
            else:
                raw: dict[str, list] = {}
                for link, c, r in mjcf_spheres(self.mjcf_path):
                    raw.setdefault(link, []).append((c, r))
                comp_by_link = {lk: _compress_spheres(items) for lk, items in raw.items()}
                _write_json_atomic(cpath, {lk: [(c.tolist(), float(r)) for c, r in items] for lk, items in comp_by_link.items()})
        self.spheres, self.sphere_links, by_link = [], [], {}
        for link, items in comp_by_link.items():
            if not t.exist_frame(link):
                continue
            fid = t.get_frame_id(link)
            pj = t.frames[fid].parent_joint
            for c, r in items:
                nfid = t.add_frame(f'col{len(self.spheres)}_{link}', pj, fid, c)
                by_link.setdefault(link, []).append(len(self.spheres))
                self.spheres.append((nfid, r, pj not in ee_joints))
                self.sphere_links.append(link)
        groups = {g: [i for l in links for i in by_link.get(l, [])] for g, links in col.get('groups', {}).items()}
        pairs = sorted({tuple(sorted((i, j))) for ga, gb in col.get('group_pairs', []) for i in groups[ga] for j in groups[gb] if i != j})
        if not pairs and col.get('auto_pairs', False):
            # Generic kinematic-tree hop-distance pairing (>= min_hops joints apart) when no manual group_pairs are given.
            min_hops = int(col.get('min_hops', 3))
            pjs = [t.frames[fid].parent_joint for fid, _, _ in self.spheres]
            parents = [int(t.joints[j].parent) for j in range(t.njoints)]

            def _j_hops(j1: int, j2: int) -> int:
                if j1 == j2:
                    return 0
                a1, c, d = {}, j1, 0
                while c >= 0 and c not in a1:
                    a1[c] = d
                    c = parents[c] if c < len(parents) else -1
                    d += 1
                c, d = j2, 0
                while c not in a1 and c >= 0:
                    c = parents[c] if c < len(parents) else -1
                    d += 1
                return (a1[c] + d) if c in a1 else 999

            pairs = [
                (i, j)
                for i in range(len(self.spheres))
                for j in range(i + 1, len(self.spheres))
                if _j_hops(pjs[i], pjs[j]) >= min_hops
            ]
        self.clear_min, self.self_margin = float(col.get('ground_margin', 0.01)), float(col.get('self_margin', 0.01))
        self.pairs = self._reachable_pairs(pairs)

    def _reachable_pairs(self, pairs, n=20000, slack=0.03, seed=0):
        if not pairs:
            return pairs
        import hashlib
        from .nlp import _jit_dir
        h_in = json.dumps([self.name, len(self.spheres), [float(x) if np.isfinite(x) else None for x in self.qlo],
                           [float(x) if np.isfinite(x) else None for x in self.qhi], pairs, n, slack, seed]).encode()
        cpath = _jit_dir() / f'reach_{hashlib.sha256(h_in).hexdigest()[:16]}.json'
        if cpath.is_file():
            return [tuple(p) for p in json.loads(cpath.read_text())]
        t, rng = self.tree, np.random.default_rng(seed)
        lo, hi = np.where(np.isfinite(self.qlo), self.qlo, -np.pi), np.where(np.isfinite(self.qhi), self.qhi, np.pi)
        fids = sorted({f for p in pairs for f in (self.spheres[p[0]][0], self.spheres[p[1]][0])})
        I = np.array([[fids.index(self.spheres[i][0]), fids.index(self.spheres[j][0])] for i, j in pairs])
        rr = np.array([self.spheres[i][1] + self.spheres[j][1] + self.self_margin for i, j in pairs])
        qs = ca.SX.sym('q', t.nq)
        fk_batch = ca.Function('reach_fk', [qs], [ca.hcat([t.sx_frames_fk(qs)[2][f] for f in fids])]).map(n)
        Q = np.repeat(t.neutral()[:, None], n, axis=1)
        Q[self.iq, :] = rng.uniform(lo[:, None], hi[:, None], size=(len(lo), n))
        P = np.array(fk_batch(Q)).reshape(3, n, len(fids)).transpose(1, 2, 0)
        kept = [p for p, g in zip(pairs, np.linalg.norm(P[:, I[:, 0], :] - P[:, I[:, 1], :], axis=2).min(axis=0) - rr) if g < slack]
        _write_json_atomic(cpath, kept)
        return kept

    def _mirror_map(self):
        t = self.tree
        _, oMi_p = t.forward_kinematics(t.neutral())
        P, A, out = np.array([oMi_p[t.get_joint_id(n)] for n in self.names]), self.joint_axes, []
        for i in range(self.nj):
            mp, ma = P[i] * [1, -1, 1], A[i] * [-1, 1, -1]
            j = int(np.argmin(np.linalg.norm(P - mp, axis=1) + np.minimum(np.linalg.norm(A - ma, axis=1), np.linalg.norm(A + ma, axis=1))))
            if np.linalg.norm(P[j] - mp) > 1e-3 or min(np.linalg.norm(A[j] - ma), np.linalg.norm(A[j] + ma)) > 1e-3:
                return None
            out.append((i, j, 1 if np.linalg.norm(A[j] - ma) < 1e-3 else -1))
        return out

    def _ee_mirror_map(self):
        oMf_p = self.tree.frame_placements(self.tree.neutral())[3]
        P = np.array([np.mean([oMf_p[f] for f in e.points], axis=0) for e in self.ee])
        out = [int(np.argmin(np.linalg.norm(P - p * [1, -1, 1], axis=1))) for p in P]
        assert all(np.linalg.norm(P[j] - P[i] * [1, -1, 1]) < 1e-3 for i, j in enumerate(out)), 'End-effectors not sagittally symmetric'
        return out

    def _local_q(self, qj):
        q_loc = ca.SX.zeros(self.nq)
        q_loc[6] = 1.0
        for k, idx in enumerate(self.iq):
            q_loc[int(idx)] = qj[k]
        return q_loc

    def contact_points_z(self, q, ee_ids=None):
        oMf_p = self.tree.frame_placements(q)[3]
        return np.array([oMf_p[f][2] - (e.radius if e.kind == 'wheel' else 0.0)
                         for i, e in enumerate(self.ee) if ee_ids is None or i in ee_ids for f in e.points])

    def support_centroid(self, q, ee_ids):
        oMf_p = self.tree.frame_placements(q)[3]
        return np.mean([oMf_p[f][:2] for i in ee_ids for f in self.ee[i].points], axis=0)

    def ee_positions(self, q):
        oMf_p = self.tree.frame_placements(q)[3]
        return np.array([np.mean([oMf_p[f] for f in e.points], axis=0) for e in self.ee]), self.tree.center_of_mass(q)

    def support_joints(self, ee_ids):
        t = self.tree
        sup_jids = sorted({j for ei in ee_ids for j in t.supports[t.frames[self.ee[ei].frame].parent_joint] if j > 0})
        return {i for i, n in enumerate(self.names) if t.get_joint_id(n) in set(sup_jids)}, sup_jids

    def compactness_fn(self, ee_or_frame_ids=None):
        t = self.tree
        if ee_or_frame_ids is None:
            ee_or_frame_ids = tuple(range(len(self.ee)))
        ids = list(ee_or_frame_ids)
        if ids and all(0 <= int(i) < len(self.ee) for i in ids):
            _, sup_jids = self.support_joints(tuple(int(i) for i in ids))
        else:
            sup_jids = sorted({j for fid in ids for j in t.supports[t.frames[int(fid)].parent_joint] if j > 0})
        sup_set = set(sup_jids)
        oMi_R, oMi_p = t.forward_kinematics(t.neutral())
        core = [(t.inertias[j].mass, oMi_p[j] + oMi_R[j] @ t.inertias[j].lever) for j in range(t.njoints) if j not in sup_set]
        m_sum = sum(m for m, _ in core)
        c_core = sum((m * c for m, c in core), np.zeros(3)) / m_sum if m_sum > 1e-6 else np.zeros(3)
        qj = ca.SX.sym('qj', self.nj)
        oMi_R_s, oMi_p_s, _ = t.sx_frames_fk(self._local_q(qj))
        expr = sum((float(t.inertias[j].mass) * ca.sumsqr(oMi_p_s[j] + oMi_R_s[j] @ ca.DM(t.inertias[j].lever) - ca.DM(c_core))
                    for j in sup_jids if t.inertias[j].mass > 1e-6), ca.SX(0))
        return ca.Function('compact', [qj], [expr])

    def joint_momentum_fn(self):
        """Exact O(N) single-pass Featherstone joint angular momentum about the robot CoM (4.4x smaller Hessian than jtimes)."""
        t = self.tree
        qj, qdj = ca.SX.sym('qj', self.nj), ca.SX.sym('qdj', self.nj)
        q_loc = self._local_q(qj)
        oMi_R = [ca.SX.eye(3)]
        oMi_p = [ca.SX.zeros(3)]
        w_b = [ca.SX.zeros(3)]
        v_b = [ca.SX.zeros(3)]
        j_to_qdj = {t.get_joint_id(nm): qdj[idx_r] for idx_r, nm in enumerate(self.names)}
        for j in range(1, t.njoints):
            jt = t.joints[j]
            p = jt.parent
            R_rel = ca.DM(jt.R) @ _rodrigues_sx(jt.axis, q_loc[jt.idx_q])
            oMi_R.append(oMi_R[p] @ R_rel)
            oMi_p.append(oMi_p[p] + oMi_R[p] @ ca.DM(jt.p))
            w_p = R_rel.T @ w_b[p]
            v_p = R_rel.T @ (v_b[p] + ca.cross(w_b[p], ca.DM(jt.p)))
            w_b.append(w_p + ca.DM(jt.axis) * j_to_qdj[j] if j in j_to_qdj else w_p)
            v_b.append(v_p)
        m_tot, mc_sum, P_sum, L_orig = 0.0, ca.SX.zeros(3), ca.SX.zeros(3), ca.SX.zeros(3)
        for j, iner in enumerate(t.inertias):
            if iner.mass <= 1e-9:
                continue
            mb = float(iner.mass)
            m_tot += mb
            R_j, lev = oMi_R[j], ca.DM(iner.lever)
            c_j = oMi_p[j] + R_j @ lev
            cd_j = R_j @ (v_b[j] + ca.cross(w_b[j], lev))
            mc_sum = mc_sum + mb * c_j
            P_sum = P_sum + mb * cd_j
            L_orig = L_orig + mb * ca.cross(c_j, cd_j) + R_j @ (ca.DM(iner.inertia) @ w_b[j])
        cg = mc_sum / m_tot
        return ca.Function('Ljoint', [qj, qdj], [L_orig - ca.cross(cg, P_sum)])

    def centroidal_momentum_fn(self):
        """Exact O(N) single-pass Featherstone centroidal kinematics & momenta: (q, v) -> (c_world, P_world, H_com_world)."""
        t = self.tree
        q, v = ca.SX.sym('q', self.nq), ca.SX.sym('v', self.nv)
        R0 = _quat_to_mat_sx(q[3:7])
        oMi_R, oMi_p = [R0], [q[:3]]
        w_b, v_b = [v[3:6]], [R0.T @ v[:3]]
        for j in range(1, t.njoints):
            jt = t.joints[j]
            p = jt.parent
            R_rel = ca.DM(jt.R) @ _rodrigues_sx(jt.axis, q[jt.idx_q])
            oMi_R.append(oMi_R[p] @ R_rel)
            oMi_p.append(oMi_p[p] + oMi_R[p] @ ca.DM(jt.p))
            w_p = R_rel.T @ w_b[p]
            v_p = R_rel.T @ (v_b[p] + ca.cross(w_b[p], ca.DM(jt.p)))
            w_b.append(w_p + ca.DM(jt.axis) * v[jt.idx_v])
            v_b.append(v_p)
        m_tot, mc_sum, P_sum, L_orig = 0.0, ca.SX.zeros(3), ca.SX.zeros(3), ca.SX.zeros(3)
        for j, iner in enumerate(t.inertias):
            if iner.mass <= 1e-9:
                continue
            mb = float(iner.mass)
            m_tot += mb
            R_j, lev = oMi_R[j], ca.DM(iner.lever)
            c_j = oMi_p[j] + R_j @ lev
            cd_j = R_j @ (v_b[j] + ca.cross(w_b[j], lev))
            mc_sum = mc_sum + mb * c_j
            P_sum = P_sum + mb * cd_j
            L_orig = L_orig + mb * ca.cross(c_j, cd_j) + R_j @ (ca.DM(iner.inertia) @ w_b[j])
        cg = mc_sum / m_tot
        return ca.Function('centroidal', [q, v], [cg, P_sum, L_orig - ca.cross(cg, P_sum)])

    def build_selfcol_expr(self, oMf_p) -> ca.SX | None:
        t, body_gaps = self.tree, {}
        for i, j in self.pairs:
            (fa, ra, _), (fb, rb, _) = self.spheres[i], self.spheres[j]
            key = tuple(sorted((t.frames[fa].parent_joint, t.frames[fb].parent_joint)))
            body_gaps.setdefault(key, []).append(ca.sqrt(ca.sumsqr(oMf_p[fa] - oMf_p[fb]) + 1e-12) - (ra + rb + self.self_margin))
        sc = [sx_ks_min(gaps, beta=KS_BETA) for gaps in body_gaps.values()]
        return ca.vertcat(*sc) if sc else None

    def selfcol_fn(self, q: ca.SX, oMf_p=None) -> ca.Function | None:
        """Base-pose-invariant self-collision KS soft-min (uses local FK on q[iq], cutting J/H nnz by ~35% with 0 error)."""
        if not self.pairs:
            return None
        if self.nj > 0 and getattr(self.tree, 'has_free_base', self.nq == self.nv + 1 and self.nv >= 6):
            _, _, oMf_loc = self.tree.sx_frames_fk(self._local_q(q[self.iq]))
            expr = self.build_selfcol_expr(oMf_loc)
        else:
            expr = self.build_selfcol_expr(oMf_p if oMf_p is not None else self.tree.sx_frames_fk(q)[2])
        return ca.Function('selfcol', [q], [expr]) if expr is not None else None

    def ground_clearance_fn(self, *, exclude_links: tuple[str, ...] | set[str] = (),
                            exclude_frames: tuple[int, ...] | set[int] = (), include_feet: bool = True,
                            margin: float | None = None, z_floor: float = 0.0,
                            name: str = 'ground_clear') -> ca.Function | None:
        """Build a CasADi ground-clearance function z_sphere - (z_floor + radius + margin) >= 0 with link/frame filtering."""
        ex_links, ex_frames = set(exclude_links), set(int(f) for f in exclude_frames)
        m = self.clear_min if margin is None else float(margin)
        q = ca.SX.sym('q', self.nq)
        _, _, oMf_p = self.tree.sx_frames_fk(q)
        rows = [
            oMf_p[fid][2] - (float(z_floor) + rad + m)
            for (fid, rad, is_non_ee), link in zip(self.spheres, self.sphere_links)
            if (include_feet or is_non_ee) and link not in ex_links and fid not in ex_frames
        ]
        return ca.Function(name, [q], [ca.vertcat(*rows)]) if rows else None

    def com_fn(self, q: ca.SX, oMi_R, oMi_p) -> ca.Function:
        num = sum(float(iner.mass) * (oMi_p[j] + oMi_R[j] @ ca.DM(iner.lever)) for j, iner in enumerate(self.tree.inertias) if iner.mass > 1e-9)
        return ca.Function('com', [q], [num / float(self.mass)])

    def stance_q(self, name, R=None):
        s = self.stances[name]
        q = self.q_from([0, 0, 0], (Rot.from_euler('y', s['pitch']) if R is None else R).as_quat(), s['joints'])
        q[2] = -self.contact_points_z(q, s['contact']).min()
        return q

    def symbolic(self, *, include_impact: bool = False):
        nf = len(self.tree.frames)
        if self._sym_cached is not None and self._sym_cached[0] == nf:
            out = self._sym_cached[1]
            if include_impact:
                _ = out['impact']
            return out
        t = self.tree
        q, v, a = ca.SX.sym('q', self.nq), ca.SX.sym('v', self.nv), ca.SX.sym('a', self.nv)
        f = ca.SX.sym('f', 3 * self.npts)
        oMi_R, oMi_p, oMf_p = t.sx_frames_fk(q)
        jacs = {}
        jac = lambda fid: jacs[fid] if fid in jacs else jacs.setdefault(fid, t.sx_frame_jacobian_lwa(oMi_R, oMi_p, oMf_p[fid], fid))

        def wrench_gen(fv):
            tau = 0
            for ei, e in enumerate(self.ee):
                for pi_, fid in enumerate(e.points):
                    fi = fv[3 * (self.fslice[ei].start + pi_):3 * (self.fslice[ei].start + pi_) + 3]
                    J = jac(fid)
                    tau = tau + (J.T @ ca.vertcat(fi, ca.cross(ca.vertcat(0, 0, -e.radius), fi)) if e.kind == 'wheel' else J[:3, :].T @ fi)
            return tau

        inv_dyn = ca.Function('inv_dyn', [q, v, a, f], [t.sx_rnea(q, v, a) - wrench_gen(f)])
        zs, cv = [], []
        for e in self.ee:
            J = jac(e.frame)
            if e.kind == 'wheel':
                zs.append(oMf_p[e.frame][2] - e.radius)
                cv.append(J[:3, :] @ v + ca.cross(J[3:, :] @ v, ca.vertcat(0, 0, -e.radius)))
            elif e.kind == 'line':
                zs.extend(oMf_p[fid][2] for fid in e.points)
                w_loc = oMi_R[t.frames[e.frame].parent_joint].T @ (J[3:, :] @ v)
                cv.append(ca.vertcat((sum(jac(fid)[:3, :] for fid in e.points) / len(e.points)) @ v, w_loc[1], w_loc[2]))
            else:
                zs.extend(oMf_p[fid][2] for fid in e.points)
                cv.append(J @ v)
        whls = [e for e in self.ee if e.kind == 'wheel']
        bx = lambda e: (oMi_R[0].T @ (oMf_p[e.frame] - q[:3]))[0]
        pairs_lr = [(i, j) for i, j in enumerate(getattr(self, 'ee_mirror', None) or []) if i < j]
        gs = [(fid, r) for fid, r, g in self.spheres if g]
        dv = ca.SX.sym('dv', self.nv)

        def _build_impact():
            M, vm, vpl = t.sx_crba(q), ca.SX.sym('vm', self.nv), ca.SX.sym('vp', self.nv)
            return ca.Function('impact', [q, vm, vpl, f], [(M @ (vpl - vm) - wrench_gen(f)) / ca.diag(M)])

        base = dict(
            inv_dyn=inv_dyn,
            kin=ca.Function('kin', [q, v], [ca.vertcat(*zs), ca.vertcat(*cv)]) if self.ee else None,
            pt_vel=ca.Function('pt_vel', [q, v], [ca.vertcat(*[jac(e.points[0])[:3, :] @ v for e in self.ee])]) if self.ee else None,
            hub=ca.Function('hub', [q, v], [ca.vertcat(*[(jac(e.frame)[:3, :] @ v)[:2] for e in whls])]) if whls else None,
            pad_wz=ca.Function('pad_wz', [q, v], [ca.vertcat(*[jac(e.frame)[5, :] @ v for e in whls])]) if whls else None,
            hub_pos=ca.Function('hub_pos', [q], [ca.vertcat(*[oMf_p[e.frame][:2] for e in whls])]) if whls else None,
            ee_xy=ca.Function('ee_xy', [q], [ca.vertcat(*[oMf_p[e.frame][:2] for e in self.ee])]) if self.ee else None,
            split=ca.Function('split', [q], [ca.vertcat(*[bx(self.ee[i]) - bx(self.ee[j]) for i, j in pairs_lr])]) if pairs_lr else None,
            clear=ca.Function('clear', [q], [ca.vertcat(*[oMf_p[fid][2] - r for fid, r in gs])]) if gs else None,
            selfcol=self.selfcol_fn(q, oMf_p),
            integrate=ca.Function('integrate', [q, dv], [t.sx_integrate(q, dv)]),
            omega_world=ca.Function('omega_world', [q, v], [oMi_R[0] @ v[3:6]]),
        )
        out = _LazySymDict(base, {'impact': _build_impact})
        if include_impact:
            _ = out['impact']
        self._sym_cached = (nf, out)
        return out
