"""Pure-Python / CasADi rigid-body tree and Featherstone dynamics (R^3 x SO(3) floating base + revolute tree)."""
from pathlib import Path
import xml.etree.ElementTree as ET
from dataclasses import dataclass
import casadi as ca, numpy as np
from scipy.spatial.transform import Rotation as Rot

G = 9.81

_skew_np = lambda v: np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], np.float64)
_skew_sx = lambda v: ca.vertcat(ca.horzcat(0, -v[2], v[1]), ca.horzcat(v[2], 0, -v[0]), ca.horzcat(-v[1], v[0], 0))

def _rodrigues_np(axis, q):
    K = _skew_np(axis); return np.eye(3) + np.sin(q) * K + (1.0 - np.cos(q)) * (K @ K)

def _rodrigues_sx(axis, q):
    K = _skew_sx(ca.DM(axis)); return ca.SX.eye(3) + ca.sin(q) * K + (1.0 - ca.cos(q)) * (K @ K)

def _quat_to_mat_np(q):
    x, y, z, w = q; s = 2.0 / (x * x + y * y + z * z + w * w)
    return np.array([[1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                     [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
                     [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]], np.float64)

def _quat_to_mat_sx(q):
    x, y, z, w = q[0], q[1], q[2], q[3]; s = 2.0 / (x * x + y * y + z * z + w * w)
    return ca.vertcat(ca.horzcat(1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)),
                      ca.horzcat(s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)),
                      ca.horzcat(s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)))

def _quat_mul_sx(a, b):
    ax, ay, az, aw = a[0], a[1], a[2], a[3]; bx, by, bz, bw = b[0], b[1], b[2], b[3]
    return ca.vertcat(aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                      aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)

def _exp3_quat_sx(dw):
    th2 = ca.sumsqr(dw); small = th2 < 1e-8; th = ca.sqrt(ca.if_else(small, 1.0, th2))
    c = ca.if_else(small, 1.0 - th2 / 8.0 + th2 * th2 / 384.0, ca.cos(0.5 * th))
    s = ca.if_else(small, 0.5 - th2 / 48.0 + th2 * th2 / 3840.0, ca.sin(0.5 * th) / th)
    return ca.vertcat(dw * s, c)

@dataclass
class BodyInertia:
    mass: float; lever: np.ndarray; inertia: np.ndarray
    def matrix6(self):
        C = _skew_np(self.lever); mC = self.mass * C
        return np.block([[self.mass * np.eye(3), -mC], [mC, self.inertia - self.mass * (C @ C)]])

@dataclass
class JointSpec:
    name: str; parent: int; R: np.ndarray; p: np.ndarray; axis: np.ndarray; idx_q: int; idx_v: int

@dataclass
class FrameSpec:
    name: str; parent_joint: int; R: np.ndarray; p: np.ndarray

def _combine_inertia(m1, c1, I1, m2, c2, I2):
    m = m1 + m2
    if m <= 1e-12: return 0.0, np.zeros(3), I1 + I2
    c = (m1 * c1 + m2 * c2) / m; shift = lambda mass, d: mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return float(m), c, I1 + I2 + shift(m1, c1 - c) + shift(m2, c2 - c)

def _mj_zalign(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, np.float64); z = z / np.linalg.norm(z); c = float(z[2])
    if c > 1.0 - 1e-12: return np.eye(3)
    if c < -1.0 + 1e-12: return np.diag((1.0, -1.0, -1.0))
    ax = np.array((-z[1], z[0], 0.0)); return _rodrigues_np(ax / np.linalg.norm(ax), float(np.arccos(c)))

def _mj_rot(el: ET.Element, angle_scale: float, eulerseq: str) -> np.ndarray:
    if (s := el.get('quat')) is not None:
        w, x, y, z = np.fromstring(s, sep=' '); return _quat_to_mat_np((x, y, z, w))
    if (s := el.get('euler')) is not None:
        return Rot.from_euler(eulerseq.swapcase(), np.fromstring(s, sep=' ') * angle_scale).as_matrix()
    if (s := el.get('axisangle')) is not None:
        v = np.fromstring(s, sep=' '); ax = v[:3] / np.linalg.norm(v[:3]); return _rodrigues_np(ax, v[3] * angle_scale)
    if (s := el.get('xyaxes')) is not None:
        v = np.fromstring(s, sep=' '); x = v[:3] / np.linalg.norm(v[:3]); y = v[3:6] - np.dot(v[3:6], x) * x; y /= np.linalg.norm(y)
        return np.column_stack((x, y, np.cross(x, y)))
    if (s := el.get('zaxis')) is not None:
        return _mj_zalign(np.fromstring(s, sep=' '))
    return np.eye(3)

def mjcf_expand_includes(root: ET.Element, base_dir: Path | None, _seen: frozenset[Path] = frozenset(),
                         included_out: list[Path] | None = None) -> ET.Element:
    """In-place lightweight expansion of MJCF <include file="..."/> tags (modeled on MuJoCo's XML reader)."""
    if base_dir is None: return root
    def walk(el: ET.Element):
        i = 0
        while i < len(el):
            ch = el[i]
            if ch.tag == 'include' and (fn := ch.get('file')):
                p = (base_dir / fn).resolve()
                if p in _seen: raise ValueError(f'Cyclic MJCF <include>: {p}')
                if included_out is not None: included_out.append(p)
                inc = mjcf_expand_includes(ET.fromstring(p.read_text()), p.parent, _seen | {p}, included_out=included_out)
                el.remove(ch)
                for k, sub in enumerate(list(inc)): el.insert(i + k, sub)
                i += len(inc)
            else:
                walk(ch); i += 1
    walk(root); return root

def _mj_defaults(root: ET.Element, tag: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    def walk(el: ET.Element, inherited: dict[str, str]):
        cur = dict(inherited)
        if (child := el.find(tag)) is not None: cur.update(child.attrib)
        out[el.get('class', '')] = cur
        for sub in el.findall('default'): walk(sub, cur)
    for top in root.findall('default'): walk(top, {})
    return out

def _mj_geom_inertia(body_el: ET.Element, geom_defs: dict[str, dict[str, str]], cls: str, angle_scale: float, eulerseq: str):
    """Fallback mass/inertia from primitive <geom>s when <inertial> is absent (exact MuJoCo formulas)."""
    mt, ct, It = 0.0, np.zeros(3), np.zeros((3, 3))
    for g in body_el.findall('geom'):
        ga = {**geom_defs.get(g.get('class', cls), {}), **g.attrib}
        gtype = ga.get('type', 'sphere')
        if gtype not in ('sphere', 'box', 'cylinder', 'capsule'): continue
        if 'fromto' in ga:
            ft = np.fromstring(ga['fromto'], sep=' '); p0, p1 = ft[:3], ft[3:6]; d = p1 - p0; L = float(np.linalg.norm(d))
            pos, Rg, hh = 0.5 * (p0 + p1), (_mj_zalign(d) if L > 1e-12 else np.eye(3)), 0.5 * L
            r = float(np.fromstring(ga['size'], sep=' ')[0])
        else:
            pos = np.fromstring(ga.get('pos', '0 0 0'), sep=' ')
            Rg = _mj_rot(ET.Element('geom', ga), angle_scale, eulerseq)
            sz = np.fromstring(ga.get('size', '0'), sep=' ')
            r, hh = float(sz[0]), (float(sz[1]) if len(sz) > 1 else 0.0)
        if gtype == 'sphere': vol = (4.0 / 3.0) * np.pi * r ** 3
        elif gtype == 'box': vol = 8.0 * float(sz[0] * sz[1] * sz[2])
        elif gtype == 'cylinder': vol = 2.0 * np.pi * r * r * hh
        else: vol = 2.0 * np.pi * r * r * hh + (4.0 / 3.0) * np.pi * r ** 3
        m = float(ga['mass']) if 'mass' in ga else float(ga.get('density', 1000.0)) * vol
        if m <= 1e-12: continue
        if gtype == 'sphere': diag = np.full(3, 0.4 * m * r * r)
        elif gtype == 'box':
            hx, hy, hz = float(sz[0]), float(sz[1]), float(sz[2])
            diag = (m / 3.0) * np.array((hy * hy + hz * hz, hx * hx + hz * hz, hx * hx + hy * hy))
        elif gtype == 'cylinder':
            h = 2.0 * hh; izz = 0.5 * m * r * r; ixy = m * (3.0 * r * r + h * h) / 12.0; diag = np.array((ixy, ixy, izz))
        else:
            h = 2.0 * hh; vc = np.pi * r * r * h; vs = (4.0 / 3.0) * np.pi * r ** 3; mc, ms = m * vc / (vc + vs), m * vs / (vc + vs)
            izz = 0.5 * mc * r * r + 0.4 * ms * r * r
            ixy = mc * (0.25 * r * r + h * h / 12.0) + ms * (0.4 * r * r + 0.375 * r * h + 0.25 * h * h)
            diag = np.array((ixy, ixy, izz))
        mt, ct, It = _combine_inertia(mt, ct, It, m, pos, Rg @ np.diag(diag) @ Rg.T)
    return mt, ct, It

def _mj_inertial(body_el: ET.Element, angle_scale: float, eulerseq: str, geom_defs: dict | None = None, cls: str = ''):
    iner = body_el.find('inertial')
    if iner is None:
        return _mj_geom_inertia(body_el, geom_defs, cls, angle_scale, eulerseq) if geom_defs is not None else (0.0, np.zeros(3), np.zeros((3, 3)))
    m = float(iner.get('mass', 0.0)); pos = np.fromstring(iner.get('pos', '0 0 0'), sep=' ')
    if (fi := iner.get('fullinertia')) is not None:
        ixx, iyy, izz, ixy, ixz, iyz = np.fromstring(fi, sep=' ')
        return m, pos, np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], np.float64)
    if (di := iner.get('diaginertia')) is not None:
        R_in = _mj_rot(iner, angle_scale, eulerseq)
        return m, pos, R_in @ np.diag(np.fromstring(di, sep=' ')) @ R_in.T
    return m, pos, np.zeros((3, 3), np.float64)

def mjcf_joint_limits(root: ET.Element) -> dict[str, dict[str, float]]:
    """Extract per-joint (lower, upper, effort) limits from an MJCF XML root."""
    comp = root.find('compiler')
    angle_scale = 1.0 if (comp is not None and comp.get('angle', 'degree') == 'radian') else np.pi / 180.0
    autolimits = (comp is None) or (comp.get('autolimits', 'true').lower() != 'false')
    jnt_defs = _mj_defaults(root, 'joint')
    act_defs: dict[str, dict[str, dict[str, str]]] = {}
    act_frc: dict[str, float] = {}
    if (act_el := root.find('actuator')) is not None:
        for a in act_el:
            if (jn := a.get('joint')) is None: continue
            defs = act_defs.setdefault(a.tag, _mj_defaults(root, a.tag))
            aa = {**defs.get(a.get('class', ''), {}), **a.attrib}
            fl = aa.get('forcelimited')
            if (fl == 'true' or (fl is None and autolimits)) and 'forcerange' in aa:
                lo, hi = np.fromstring(aa['forcerange'], sep=' ')
                act_frc[jn] = float(max(abs(lo), abs(hi)))
    out: dict[str, dict[str, float]] = {}
    def walk(el: ET.Element, cls: str):
        cur_cls = el.get('childclass', cls)
        for j in el.findall('joint'):
            ja = {**jnt_defs.get(j.get('class', cur_cls), {}), **j.attrib}
            if ja.get('type', 'hinge') == 'free' or (jn := ja.get('name')) is None: continue
            info: dict[str, float] = {}
            la = ja.get('limited')
            if (la == 'true' or (la is None and autolimits)) and 'range' in ja:
                lo, hi = np.fromstring(ja['range'], sep=' ') * angle_scale
                info['lower'], info['upper'] = float(lo), float(hi)
            fa = ja.get('actuatorfrclimited')
            if (fa == 'true' or (fa is None and autolimits)) and 'actuatorfrcrange' in ja:
                lo, hi = np.fromstring(ja['actuatorfrcrange'], sep=' ')
                info['effort'] = float(max(abs(lo), abs(hi)))
            elif jn in act_frc:
                info['effort'] = act_frc[jn]
            out[jn] = info
        for cb in el.findall('body'): walk(cb, cur_cls)
    if (wb := root.find('worldbody')) is not None:
        for rb in wb.findall('body'): walk(rb, '')
    return out


class RigidBodyTree:
    """Rigid-body tree from MJCF (R^3 x SO(3) floating base + hinge joints; merges fixed subtrees & registers sites)."""
    def __init__(self, mjcf_xml: str | ET.Element, *, base_dir: Path | None = None):
        root = mjcf_xml if isinstance(mjcf_xml, ET.Element) else ET.fromstring(mjcf_xml)
        if base_dir is not None: mjcf_expand_includes(root, base_dir)
        if root.tag != 'mujoco': raise ValueError(f'Expected <mujoco> MJCF root, got <{root.tag}>')
        comp = root.find('compiler')
        angle_scale = 1.0 if (comp is not None and comp.get('angle', 'degree') == 'radian') else np.pi / 180.0
        eulerseq = comp.get('eulerseq', 'xyz') if comp is not None else 'xyz'
        jnt_defs, geom_defs = _mj_defaults(root, 'joint'), _mj_defaults(root, 'geom')
        wb = root.find('worldbody')
        roots = [] if wb is None else wb.findall('body')
        if len(roots) != 1: raise ValueError(f'Expected 1 root body under <worldbody>, got {len(roots)}')
        root_b = roots[0]
        self.joints = [JointSpec('root_joint', -1, np.eye(3), np.zeros(3), np.zeros(3), 0, 0)]
        self.frames: list[FrameSpec] = []; self._joint_id = {'root_joint': 0}; self._frame_id: dict[str, int] = {}
        root_cls = root_b.get('childclass', '')
        body_accum = [_mj_inertial(root_b, angle_scale, eulerseq, geom_defs, root_cls)]
        self._add_frame(root_b.get('name', 'root'), 0, np.eye(3), np.zeros(3))
        def add_sites(body_el: ET.Element, owner_jid: int, R_o: np.ndarray, p_o: np.ndarray):
            for st in body_el.findall('site'):
                if (sname := st.get('name')) and sname not in self._frame_id:
                    ps = np.fromstring(st.get('pos', '0 0 0'), sep=' ')
                    self._add_frame(sname, owner_jid, R_o @ _mj_rot(st, angle_scale, eulerseq), p_o + R_o @ ps)
        add_sites(root_b, 0, np.eye(3), np.zeros(3))
        def walk(body_el: ET.Element, owner_jid: int, R_in_owner: np.ndarray, p_in_owner: np.ndarray, cls: str):
            cur_cls = body_el.get('childclass', cls)
            for cb in body_el.findall('body'):
                pb, Rb = np.fromstring(cb.get('pos', '0 0 0'), sep=' '), _mj_rot(cb, angle_scale, eulerseq)
                Rc, pc = R_in_owner @ Rb, p_in_owner + R_in_owner @ pb
                ch_cls = cb.get('childclass', cur_cls)
                m_ch, c_ch, I_ch = _mj_inertial(cb, angle_scale, eulerseq, geom_defs, ch_cls)
                jnts = []
                for j in cb.findall('joint'):
                    ja = {**jnt_defs.get(j.get('class', ch_cls), {}), **j.attrib}
                    if ja.get('type', 'hinge') != 'free': jnts.append(ja)
                if not jnts:
                    m0, c0, I0 = body_accum[owner_jid]
                    body_accum[owner_jid] = _combine_inertia(m0, c0, I0, m_ch, pc + Rc @ c_ch, Rc @ I_ch @ Rc.T)
                    if (bname := cb.get('name')): self._add_frame(bname, owner_jid, Rc, pc)
                    add_sites(cb, owner_jid, Rc, pc); walk(cb, owner_jid, Rc, pc, ch_cls)
                else:
                    prev_jid, prev_jp = owner_jid, np.zeros(3)
                    for idx, ja in enumerate(jnts):
                        jtype, jname = ja.get('type', 'hinge'), ja.get('name')
                        if jtype != 'hinge': raise ValueError(f'Unsupported MJCF joint type {jtype!r} on {jname}')
                        jp = np.fromstring(ja.get('pos', '0 0 0'), sep=' ')
                        ax = np.fromstring(ja.get('axis', '0 0 1'), sep=' ')
                        if np.linalg.norm(ax) > 1e-12: ax = ax / np.linalg.norm(ax)
                        Rj, pj = (Rc, pc + Rc @ jp) if idx == 0 else (np.eye(3), jp - prev_jp)
                        jid = len(self.joints); self.joints.append(JointSpec(jname, prev_jid, Rj, pj, ax, 6 + jid, 5 + jid))
                        self._joint_id[jname] = jid
                        if idx < len(jnts) - 1:
                            body_accum.append((0.0, np.zeros(3), np.zeros((3, 3))))
                        else:
                            bp = -jp; body_accum.append((m_ch, c_ch + bp, I_ch))
                            if (bname := cb.get('name')): self._add_frame(bname, jid, np.eye(3), bp)
                            add_sites(cb, jid, np.eye(3), bp); walk(cb, jid, np.eye(3), bp, ch_cls)
                        prev_jid, prev_jp = jid, jp
        walk(root_b, 0, np.eye(3), np.zeros(3), '')
        self.inertias = [BodyInertia(m, c, I) for m, c, I in body_accum]; self.njoints = len(self.joints)
        self.has_free_base = True
        self.nq, self.nv, self.mass = 6 + self.njoints, 5 + self.njoints, float(sum(iner.mass for iner in self.inertias))
        self.armature = np.zeros(self.nv, np.float64); self.supports: list[list[int]] = []
        for jid, js in enumerate(self.joints): self.supports.append([jid] if js.parent < 0 else self.supports[js.parent] + [jid])

    def _add_frame(self, name: str, parent_joint: int, R: np.ndarray, p: np.ndarray) -> int:
        fid = len(self.frames); self.frames.append(FrameSpec(name, parent_joint, np.asarray(R, np.float64), np.asarray(p, np.float64))); self._frame_id[name] = fid; return fid

    def add_frame(self, name: str, parent_joint: int, parent_frame: int, pos: np.ndarray) -> int:
        pf = self.frames[parent_frame]
        if pf.parent_joint != parent_joint: raise ValueError(f'Frame {pf.name!r} belongs to joint {pf.parent_joint}, not {parent_joint}')
        return self._add_frame(name, parent_joint, pf.R, pf.p + pf.R @ np.asarray(pos, np.float64))

    def get_joint_id(self, name: str) -> int: return self._joint_id[name]
    def set_armature(self, name: str, val: float): self.armature[self.joints[self.get_joint_id(name)].idx_v] = float(val)
    def exist_frame(self, name: str) -> bool: return name in self._frame_id
    def get_frame_id(self, name: str) -> int: return self._frame_id[name]
    def neutral(self) -> np.ndarray: q = np.zeros(self.nq, np.float64); q[6] = 1.0; return q

    def forward_kinematics(self, q: np.ndarray):
        oMi_R, oMi_p = [_quat_to_mat_np(q[3:7])] + [None] * (self.njoints - 1), [np.array(q[:3], np.float64)] + [None] * (self.njoints - 1)
        for jid in range(1, self.njoints):
            js = self.joints[jid]; Rp, pp = oMi_R[js.parent], oMi_p[js.parent]
            oMi_R[jid], oMi_p[jid] = Rp @ js.R @ _rodrigues_np(js.axis, q[js.idx_q]), pp + Rp @ js.p
        return oMi_R, oMi_p

    def frame_placements(self, q: np.ndarray):
        oMi_R, oMi_p = self.forward_kinematics(q)
        return oMi_R, oMi_p, [oMi_R[fs.parent_joint] @ fs.R for fs in self.frames], [oMi_p[fs.parent_joint] + oMi_R[fs.parent_joint] @ fs.p for fs in self.frames]

    def center_of_mass(self, q: np.ndarray) -> np.ndarray:
        oMi_R, oMi_p = self.forward_kinematics(q)
        return np.asarray(sum(iner.mass * (oMi_p[j] + oMi_R[j] @ iner.lever) for j, iner in enumerate(self.inertias) if iner.mass > 0), np.float64) / self.mass

    def neutral_joint_axes(self, names: list[str]) -> np.ndarray:
        oMi_R, _ = self.forward_kinematics(self.neutral())
        return np.array([oMi_R[self.get_joint_id(n)] @ self.joints[self.get_joint_id(n)].axis for n in names])

    def symmetrize(self, mirror_pairs: list[tuple[int, int]]):
        oMi_R, oMi_p = self.forward_kinematics(self.neutral()); S, pair = np.diag([1.0, -1.0, 1.0]), {0: 0, **dict(mirror_pairs)}
        for k, m in pair.items():
            if pair.get(m) != k: raise ValueError(f'mirror_pairs is not an involution: {k} -> {m} -> {pair.get(m)}')
        world = {k: (self.inertias[k].mass, oMi_p[k] + oMi_R[k] @ self.inertias[k].lever, oMi_R[k] @ self.inertias[k].inertia @ oMi_R[k].T) for k in pair}
        new_iner, delta = {}, 0.0
        for k, m in pair.items():
            (ma, ca_w, Ia_w), (mb, cb_w, Ib_w) = world[k], world[m]; c_avg, I_avg = 0.5 * (ca_w + S @ cb_w), 0.5 * (Ia_w + S @ Ib_w @ S)
            Rk, pk = oMi_R[k], oMi_p[k]; new_iner[k] = BodyInertia(0.5 * (ma + mb), Rk.T @ (c_avg - pk), Rk.T @ I_avg @ Rk)
            delta = max(delta, float(np.linalg.norm(ca_w - c_avg)))
        for k, Y in new_iner.items(): self.inertias[k] = Y
        return delta

    def integrate_num(self, q: np.ndarray, dv: np.ndarray) -> np.ndarray:
        out = np.empty_like(q); out[:3] = q[:3] + dv[:3]; out[3:7] = (Rot.from_quat(q[3:7]) * Rot.from_rotvec(dv[3:6])).as_quat(); out[7:] = q[7:] + dv[6:]; return out

    def difference_num(self, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        return np.concatenate((q2[:3] - q1[:3], (Rot.from_quat(q1[3:7]).inv() * Rot.from_quat(q2[3:7])).as_rotvec(), q2[7:] - q1[7:]))

    def sx_frames_fk(self, q: ca.SX):
        oMi_R, oMi_p = [_quat_to_mat_sx(q[3:7])] + [None] * (self.njoints - 1), [q[:3]] + [None] * (self.njoints - 1)
        for jid in range(1, self.njoints):
            js = self.joints[jid]; Rp, pp = oMi_R[js.parent], oMi_p[js.parent]
            oMi_R[jid], oMi_p[jid] = Rp @ ca.DM(js.R) @ _rodrigues_sx(js.axis, q[js.idx_q]), pp + Rp @ ca.DM(js.p)
        return oMi_R, oMi_p, [oMi_p[fs.parent_joint] + oMi_R[fs.parent_joint] @ ca.DM(fs.p) for fs in self.frames]

    def sx_frame_jacobian_lwa(self, oMi_R, oMi_p, p_f: ca.SX, fid: int) -> ca.SX:
        R0, p0, J = oMi_R[0], oMi_p[0], ca.SX.zeros(6, self.nv)
        J[:3, :3], J[:3, 3:6], J[3:6, 3:6] = ca.SX.eye(3), -_skew_sx(p_f - p0) @ R0, R0
        for jid in self.supports[self.frames[fid].parent_joint]:
            if jid > 0:
                js = self.joints[jid]; a_w = oMi_R[jid] @ ca.DM(js.axis)
                J[:3, js.idx_v], J[3:6, js.idx_v] = ca.cross(a_w, p_f - oMi_p[jid]), a_w
        return J

    def sx_rnea(self, q: ca.SX, v: ca.SX, a: ca.SX) -> ca.SX:
        R0 = _quat_to_mat_sx(q[3:7]); v0_lin, w0 = R0.T @ v[:3], v[3:6]
        a0_lin = R0.T @ (a[:3] - ca.DM([0.0, 0.0, -G])) - ca.cross(w0, v0_lin)
        v_lin, v_ang = [v0_lin] + [None] * (self.njoints - 1), [w0] + [None] * (self.njoints - 1)
        a_lin, a_ang = [a0_lin] + [None] * (self.njoints - 1), [a[3:6]] + [None] * (self.njoints - 1)
        f_lin, f_ang, Rrel_l = [None] * self.njoints, [None] * self.njoints, [None] * self.njoints
        for jid in range(self.njoints):
            if jid > 0:
                js = self.joints[jid]; par = js.parent; Rrel = ca.DM(js.R) @ _rodrigues_sx(js.axis, q[js.idx_q]); Rrel_l[jid], Rt = Rrel, Rrel.T
                wJ, aJ = ca.DM(js.axis) * v[js.idx_v], ca.DM(js.axis) * a[js.idx_v]
                v_lin[jid], v_ang[jid] = Rt @ (v_lin[par] + ca.cross(v_ang[par], ca.DM(js.p))), Rt @ v_ang[par] + wJ
                a_lin[jid] = Rt @ (a_lin[par] + ca.cross(a_ang[par], ca.DM(js.p))) + ca.cross(v_lin[jid], wJ)
                a_ang[jid] = Rt @ a_ang[par] + aJ + ca.cross(v_ang[jid], wJ)
            I6 = ca.DM(self.inertias[jid].matrix6()); hi, fi = I6 @ ca.vertcat(v_lin[jid], v_ang[jid]), I6 @ ca.vertcat(a_lin[jid], a_ang[jid])
            f_lin[jid], f_ang[jid] = fi[:3] + ca.cross(v_ang[jid], hi[:3]), fi[3:] + ca.cross(v_ang[jid], hi[3:]) + ca.cross(v_lin[jid], hi[:3])
        tau = [ca.SX(0)] * self.nv
        for jid in range(self.njoints - 1, 0, -1):
            js = self.joints[jid]; tau[js.idx_v] = ca.dot(f_ang[jid], ca.DM(js.axis)) + float(self.armature[js.idx_v]) * a[js.idx_v]
            Rf = Rrel_l[jid] @ f_lin[jid]; f_lin[js.parent] += Rf; f_ang[js.parent] += Rrel_l[jid] @ f_ang[jid] + ca.cross(ca.DM(js.p), Rf)
        return ca.vertcat(R0 @ f_lin[0], f_ang[0], *tau[6:])

    def sx_crba(self, q: ca.SX) -> ca.SX:
        """10-parameter composite rigid-body inertia (m, h=m*c, symmetric J_0) modeled on MuJoCo mj_crb / Pinocchio."""
        m_c = [float(iner.mass) for iner in self.inertias]
        h_c = [ca.SX(ca.DM(iner.mass * iner.lever)) for iner in self.inertias]
        J_c = [ca.SX(ca.DM(iner.inertia + iner.mass * (float(np.dot(iner.lever, iner.lever)) * np.eye(3) - np.outer(iner.lever, iner.lever)))) for iner in self.inertias]
        R_list = [None] * self.njoints
        for jid in range(1, self.njoints):
            js = self.joints[jid]; R_list[jid] = ca.DM(js.R) @ _rodrigues_sx(js.axis, q[js.idx_q])
        for jid in range(self.njoints - 1, 0, -1):
            js = self.joints[jid]; par = js.parent; R, p_np = R_list[jid], js.p; m_i = m_c[jid]
            m_c[par] += m_i; hr = R @ h_c[jid]
            U = R @ J_c[jid]  # exploit symmetry of R J R^T (6 unique entries instead of 9)
            r00, r01, r02 = ca.dot(U[0, :], R[0, :]), ca.dot(U[0, :], R[1, :]), ca.dot(U[0, :], R[2, :])
            r11, r12, r22 = ca.dot(U[1, :], R[1, :]), ca.dot(U[1, :], R[2, :]), ca.dot(U[2, :], R[2, :])
            J_rot = ca.vertcat(ca.horzcat(r00, r01, r02), ca.horzcat(r01, r11, r12), ca.horzcat(r02, r12, r22))
            if float(np.dot(p_np, p_np)) > 0.0:
                p = ca.DM(p_np); h_c[par] = h_c[par] + hr + m_i * p
                ph = ca.dot(p, hr); pp = p @ hr.T
                shift_const = ca.DM(m_i * (float(np.dot(p_np, p_np)) * np.eye(3) - np.outer(p_np, p_np)))
                J_c[par] = J_c[par] + J_rot + shift_const + 2.0 * ph * ca.SX.eye(3) - (pp + pp.T)
            else:
                h_c[par] = h_c[par] + hr; J_c[par] = J_c[par] + J_rot
        M, R0 = ca.SX.zeros(self.nv, self.nv), _quat_to_mat_sx(q[3:7])
        M[:3, :3] = m_c[0] * ca.DM.eye(3)
        M[:3, 3:6] = -R0 @ _skew_sx(h_c[0]); M[3:6, :3] = M[:3, 3:6].T; M[3:6, 3:6] = J_c[0]
        for jid in range(1, self.njoints):
            js = self.joints[jid]; ax = ca.DM(js.axis)
            f_lin, f_ang = ca.cross(ax, h_c[jid]), J_c[jid] @ ax
            M[js.idx_v, js.idx_v] = ca.dot(ax, f_ang) + float(self.armature[js.idx_v]); k = jid
            while k > 0:
                jk = self.joints[k]; Rk = R_list[k]
                f_lin = Rk @ f_lin; f_ang = Rk @ f_ang + (ca.cross(ca.DM(jk.p), f_lin) if float(np.dot(jk.p, jk.p)) > 0.0 else 0)
                k = jk.parent
                if k > 0: jp = self.joints[k]; M[js.idx_v, jp.idx_v] = M[jp.idx_v, js.idx_v] = ca.dot(f_ang, ca.DM(jp.axis))
            M[:3, js.idx_v] = R0 @ f_lin; M[js.idx_v, :3] = M[:3, js.idx_v].T
            M[3:6, js.idx_v] = f_ang; M[js.idx_v, 3:6] = f_ang.T
        return M

    def sx_integrate(self, q: ca.SX, dv: ca.SX) -> ca.SX:
        qs = q[3:7]; return ca.vertcat(q[:3] + dv[:3], _quat_mul_sx(qs / ca.sqrt(ca.sumsqr(qs)), _exp3_quat_sx(dv[3:6])), q[7:] + dv[6:])
