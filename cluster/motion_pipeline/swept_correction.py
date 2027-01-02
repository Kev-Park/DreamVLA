"""Generate small, localized corrections from repeated free executions.

Hand clearance uses a contact-point derivative at the actual colliding
link. For the object, estimate a translation that would move the loaded
object outside the contacted limb, and fit all supporting arms together.
These derivatives predict one local command change only. They do not
impose any constraints, attachments or feedback on the subsequent robot.
"""
from collections import Counter

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .camera_reach import camera_targets
from .carry_refinement import clamp_vec, fade
from .contact_score import load_episode
from .coupled_patch import box_step, fit_cubic
from .execution_probes import core


def from_samples(m, names, b, t, close, lift, end, idle, active):
    """Report the deepest relevant pair per time bin and its direction.

    Use all repetitions. For the free hand include short contacts between
    30 Hz frames. Ignore body-payload overlap as soon as the grasp unloads.
    A fallen box near an ankle is not a target to keep reaching for.
    """
    result = {}
    counts = Counter()
    stamps = []
    for r, _ in b["cases"]:
        z = load_episode(b["path"], r)
        order = [7+z["joint_names"].tolist().index(n) for n in names]
        times = z["time"]
        ids = np.flatnonzero((times>.13) & (times<close-.15))
        if idle is None:
            load = np.linalg.norm(z["object_hand_force"], axis=2)
            both = np.ones(len(times), bool)
            for s in active:
                j = 7*int(s=="right")
                both &= load[:, j:j+7].sum(1)>.1
            ids = np.flatnonzero((times>lift-.25) & (times<end+.20) & both)[::3]
        for j in ids:
            q = np.r_[z["qpos"][j, :7], z["qpos"][j, order]]
            m.pose(q, z["object_pose_wxyz"][j], names)
            i = int(np.clip(round(float(times[j])*30), 0, len(t)-1))
            for hit in m.d.contact:
                if hit.dist >= -1.e-6:
                    continue
                a, u = map(int, hit.geom)
                x = "room" if idle else "robot"
                y = "robot" if idle else "object"
                n = hit.frame[:3].copy()
                if m.kinds[u]==x:
                    a, u, n = u, a, -n
                if not (m.kinds[a]==x and m.kinds[u]==y and m.enabled(a) and m.enabled(u)):
                    continue
                link = int(m.m.geom_bodyid[u if idle else a])
                name = m.m.body(link).name
                if idle:
                    if not name.startswith((idle+"_hand_", idle+"_wrist_")):
                        continue
                elif not any(w in name for w in ("knee", "hip", "ankle", "pelvis", "torso")):
                    continue
                key = (r["slot"], i)
                depth = float(-hit.dist)
                if key in result and depth<=result[key][0]:
                    continue
                result[key] = (depth, n, name, link, hit.pos.copy(), q.copy(),
                               z["object_pose_wxyz"][j].copy(), float(times[j]))
    for v in result.values():
        counts[v[2]] += 1
        stamps.append(v[-1])
    info = dict(links=dict(counts), bins=len(result),
                max_depth_mm=1000*max((v[0] for v in result.values()), default=0.),
                first_s=min(stamps, default=None), last_s=max(stamps, default=None))
    return result, info


def sweep_free(m, names, b, t, close, lift, end, active, cols):
    side, = {"left", "right"}-set(active)
    hits, info = from_samples(m, names, b, t, close, lift, end, side, active)
    if not hits:
        raise ValueError("No measured free-hand overlap to repair")
    # Minimize weighted joint displacement for a unit gap increase.
    # Use a broad pulse so actuator phase lag does not eat the margin.
    dofs = [m.m.jnt_dofadr[m.m.joint(names[j]).id] for j in cols]
    blocks = []
    for (_, i), (depth, normal, name, link, point, q, o, stamp) in hits.items():
        m.pose(q, o, names, collisions=False)
        jac = np.zeros((3, m.m.nv))
        mj.mj_jac(m.m, m.d, jac, None, point, link)
        blocks.append((stamp, depth, normal@jac[:, dofs]))
    times, depths, A = map(np.stack, zip(*blocks))
    # The extremes can come from different contacts. Retain support for
    # each distinct time instead of fitting just the worst repetition.
    def step(gap, lead, wrist):
        power = np.array([wrist if "wrist" in names[j] else 1. for j in cols])
        B = A * power
        unit = B*power / ((B*B).sum(1)+.0016)[:, None]
        distance = abs(t[:, None]+lead-times[None, :])
        weight = np.exp(-.5*(distance/.13)**2)
        gate = fade((.51-distance.min(1))/.32)*fade((close-t-.06)/.22)
        dq = weight@((depths+gap)[:, None]*unit) / np.maximum(1.e-6, weight.sum(1))[:, None]
        return fit_cubic(t, dq*gate[:, None])
    trials = [(.002, .11, 1.), (.005, .11, 1.), (.011, .11, 1.), (.020, .11, 1.),
              (.007, .11, 4.), (.012, .035, 2.)]
    return [(dict(gap_m=d, lead_s=l, wrist_scale=w), step(d,l,w)) for d,l,w in trials], info


def sweep_elbow(m, names, t, close, cols, obs, camera, active):
    """Trade some pre-grasp wrist compliance for a less exaggerated elbow."""
    side, = active
    eye, R, K, uv = camera
    pj = K @ R.T
    pos = []
    elbow = m.m.body(side+"_elbow_link").id
    J = obs["J"][:,0].copy()
    E = obs["elbows"][:, int(side=="right")]
    for q, o in zip(obs["q"], obs["o"]):
        m.pose(q, o, names, collisions=False)
        pos.append(m.R@m.d.xpos[elbow]+m.t)
    h = (np.stack(pos)-eye)@pj.T
    p = h[:,:2]/h[:,2:]
    G = (pj[None,:2]-p[:,:,None]*pj[None,2])/K[0,0]
    goal = (uv[:,18+int(side=="right")]-p)*h[:,2:]/K[0,0]
    # Keep elbow residuals in metres. A persistent shoulder/limb length
    # difference should not cause large swings near actual acquisition.
    goal = clamp_vec(goal,.12)*fade((t-.13)/.5)[:,None]*fade((close-t-.73)/.80)[:,None]
    J[:,3:] *= .084
    def step(preserve,gain):
        A = np.concatenate((G@E,preserve*J),axis=1)
        rhs = np.c_[gain*goal, np.zeros((len(t),6))]
        cap = np.full((len(t),len(cols)),.24)
        return fit_cubic(t,box_step(A,rhs,-cap,cap,np.full(len(cols),.098)))
    trials = [(1.25,.27),(1.25,.68),(.72,.40),(.72,.9),(.32,.36),(.32,.76)]
    return [(dict(preserve=w,gain=g),step(w,g)) for w,g in trials], dict(
        projected_correction_mm=1000*float(np.linalg.norm(goal,axis=1).max()))


def sweep_load(m, names, b, t, close, lift, end, active, cols, obs):
    """Route a carried object past a body surface without changing hand span."""
    hits,info = from_samples(m,names,b,t,close,lift,end,None,active)
    if not hits:
        raise ValueError("No loaded payload overlap to repair")
    normal,depth,pressure = [],[],[]
    ixs = []
    for (_,i),(d,n,name,link,point,q,o,stamp) in hits.items():
        # Detect when deep overlap would pull the load through a knee.
        # The anterior side of both knees is an alternate route.
        ixs.append(stamp)
        normal.append(m.R@n)
        depth.append(d)
        pressure.append(Rotation.from_quat(q[[4,5,6,3]]).as_matrix()[:,0])
    N,F = map(np.stack,(normal,pressure))
    F[:,2] = 0.
    F /= np.maximum(.1,np.linalg.norm(F,axis=1))[:,None]
    tt = np.array(ixs)
    distance = abs(t[:,None]-tt)
    dep = np.array(depth)
    weight = np.exp(-.5*(distance/.23)**2)*(.013+dep)[None,:]
    norm = weight.sum(1)
    weight /= np.maximum(1.e-9,norm)[:,None]
    gate = fade((.7-distance.min(1))/.44)*fade((t-lift+.087)/.30)
    if end<t[-1]-.40:
        gate *= fade((end+.24-t)/.55)
    # Derivatives at the payload center from each supporting wrist. A
    # differential residual penalizes breaking the two-handed grip.
    P = obs["P"].copy()
    P[:,:,3:] *= .18
    def step(gain,anterior,lead):
        displacement = ((1.-anterior)*N + anterior*F)*(.022+dep[:,None])
        goal = gain*(weight@displacement)*gate[:,None]
        goal = np.c_[goal,np.zeros_like(goal)]
        A = P.reshape(len(t),-1,len(cols))
        rhs = np.tile(goal,(1,len(active)))
        if len(active)==2:
            A = np.concatenate((A,1.65*(P[:,0]-P[:,1])),axis=1)
            rhs = np.c_[rhs,np.zeros_like(goal)]
        cap = np.full((len(t),len(cols)),.34)
        y = fit_cubic(t,box_step(A,rhs,-cap,cap,np.full(len(cols),.085)))
        return np.column_stack([np.interp(t+lead,t,x) for x in y.T])
    trials = [(.60,0.,.105),(1.13,0.,.105),(1.55,0.,.18),
              (.87,.61,.105),(1.32,.69,.18),(1.21,1.,.05)]
    return [(dict(gain=g,front=w,lead_s=l),step(g,w,l)) for g,w,l in trials],info


def changes(reason, refs, c, m, names, b, t, close, lift, end):
    active = c["active_hands"]
    idle = reason=="sweep_free"
    cols = [k for k,n in enumerate(names[:29]) if any(v in n for v in ("elbow","shoulder","wrist"))
            and (any(n.startswith(s+"_") for s in active)!=idle)]
    if idle:
        trials,info = sweep_free(m,names,b,t,close,lift,end,active,cols)
    else:
        jid = np.array([m.m.joint(names[j]).id for j in cols])
        obs = core(m,c,t,names,b,jid)
        if reason=="sweep_elbow":
            trials,info = sweep_elbow(m,names,t,close,cols,obs,camera_targets(refs,c,t),active)
        else:
            assert reason=="sweep_load"
            trials,info = sweep_load(m,names,b,t,close,lift,end,active,cols,obs)
        info.update(representative=obs["rep_sha"])
    info.update(case_hashes=[r["data_sha256"] for r,e in b["cases"]], joints=[names[j] for j in cols])
    gain = fade((t-.101)/.2)
    gain[:4] = 0.
    if reason!="sweep_load":
        gain *= fade((close-t-.09)/.32)
    edits = []
    for params,x in trials:
        full = np.zeros((len(t),29))
        full[:,cols] = x*gain[:,None]
        edits.append((params,full))
    return info,edits
