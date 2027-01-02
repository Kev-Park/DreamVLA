"""Counter systematic motion of a held object with a terminal arm cue.

Take repeated free executions of the exact same command. Estimate object
drift separately from wrist motion. Use the measured palm Jacobian to
construct a small, smooth opposing displacement in the final preview.
The scoring window, physical targets and actuator clocks never change.
"""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .carry_refinement import fade, clamp_vec
from .contact_score import load_episode
from .coupled_patch import box_step


def drift(m, sides, names, blocks):
    """Fit a rigid twist over the physical hold. No detached falls in the fit."""
    cols = np.array([i for i, n in enumerate(names[:29]) if
                     any(n.startswith(s+"_") for s in sides)
                     and any(k in n for k in ("wrist", "shoulder", "elbow"))])
    assert len(cols)==7*len(sides)
    dofs = m.m.jnt_dofadr[[m.m.joint(names[k]).id for k in cols]]
    bodies = [m.m.body(s+"_wrist_yaw_link").id for s in sides]
    rows = []
    omitted = []
    for b in blocks:
        for r, event in b["cases"]:
            if (not r["complete_episode"] or not r["end_mechanism"]
                    or r["carry_joint"]<.8 or not event["full_event"]):
                omitted.append(r["data_sha256"])
                continue
            z = load_episode(b["path"], r)
            order = [7 + z["joint_names"].tolist().index(n) for n in names]
            t = z["time"].astype(float)
            O = z["object_pose_wxyz"].astype(float)
            ix = np.flatnonzero(t>=t[-1]-.4)
            assert 76<=len(ix)<=82
            orient = Rotation.from_quat(O[ix][:, [4,5,6,3]])
            angles = (orient*orient[0].inv()).as_rotvec()
            dt = t[ix]-t[ix].mean()
            twist = .4*dt@np.c_[O[ix,:3],angles]/np.dot(dt,dt)
            if np.linalg.norm(twist[:3])>.05 or np.linalg.norm(twist[3:])>.3:
                omitted.append(r["data_sha256"])
                continue
            w = []
            for k in ix[::8]:
                m.pose(np.r_[z["qpos"][k,:7],z["qpos"][k,order]], O[k], names, collisions=False)
                w.append(m.d.xpos[bodies]@m.R.T+m.t)
            jac = []
            for body in bodies:
                J = np.zeros((6,m.m.nv))
                mj.mj_jacBody(m.m,m.d,J[:3],J[3:],body)
                jac.append(np.vstack((m.R@J[:3,dofs],m.R@J[3:,dofs])))
            rows.append((r["data_sha256"],twist,np.mean(w,axis=0)-O[ix,:3].mean(0),
                         np.array(jac),w[-1]-w[0]))
    assert len(rows)>=2, "need two timed and sustained transports to estimate drift"
    twist, arm, J, observed = [np.median([r[k] for r in rows],axis=0) for k in range(1,5)]
    proof = dict(retained=[r[0] for r in rows], omitted=omitted, twist_m_rad=twist.tolist(),
                 wrist_displacement_m=observed.tolist(),
                 twist_iqr=np.percentile([r[1] for r in rows],[25,75],axis=0).tolist())
    return cols, twist, arm, J, proof


def counter_drift(m, c, t, q, names, blocks, query, lo, hi, legs):
    base = blocks[0]["arms"].astype(float)
    cols, twist, arm, J, proof = drift(m, c["active_hands"], names, blocks)
    stop = t[np.flatnonzero(np.abs(query-query[-1])<1.e-7)[0]]
    # A perfectly flat sampling clock cannot express a new motion.
    # Advance it slightly in the unused interval. Freeze the old upper
    # body in position before adding the opposing displacement. Always
    # retain one timing-only control for each onset.
    anchor = query[-1]
    at = int(np.ceil(anchor*30.-1.e-7))
    assert stop<t[-1]-.58 and at+4<len(t) and abs(t[at]-anchor)<.034
    assert not base[at-1:,legs].any()
    end = min(at+7,len(t)-1)
    while end>at+3 and abs(q[at:end+1,7+np.array(legs)]-q[at,7+np.array(legs)]).max()>.035:
        end -= 1
    leg_change = float(abs(q[at:end+1,7+np.array(legs)]-q[at,7+np.array(legs)]).max())
    assert leg_change<.06, "remaining leg reference is not quiet"
    proof.update(leg_change_rad=leg_change, anchor_s=float(anchor), held_at_s=float(stop),
                 cue_end_s=float(t[end]))
    upper = np.array([i for i in range(29) if i not in legs])
    ref = q[:,7:36]+base
    freeze = np.zeros_like(base)
    freeze[at:,upper] = ref[at,upper]-ref[at:,upper]
    translation = clamp_vec(twist[:3],.014)
    spin = clamp_vec(twist[3:],.042)
    lower = np.maximum((lo-base-freeze)[at:end+1,cols].max(0),-.095)
    higher = np.minimum((hi-base-freeze)[at:end+1,cols].min(0),.095)
    lower, higher = np.minimum(0.,lower), np.maximum(0.,higher)
    B = J.copy()
    B[:,3:] *= .14
    B = B.reshape(-1,len(cols))
    trials = []
    for delay in (.0,.29):
        start = max(stop, t[-1]-.94+delay)
        u = np.clip((t-start)/(t[-1]-start),0.,1.)
        clock = query + (t[end]-anchor)*fade(u)
        assert np.all(np.diff(clock)>=-1.e-6) and np.max(np.diff(clock))<=.10
        scale = np.clip((t-t[at])/(t[end]-t[at]),0.,1.)
        for gain,tilt in ((0.,0.),(.6,0.),(1.25,0.),(1.9,0.),(.76,.65),(1.4,1.),(-.75,.0)):
            trans = translation + tilt*np.cross(spin,arm)
            v = np.c_[trans,np.tile(.14*tilt*spin,(len(J),1))]
            desired = -gain*v.ravel()*(t[-1]-start)/.4
            d = box_step(B[None],desired[None],lower[None],higher[None],.054)[0]
            delta = freeze.copy()
            delta[:,cols] += scale[:,None]*d
            assert not delta[:at].any() and not delta[:,legs].any()
            info = dict(gain=gain, tilt=tilt, start_s=float(start),
                        arm_trim_rad=d.tolist(), predicted_m=(J[:,:3]@d).tolist())
            trials.append((info,delta,clock))
    return proof,trials
