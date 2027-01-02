"""Derive a pelvis cue from the support polygon and projected center of mass.

Use measured ankle departure as a diagnostic. Keep the feet of the plan
on their original transforms. A free-body rollout must test the response.
The extrapolated center is a planar heuristic, not a balance certificate.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from .carry_refinement import fade
from .coupled_patch import run_proposals
from .grip_clock import measured_grip
from .loaded_support import preshift
from .reference_diagnostics import RegisteredModel, digest
from .response_basis import observe, source
from .support_ik import SupportIK, leg_hash, norm


def project(m,t,q,obj,names,arms,shift):
    """Relative to ankle midpoint, forward is the initial pelvis heading."""
    root = m.m.body("pelvis").id
    f = Rotation.from_quat(q[0,[4,5,6,3]]).as_matrix()[:,0].copy()
    f[2] = 0.
    f /= norm(f)
    xyz = q.copy()
    xyz[:,:3] += shift
    xyz[:,7:36] += arms
    com, feet = [], []
    for i,v in enumerate(xyz):
        m.pose(v,obj[i],names,collisions=False)
        com.append(m.R@m.d.subtree_com[root]+m.t)
        feet.append(m.R@m.d.xpos[list(m.ankles.values())].mean(0)+m.t)
    com = np.array(com)
    feet = np.array(feet)
    lead = (com-feet)@f
    speed = np.gradient(gaussian_filter1d(com@f,.16/np.median(np.diff(t)),mode="nearest"),t)
    predicted = lead+speed*np.sqrt(np.maximum(.1,com[:,2])/9.81)
    # Directional extent of the actual sole colliders at the start.
    m.pose(xyz[0],obj[0],names)
    toe = []
    for ids in m.feet.values():
        points = np.concatenate([m.vertices(g) for g in ids])
        toe.append(float(np.max((points-feet[0])@f)))
    return f,lead,predicted,toe


def summarize(x,t,close):
    return dict(initial_mm=round(float(x[0])*1000,2),
                pregrasp_peak_mm=round(float(np.max(x[t<=close]))*1000,2),
                curve_5hz_mm=np.round(x[::6]*1000,2).tolist())


def stance_evidence(job,manifest,clip):
    """Use only earlier arm-only failures tied to this room and these files."""
    record=job/"results/report.json"
    doc=json.loads(record.read_text())
    bank=Path(doc["study"]["command_bank"]["path"])
    assert doc["complete"] and doc.get("initial_placement") and doc["manifest_sha256"]==manifest
    assert digest(bank)==doc["command_bank_sha256"]
    review=json.loads(bank.read_text())
    assert review["complete"] and review["manifest_sha256"]==manifest
    entry,=[r for r in review["clips"] if r["clip"]==clip]
    evidence=entry.get("placement_evidence",{}).get("arm_only")
    if not evidence:
        return {}
    for trial in sorted({v["job"] for v in evidence}):
        cases=[r for r in evidence if r["job"]==trial]
        path=job.parent/trial/"results/report.json"
        h=digest(path)
        raw=json.loads(path.read_text())
        assert raw["complete"] and raw["manifest_sha256"]==manifest
        assert raw["command_scope"].startswith("Arm commands only.")
        hashes={r["data_sha256"] for r in raw["cases"] if r["clip"]==clip}
        assert all(not r["passed"] and r["report"]==h and r["case"] in hashes for r in cases)
    return dict(arm_only=evidence,source_report_sha256=digest(record),source_bank_sha256=digest(bank))


def propose(picks,refs,c,records,manifest,blocks,limits,initial=None):
    clip = c["clip"]
    job,key = picks[clip]
    b, = [u for u in blocks if u["root"]==job and u["variant"]==key]
    ctrl, = [u for u in blocks if u["root"]==job and u["variant"]=="control"]
    doc,spec = source(b)
    assert not any(spec.get("initial_xy_m",{}).get(key,[]))
    assert not spec.get("starting_stance",{}).get(key)
    assert spec["support_ik"][key].get("virtual_turn_rad") is None
    m = RegisteredModel(refs,c)
    t,q,obj,names = m.load()
    assert names==b["names"]==ctrl["names"]
    ik = SupportIK(m,q,obj,names)
    legs = b["arms"][:,ik.cols].astype(float)
    assert leg_hash(legs)==spec["support_ik"][key]["leg_sha256"]
    prior = preshift(ik,legs)
    assert not prior[:4].any()
    clock = measured_grip(records,manifest,c,t,obj)
    assert clock==spec["timing"]
    first = clock["first_lift_frame"]
    close,lift = t[clock["closure_frame"]],t[first]
    held = key in spec["settle_time_s"]
    f,com,xcom,toe = project(m,t,q,obj,names,b["arms"],prior)
    links = [s+"_ankle_roll_link" for s in ("left","right")]
    actual = observe(b,doc,links,t[t<close])
    assert actual is not None
    feet = ik.feet@ik.model.R.T+ik.model.t
    drift = np.median((actual-feet[t<close])@f,axis=0)
    meta = dict(clip=clip,source=job,source_variant=key,stage=spec["stage"],timing=clock,
                active_hands=c["active_hands"],parameters={},support_ik={},settle_time_s={},
                source_case_hashes=[r["data_sha256"] for r,e in b["cases"]],
                bank_sha256=doc["command_bank_sha256"],forward=f.tolist(),
                toe_mm=np.round(np.array(toe)*1000,2).tolist(),
                drift_5hz_mm=np.round(drift[::6]*1000,2).tolist(),
                com=summarize(com,t,close),projected=summarize(xcom,t,close))
    waist = names.index("waist_pitch_joint")
    low,high = m.m.jnt_range[m.m.joint(names[waist]).id]
    lo = np.maximum(-.199,low-q[:,7+waist])
    hi = np.minimum(.199,high-q[:,7+waist])
    result = {}
    refit = False
    if initial is not None:
        proof=stance_evidence(initial,manifest,clip)
        meta.update(starting_stance={},placement_evidence=proof)
        refit=bool(proof)
    def save(label,v,body,proof,params):
        assert abs(body).max()<=.400001
        if label in meta.get("starting_stance",{}):
            assert not np.delete(body[:4],ik.cols,axis=1).any()
        else:
            assert not body[:4].any()
        assert (body[:,waist]>=lo-.0011).all() and (body[:,waist]<=hi+.0011).all()
        assert leg_hash(body[:,ik.cols])==proof["leg_sha256"]
        if v["variant"] in spec["settle_time_s"]:
            assert not body[first-1:,ik.cols].any()
            meta["settle_time_s"][label] = spec["settle_time_s"][v["variant"]]
        meta["support_ik"][label] = proof
        meta["parameters"][label] = params
        result[label] = (body,v["hands"])
    for tag,v in (("control",ctrl),("parent",b)):
        save(tag,v,v["arms"],spec["support_ik"][v["variant"]],None)
    # A margin measured in metres rather than a manually placed path. Fade
    # at three different rates to separate stance from grasp disturbance.
    for i,(target,velocity,until,dip,pitch) in enumerate((
            (.085,0.,-1.45,.10,0.),(.055,0.,-1.45,.10,0.),(.030,0.,-1.45,.10,0.),
            (.055,.8,-1.45,.10,0.),(.055,.8,-1.45,.22,-.10),(.03,.8,-1.45,.12,-.13),
            (.085,.6,-.42,.10,0.),(.055,.6,-.42,.10,0.),(.03,.6,-.42,.10,0.),
            (.055,.6,-.42,.22,-.10),(.030,.6,-.42,.10,.12),
            (.085,.5,2.,.08,0.),(.055,.5,2.,.08,0.),(.055,.5,2.,.08,.14))):
        onset = fade((t-.112)/.36)
        stop = min(lift-.065,close+until) if held else close+until
        end = fade((stop-t)/(.63 if until<0 else 1.22))
        cue = gaussian_filter1d(np.clip(com+velocity*(xcom-com)-target,0.,.116),6.4)
        curve = onset*end
        leg_weight=cue*curve
        if refit:
            # Match the first two samples for an unchanged root velocity.
            # The body cue decays into the original command without moving
            # either ankle, or writing positions after the normal reset.
            assert not prior[:4].any()
            leg_weight=cue*end
            leg_weight[0:2]=min(.093,float(leg_weight[0]))
        shift = -leg_weight[:,None]*(f+np.array([0.,0.,dip]))
        delta,proof = ik.solve(shift,reset_frames=0 if refit else 4,base_shift=prior)
        body = b["arms"].astype(float)
        body[:,ik.cols] = delta
        body[:,waist] = np.where(curve>0,
                 np.clip(body[:,waist]+pitch*curve,lo,hi),body[:,waist])
        actual_shift = prior+shift*proof["scale"]
        _,planned,speed,_ = project(m,t,q,obj,names,body,actual_shift)
        if refit:
            start=q[0].copy()
            start[:3]+=actual_shift[0]
            start[7:36]+=body[0]
            m.pose(start,obj[0],names)
            sole=[1000*v["min_z_m"] for v in m.feet_state().values()]
            assert np.array_equal(actual_shift[0],actual_shift[1])
            assert norm(actual_shift[0])<=.101 and -1.<=min(sole)<=max(sole)<=5.
            assert np.max(abs(np.diff(delta[:4],axis=0)))<.15
            meta["starting_stance"]["bias%02d"%i]=dict(
                translation_m=actual_shift[0].tolist(),fixed_feet=True,sole_mm=sole,
                initial_motion_delta_rad=delta[0].tolist(),early_speed_change_rad_s=
                    float(np.max(abs(np.diff(delta[:4],axis=0)))*30.))
        save("bias%02d"%i,b,body,proof,dict(target_m=target,velocity_fraction=velocity,
                  return_s=float(stop),dip=dip,pitch_rad=pitch,
                  peak_increment_mm=float(norm(shift*proof["scale"]).max()*1000),
                  com=summarize(planned,t,close),projected=summarize(speed,t,close)))
    print(meta["clip"],"peak_mm",meta["com"]["pregrasp_peak_mm"],
          "scales",[round(v["scale"],2) for k,v in meta["support_ik"].items() if k.startswith("bias")])
    return result,names,meta


def main(assets,records,output,history,pick,seed,initial=None):
    picks = {k:v for k,*v in pick}
    assert len(picks)==len(pick)==6
    def recipe(*args):
        return propose(picks,*args,initial=initial)
    run_proposals(assets,records,history,output,seed,recipe,__doc__,early_ramp=True)
    if initial is not None:
        from .placement_table import stance_table
        bank = json.loads((output/"bank.json").read_text())
        assert any(r["starting_stance"] for r in bank["clips"])
        stance_table(bank,output,len(bank["clips"][0]["variants"]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets","records","output"):
        p.add_argument(name,type=Path)
    p.add_argument("--history",nargs=2,action="append",required=True,type=Path)
    p.add_argument("--pick",nargs=3,action="append",required=True,metavar=("CLIP","JOB","VARIANT"))
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--initial",type=Path,help="Prior failed reach study with arm-only evidence. Otherwise preserve the reset.")
    main(**vars(p.parse_args()))
