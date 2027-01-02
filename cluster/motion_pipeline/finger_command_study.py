"""Cross arm placement with motor-reference compensation on the frozen tracker.

Plan bounded changes of the existing arm and digit command trajectories from
completed free-body replays. The desired physical hand positions stay fixed.
Index/thumb corrections have mirrored signs on the two hands. Use native limits
from the original pickup witness. No object change, action replacement,
closed-loop use of privileged contact sensors, or retuning of learned weights.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .paired_refinement import fade,load,arm_features
from .contact_score import load_episode
from .reference_diagnostics import RegisteredModel,digest
from .grip_clock import measured_grip


def fingers(signals,t,active,names):
    out=np.zeros((len(t),14))
    for k,n in enumerate(names):
        side,_,digit,part,_=n.split("_")
        assert side in ["left","right"] and digit in ["thumb","index","middle"]
        if side not in active or (digit=="thumb" and part=="0"):continue
        col=3*(side=="right")+["thumb","index","middle"].index(digit)
        direction=(1 if side=="left" else -1)*(1 if digit=="thumb" else -1)
        out[:,k]=signals[:,col]*direction
    return out


def inverse_step(m,c,t,q,obj,names,onset):
    # If measured motion strikes before acquisition, reserve an extra
    # hand-length fraction along the calibrated pre-grasp direction.
    mask=(t>1.)&(t<onset+.35)
    ix=np.flatnonzero(mask)
    clock=t[ix]
    use=lambda n:any(n.startswith(s+"_") for s in c["active_hands"]) and any(
                           k in n for k in ("elbow","shoulder","wrist"))
    cols=np.array([7+i for i,n in enumerate(names[:29]) if use(n)])
    ids=[m.m.joint(names[k-7]).id for k in cols]
    dofs=m.m.jnt_dofadr[ids]
    want,J=arm_features(m,c,names,q[ix],obj[ix],dofs,True)
    z=want[:,:,:3]-obj[ix,None,:3]
    r=np.linalg.norm(z,axis=2)
    # The approach ray is more reliable just outside the object than inside the grasp.
    cutoff=int(np.searchsorted(clock,onset-.85))
    lo=max(0,cutoff-14)
    away=np.median(z[lo:cutoff,:,:],axis=0)
    away/=np.maximum(.045,np.linalg.norm(away,axis=1,keepdims=True))
    a=fade((.36-r)/.23)*fade((clock-1.)/.55)[:,None]*fade((onset-.15-clock)/.95)[:,None]
    command=np.zeros((len(clock),len(c["active_hands"]),6))
    command[:,:,:3]=away[None,:,:]*a[:,:,None]*.105
    weights=np.tile([1.,1.,1.,.16,.16,.16],len(c["active_hands"]))
    B=J*weights[None,:,None]
    JT=B.transpose(0,2,1)
    b=command.reshape(len(clock),-1)
    dx=np.linalg.solve(JT@B+np.eye(len(cols))*.065**2,JT@b[:,:,None])[:,:,0]
    dx=gaussian_filter1d(dx,4.,axis=0,mode="nearest")
    full=np.zeros((len(t),29))
    full[np.ix_(ix,cols-7)]=dx
    return full


def plan(parent,c,baseline,metadata,limits,records):
    folder,audit,doc,refs,prior,path=parent
    m=RegisteredModel(refs,c)
    t,q,obj,names=m.load()
    timing=measured_grip(records,doc["manifest_sha256"],c,t,obj)
    start=t[timing["closure_frame"]]
    with np.load(records/(c["clip"]+".npz")) as contact:
        finish=t[np.flatnonzero(contact["carry"])[-1]]
    with np.load(refs/c["reference"]) as r:
        motor=r["finger_joint_positions"]
        assert list(r["finger_joint_names"])==names[29:]==limits["names"]
    spec,=[s for s in prior["clips"] if s["clip"]==c["clip"]]
    assert digest(path.parent/spec["file"])==spec["sha256"]
    with np.load(path.parent/spec["file"]) as z:
        d=z["delta"]
        arm=d[spec["variants"].index("feedback")]
    recordings=[]
    for case in metadata["cases"]:
        if case["clip"]!=c["clip"] or case["checkpoint"]!="4999" or case["variant"]!="control":continue
        z=load_episode(baseline,case)
        actions=z["actions"]
        assert actions.shape[1]==70
        ticks=np.arange(len(actions))*metadata["control_dt"]
        if ticks[-1]<start+.12:continue
        u=.25*np.tanh(actions[:,-6:])
        recordings.append(np.array([np.interp(t,ticks,x) for x in u.T]).T)
    assert len(recordings)>1
    prior_median=np.median(recordings,axis=0)
    med=gaussian_filter1d(prior_median,1.7,axis=0,mode="nearest")
    shoulder=np.median(med[(t>=start-.1)&(t<=start+.3)],axis=0)
    hold=fade((t-max(1.,start-1.15))/.63)
    if finish<t[-1]-.7:
        hold*=fade((finish+.42-t)/.52)
    offset=-fingers(med,t,c["active_hands"],names[29:])*hold[:,None]
    def shifted(lag):
        target=np.stack([np.interp(t+lag,t,x) for x in motor.T],axis=1)
        return offset+(target-motor)*hold[:,None]
    drives={"none":np.zeros_like(motor),"comp":offset,"lead":shifted(.08),"lag":shifted(-.08)}
    for k in drives:
        if k=="none":continue
        change=np.clip(drives[k],-.395,.395)
        drives[k]=np.clip(motor+change,limits["lower"],limits["upper"])-motor
        for j,name in enumerate(names[29:]):
            if name.split("_")[0] not in c["active_hands"]:
                drives[k][:,j]=0.
        drives[k][hold<=0]=0.
    safety=inverse_step(m,c,t,q,obj,names,start)
    forward=np.array([m.m.joint(s).range for s in names[:29]])
    lo,hi=forward[:,0]-q[:,7:36],forward[:,1]-q[:,7:36]
    # Corrective dose and direction are the only changes in this arm bank.
    def safe(v):
        x=np.clip(np.clip(v,-.394,.394),lo,hi)
        x[v==0]=0.
        x[t<=1]=0.
        return x
    arms={"base":np.zeros_like(arm),"fit":arm,"reserve":safe(arm+safety),
          "reserve_only":safe(safety)}
    raw={}
    for a,x in arms.items():
        for b,y in drives.items():
            label="control" if (a,b)==("base","none") else a+"_"+b
            assert np.max(abs(y))<=.401 and np.isfinite(x).all() and np.isfinite(y).all()
            raw[label]=x,y
    diag=dict(timing=timing,closure_s=float(start),active_hands=c["active_hands"],
        estimated_actor_closure_rad=shoulder.tolist(),calibration_slots=len(recordings),
        peak_drive_delta_rad={k:float(abs(x).max()) for k,x in drives.items()},
        peak_arm_delta_rad={k:float(abs(x).max()) for k,x in arms.items()})
    return raw,names,diag

def build(bundle,records,prior_run,baseline,output,seed):
    parent=load(prior_run)
    root=parent[3]
    material=json.loads(bundle.read_text())
    assert Path(material["reference_dir"]).resolve()==root.resolve()
    p=Path(material["full_pickup_validation"]["path"])
    assert digest(p)==material["full_pickup_validation"]["sha256"]
    proof=json.loads(p.read_text())
    meta=json.loads((baseline/"report.json").read_text())
    assert meta["complete"] and meta["checkpoints"]["4999"]==parent[2]["checkpoints"]["4999"]
    assert meta["manifest_sha256"]==parent[2]["manifest_sha256"]
    output.mkdir(exist_ok=False,parents=True)
    rng=np.random.default_rng(seed)
    doc=dict(complete=False,method=__doc__,seed=seed,clips=[],manifest_sha256=meta["manifest_sha256"],
        calibration=dict(baseline=str(baseline),baseline_sha256=digest(baseline/"report.json"),
          fit=str(parent[5]),fit_sha256=digest(parent[5]),limits_proof_sha256=digest(p)))
    for c in json.loads((root/"manifest.json").read_text())["clips"]:
        item,=[s for s in proof["clips"] if s["clip"]==c["clip"]]
        path=Path(item["probe_report"]["path"])
        assert digest(path)==item["probe_report"]["sha256"]
        limits=json.loads(path.read_text())["finger_target_limits_rad"]
        bank,names,info=plan(parent,c,baseline,meta,limits,records)
        keys=list(bank)
        p=rng.permutation(len(keys))
        order=[keys[i] for i in np.r_[p,p[::-1]]]
        dst=output/(c["clip"]+".npz")
        np.savez(dst,names=np.array(names[:29]),finger_names=np.array(names[29:]),
                 delta=np.stack([bank[k][0] for k in order]),motor=np.stack([bank[k][1] for k in order]))
        doc["clips"].append(dict(clip=c["clip"],variants=order,file=dst.name,sha256=digest(dst),**info))
        print(c["clip"],info["peak_drive_delta_rad"],flush=True)
    doc["complete"]=True
    path=output/"bank.json"
    path.write_text(json.dumps(doc,indent=2,allow_nan=False))
    (output/"study.json").write_text(json.dumps(dict(copies=len(order),checkpoints=["4999"],
                                 command_bank=dict(path=str(path),sha256=digest(path)))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("assets","records","prior","baseline","output"):
        p.add_argument(key,type=Path)
    p.add_argument("--seed",type=int,default=2035)
    a=p.parse_args()
    build(a.assets,a.records,a.prior,a.baseline,a.output,a.seed)
