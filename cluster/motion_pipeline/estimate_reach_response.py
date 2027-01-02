"""Offline command identification for the paired free-body trials.

A modest ATLAS-inspired feed-forward test rather than online model-based RL.
The motion target and physical reference do not move. Observe actual frozen
tracking in the approach, express errors in a calibrated arm frame, fit a
smooth bounded joint command, then let the actual G1 encoder process it.
No post-impact object position is used to chase a displaced target.
"""
from pathlib import Path
import argparse,json
import numpy as np
import mujoco as mj
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator
from .reference_diagnostics import RegisteredModel,digest
from .contact_score import body, load_episode
from .ssik_arms import chain, local_pose

# pre-registered arms for the first paired study
METHODS=["control","local","position","wrist_half","wrist","patch","patch_ssik","patch_early"]


def fade(x):
    y=np.clip(x,0.,1.)
    return y*y*(3.-2.*y)


def arm_trajectory(model,side,names,q,obj):
    axes=[]
    links=[side+"_wrist_yaw_link",side+"_shoulder_pitch_link","torso_link"]
    for qi,oi in zip(q,obj):
        model.pose(qi,oi,names,collisions=False)
        (w,R),(s,_),(torso,T)=[body(model,n) for n in links]
        axes.append((w,R,s,T))
    return tuple(np.array(a) for a in zip(*axes))


def bound(delta,low,high,t,window):
    # Bound offset vectors without increasing the feasible body range.
    delta=gaussian_filter1d(delta,2.5,axis=0,mode="nearest")
    delta=delta/np.maximum(1.,np.abs(delta).max(axis=1,keepdims=True)/.37)
    delta*=window[:,None]
    delta=np.clip(delta,np.maximum(low,-.375),np.minimum(high,.375))
    delta[t<=1.]=0.
    return delta


def fit_motion(model,c,rows,gain_scale=1.):
    t,q,obj,names=model.load()
    onset,release=(t[k] for k in c["contact_interval"])
    cap=fade((t-max(1.,onset-1.55))/1.)*fade((release+1.25-t)/.85) if release<t[-1]-.2 else fade((t-max(1.,onset-1.55))/1.)
    deltas=np.zeros((len(METHODS),len(t),29))
    diagnostics={}
    for side in c["active_hands"]:
        arm,cols,limits=chain(model,side,names)
        jids=[model.m.joint(names[k-7]).id for k in cols]
        dofs=model.m.jnt_dofadr[jids]
        wrist=model.m.body(side+"_wrist_yaw_link").id
        # Fit a rigid virtual patch to the measured hand-object geometry:
        # wrist offset to the center of the commanded contact surface.
        w,R,s,T=arm_trajectory(model,side,names,q,obj)
        d=[]
        for z in rows:
            times=z["time"]
            if times[-1]<onset-.04:continue
            ix=np.searchsorted(times,t).clip(0,len(times)-1)
            order=[z["joint_names"].tolist().index(n)+7 for n in names]
            Y=np.c_[z["qpos"][ix,:7],z["qpos"][ix][:,order]]
            W,B,S,U=arm_trajectory(model,side,names,Y,z["object_pose_wxyz"][ix])
            # Track only the approach and immediate hold. Later pickup failure
            # must not drag the next target toward the ground.
            k=int(np.searchsorted(t,min(release,onset+.45,times[-1]-.03)))
            k=min(k,len(t)-1)
            e=w-W
            relative=(w-s)-np.einsum("tij,tjk,tk->ti",T,U.transpose(0,2,1),W-S)
            rot=Rotation.from_matrix(R@B.transpose(0,2,1)).as_rotvec()
            e=np.c_[e,relative,rot]
            e[k+1:]=np.median(e[max(0,k-6):k+1],axis=0)
            d.append(e)
        if not d:
            diagnostics[side]=dict(reason="No calibration trial reached approach",n=0)
            continue
        de=gaussian_filter1d(np.median(d,axis=0),3.,axis=0)
        J=np.zeros((len(t),6,7))
        for i in np.flatnonzero(cap>0):
            model.pose(q[i],obj[i],names,collisions=False)
            P,A=np.zeros((2,3,model.m.nv))
            mj.mj_jacBody(model.m,model.d,P,A,wrist)
            J[i]=np.vstack([model.R@P[:,dofs],model.R@A[:,dofs]])
        origin=q[:,cols]
        lo=limits[:,0]-origin
        hi=limits[:,1]-origin
        info=dict(n=len(d),mean_wrist_bias_m=de[c["contact_interval"][0],:3].tolist(),
                  median_precontact_angle_rad=float(np.linalg.norm(de[c["contact_interval"][0],6:])),anchors=[])
        for method in METHODS[1:]:
            local=method=="local"
            gain={"local":.75,"position":.7,"wrist_half":.45,"wrist":.9}.get(method,.85)*gain_scale
            b=de[:,3:6] if local else de[:,:3]
            angular=de[:,6:]
            weight=.035 if method=="position" else (.145 if method.startswith("patch") else .095)
            if method=="position":angular=angular*0.
            target=np.c_[b,angular*weight]*gain
            A=J.copy()
            A[:,3:]*=weight
            if method.startswith("patch"):
                # Error at the virtual grasp center, including wrist rotation.
                # Bound the lever to the scale of the hand.
                pivot=obj[:,:3]-w
                pivot=pivot/np.maximum(1.,np.linalg.norm(pivot,axis=1,keepdims=True)/.11)
                A[:,:3]+=np.cross(J[:,3:].transpose(0,2,1),pivot[:,None,:]).transpose(0,2,1)
                target[:,:3]+=np.cross(angular,pivot)*gain
            # Regularized least-squares with a joint mobility penalty near a limit.
            M=np.swapaxes(A,1,2)
            hess=M@A+np.eye(7)[None,:,:]*.07**2
            rhs=(M@target[:,:,None])
            delta=np.linalg.solve(hess,rhs)[:,:,0]
            delta=bound(delta,lo,hi,t,cap)
            if method=="patch_early":
                delta=bound(np.roll(delta,-3,axis=0),lo,hi,t,cap)
                delta[-3:]=delta[-4]
            if method=="patch_ssik":
                # Enumerate alternative elbows at sparse waypoints for the
                # same corrected wrist goal. Keep the local numerical fallback.
                anchors=sorted(set([max(31,c["contact_interval"][0]-20),c["contact_interval"][0],
                                    min(len(t)-1,c["contact_interval"][0]+10)]))
                offsets=[]
                for k in anchors:
                    x=origin[k]+delta[k]
                    goal=arm.fk(x)
                    options=[]
                    for sol in arm.solve(goal,q_seed=origin[k],respect_limits=True):
                        y=sol.q
                        if np.max(abs(y-origin[k]))>.38 or np.max(abs(arm.fk(y)-goal))>1.e-5:continue
                        cand=q[k].copy()
                        cand[cols]=y
                        model.pose(cand,obj[k],names)
                        hits=[a for a in model.collisions() if any(n.startswith(side+"_") and
                            any(tag in n for tag in ["hand","wrist","elbow","shoulder"]) for n in a["bodies"])]
                        # Score elbow/forearm interactions. This is an encoder
                        # command, so validate actual contacts in the live rollout.
                        bad=sum(h["depth_m"] for h in hits if h["category"]!="object_robot")
                        options.append((np.linalg.norm(y-origin[k])+bad*100,y-x))
                    change=min(options,key=lambda a:a[0])[1] if options else np.zeros(7)
                    offsets.append(change)
                    info["anchors"].append(dict(frame=k,choices=len(options),max_change_rad=float(np.max(abs(change)))))
                if any(np.linalg.norm(x)>1.e-6 for x in offsets):
                    delta=bound(delta+PchipInterpolator([0,*anchors,len(t)-1],
                              np.array([np.zeros(7),*offsets,np.zeros(7)]))(np.arange(len(t))),lo,hi,t,cap)
            delta=np.clip(delta,lo,hi)
            delta[t<=1.]=0.
            deltas[METHODS.index(method)][:,cols-7]=delta
        diagnostics[side]=info
    return deltas,names[:29],diagnostics

def build(results,output):
    evidence=results/"report.json"
    doc=json.loads(evidence.read_text())
    assert doc["complete"] and doc["protocol"]=="six_contact_trials_v1"
    refs=Path(doc["reference_dir"])
    assert digest(refs/"manifest.json")==doc["manifest_sha256"]
    output.mkdir(parents=True,exist_ok=False)
    report=dict(method="bounded pre-encoder feedforward response v1",manifest_sha256=doc["manifest_sha256"],
                fit_source=str(evidence),fit_source_sha256=digest(evidence),clips=[],complete=False)
    for i,c in enumerate(json.loads((refs/"manifest.json").read_text())["clips"]):
        rows=[load_episode(results,v) for v in doc["cases"] if v["clip"]==c["clip"]
              and v["checkpoint"]=="4999" and v["variant"]=="control"]
        assert rows
        model=RegisteredModel(refs,c)
        commands,names,diag=fit_motion(model,c,rows)
        assert np.max(abs(commands))<.4 and np.isfinite(commands).all()
        order=np.roll(np.arange(len(METHODS)),i)
        order=np.r_[order,order[::-1]]
        path=output/(c["clip"]+".npz")
        np.savez(path,names=np.array(names),delta=commands[order])
        report["clips"].append(dict(clip=c["clip"],file=path.name,sha256=digest(path),variants=[METHODS[k] for k in order],
                       calibration=diag,command_max_rad={name:float(abs(z).max()) for name,z in zip(METHODS,commands)},
                       delta_speed_rad_s={name:float(abs(np.diff(z,axis=0)).max()*30) for name,z in zip(METHODS,commands)}))
        print(c["clip"],{s:len(diag[s].get("anchors",[])) for s in diag},flush=True)
    report["complete"]=True
    path=output/"bank.json"
    path.write_text(json.dumps(report,indent=2,allow_nan=False))
    spec=dict(checkpoints=["4999"],copies=len(order),command_bank=dict(path=str(path),sha256=digest(path)))
    (output/"study.json").write_text(json.dumps(spec))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    build(a.results,a.output)
