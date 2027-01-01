"""Coordinate the last loaded reach, support transfer, and withdrawal.

Build *diagnostic* arm and drive proposals only. The independently reconstructed
object, room, stance, robot, solver and clock are fixed. Wrist fits follow the
measured kinematic path until arrival. Once the object is on the support,
smooth out backward grip excursions and let both hands retract. A selected
trial needs materialization, an ordinary native replay and paired visual review.
"""
import argparse
import copy
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy import sparse as sp
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from scipy.sparse.linalg import spsolve
from scipy.stats import qmc

from .prepare_load_relief import bound_delta
from .refit_contact_transition import arm, ends, fade, intervals
from .reference_diagnostics import RegisteredModel, digest


def pulse(t, start, top, off, end):
    assert start < top <= off < end
    return fade((t-start)/(top-start)) * fade((end-t)/(end-off))


def supported_targets(t, s, xyz, orient, width, height, lag, hold):
    # Filter on the wrist task, in the world frame. Smoothing *angles* alone
    # can separate two hands even with sub-mm endpoint agreement.
    sample = t - lag*pulse(t,s-.46,s-.05,s+.15,s+.72)
    hold_w = pulse(t,s-.19,s,s+.04,s+.17)
    j = int(np.argmin(abs(t-s)))
    ori = orient @ orient[j].transpose(0,2,1)
    rot = Rotation.from_matrix(ori.reshape(-1,3,3)).as_rotvec().reshape(xyz.shape)
    def transfer(values):
        y = gaussian_filter1d(values, width*30, axis=0, mode="nearest")
        y = np.stack([np.interp(sample,t,v) for v in y.reshape(len(t),-1).T],1).reshape(y.shape)
        y += ((hold*hold_w)[:,None,None]) * (values[j]-y)
        return y
    xyz2 = transfer(xyz)
    xyz2[:,:,2] += height*pulse(t,s-.46,s-.15,s+.04,s+.52)[:,None]
    rot2 = transfer(rot)
    orient2 = Rotation.from_rotvec(rot2.reshape(-1,3)).as_matrix().reshape(orient.shape) @ orient[j]
    return xyz2, orient2


class Transfer:
    def __init__(self, model, t, Q, O, names, s, departure=None, waist=False):
        self.model, self.names, self.s = model, names, s
        self.departure = departure
        begin, end = (-.83,1.12) if not departure else (departure["begin_s"]-.08,departure["finish_s"]+.08)
        self.index = np.flatnonzero((t >= s+begin) & (t <= s+end))
        self.t, self.Q, self.O = t[self.index], Q[self.index], O[self.index]
        self.active = model.clip["active_hands"]
        self.pos,self.R = ends(model,self.Q,self.O,names,self.active)
        self.cols = np.array([j for j,x in enumerate(names[:29]) if arm(x) or (waist and x.startswith("waist_"))])
        self.waist = np.array([names[j].startswith("waist_") for j in self.cols])
        self.dofs = np.array([model.m.jnt_dofadr[model.m.joint(names[j]).id] for j in self.cols])
        self.bounds = np.array([model.m.joint(names[j]).range for j in self.cols])
        self.ids = [model.m.body(h+"_wrist_yaw_link").id for h in self.active]
        self.blend = pulse(self.t,s-.76,s-.46,s+.68,s+1.)
        if departure:
            self.blend = pulse(self.t-s,departure["begin_s"],departure["full_s"],
                               departure["leave_s"],departure["finish_s"])
        self.diffs = intervals(len(self.t), len(self.cols))

    def path(self, width_s, height_m, lag_s, hold, reg=1., corridor=None, targets=None,
             smooth_edit_only=False):
        m, d = self.model.m,self.model.d
        if targets is None:
            p,rot = supported_targets(self.t,self.s,self.pos,self.R,width_s,height_m,lag_s,hold)
        else:
            p,rot = (np.array(x, copy=True) for x in targets)
            assert p.shape == self.pos.shape and rot.shape == self.R.shape
        if corridor is not None:
            offset = corridor(self.t-self.s,self.pos,self.R)
            assert offset.shape == self.pos.shape
            p += offset
        p = self.pos + self.blend[:,None,None]*(p-self.pos)
        base = self.Q[:,7+self.cols]
        current = base.copy()
        d1,d2,d3 = self.diffs
        # One sparse pose/time problem. Units are metres of endpoint
        # displacement, with orientation scaled by the lever to the digits.
        smooth = sp.vstack([.013*d1, .068*d2, .047*d3],format="csr") * reg
        # Fade the correction, not the parent trajectory, at either boundary.
        weights = np.repeat(.005 + .12*(1.-self.blend)**3,len(self.cols))
        weights.reshape(base.shape)[:,self.waist] *= 2.5
        prior = sp.diags(weights)
        regmat = prior.T@prior + smooth.T@smooth
        for step in range(6):
            block, rhs = [], []
            for i in range(len(self.Q)):
                q = self.Q[i].copy()
                q[7+self.cols] = current[i]
                self.model.pose(q,self.O[i],self.names,collisions=False)
                jac = np.zeros((2,len(self.ids),3,m.nv))
                for k,b in enumerate(self.ids):
                    mj.mj_jacBody(m,d,jac[0,k],jac[1,k],b)
                J = self.model.R @ jac[:,:,:,self.dofs]
                cur = d.xpos[self.ids] @ self.model.R.T + self.model.t
                ori = self.model.R @ d.xmat[self.ids].reshape(-1,3,3)
                rv = Rotation.from_matrix(rot[i] @ ori.transpose(0,2,1)).as_rotvec()
                block.append(np.vstack([J[0].reshape(-1,len(self.cols)),.17*J[1].reshape(-1,len(self.cols))]))
                rhs.append(np.r_[(p[i]-cur).ravel(),.17*rv.ravel()])
            J = sp.block_diag(block,format="csr")
            item = current-base if smooth_edit_only else current
            gradient = J.T@np.concatenate(rhs)-smooth.T@(smooth@item.ravel())-weights**2*(current-base).ravel()
            H = J.T@J + regmat + sp.eye(base.size)*(.009 if step<2 else .003)**2
            # Resolve again with outward increments at active bounds locked.
            dx = spsolve(H.tocsc(),gradient).reshape(current.shape)
            for _ in range(2):
                lock = (((current<=self.bounds[:,0]+1.e-6)&(dx<0))|
                        ((current>=self.bounds[:,1]-1.e-6)&(dx>0)))
                if not lock.any():
                    break
                dx = spsolve((H+sp.diags(lock.ravel()*1.e4)).tocsc(),gradient).reshape(current.shape)
            proposed = current + np.clip(dx,-.11,.11) - base
            delta = np.clip(proposed,-.38,.38)*self.blend[:,None]
            delta[:,self.waist] = np.clip(delta[:,self.waist],-.15,.15)
            current = base + bound_delta(base,delta,*self.bounds.T)
        return current - base


def retime(t, motor, s, shift):
    clock = t + shift*pulse(t,s-.56,s-.12,s+.34,s+.87)
    assert np.min(np.diff(clock))>0.
    if shift == 0.:
        return motor.copy()
    return np.stack([np.interp(clock,t,x) for x in motor.T],1)


def export(folder, bundle, manifest, clip, t, names, body, fingers, recipes, waist_evidence=None):
    folder.mkdir(parents=True,exist_ok=False)
    ck = manifest["clips"].index(clip)
    matrix = folder/"proposals.npz"
    np.savez(matrix, body=body, time=t, joint_names=names[:29])
    data = dict(clip=clip["clip"],path=str(matrix.resolve()),sha256=digest(matrix),
                reference_sha256=clip["reference_sha256"],designs=recipes)
    if waist_evidence:
        data["waist_evidence"] = waist_evidence
    trial = copy.deepcopy(bundle)
    trial.pop("full_pickup_validation",None)
    trial["physics_validated"] = False
    profiles=[]
    for i,values in enumerate(fingers):
        profile=dict(parameters=[0.]*8,label=f"transfer_{i}")
        if values is not None:
            path=folder/f"finger{i}.npz"
            np.savez(path,time=t,finger_joint_positions=values,finger_joint_names=np.array(names[29:]))
            spec=dict(path=str(path.resolve()),sha256=digest(path),label=profile["label"])
            profile.update(finger_reference_variants={clip["clip"]:spec})
        profiles.append(profile)
    trial["pickup_probe"]=dict(record_env_ids=list(range(ck,6*len(profiles),6)),
                              arm_reference_banks=[data],profiles=profiles)
    (folder/"bundle.json").write_text(json.dumps(trial,indent=2))
    return dict(path=str(folder.resolve()),sha256=digest(folder/"bundle.json"),designs=recipes)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--clip",required=True)
    p.add_argument("--prefix-bank",type=Path)
    args=p.parse_args()
    b=json.loads(args.assets.read_text())
    refs=Path(b["reference_dir"])
    mf=json.loads((refs/"manifest.json").read_text())
    c,=[v for v in mf["clips"] if v["clip"]==args.clip]
    model=RegisteredModel(refs,c)
    t,Q,O,names=model.load()
    with np.load(refs/c["reference"]) as z:motor=z["finger_joint_positions"].copy()
    s=c["contact_release_evidence"]["finger_opening_interval_frames"][0]/30
    opt=Transfer(model,t,Q,O,names,s)
    # All prototypes share the original scene context and approach. In a
    # previous-contact run use only the selected prefix corrections, fading
    # before the independent support transfer. All channels are immutable
    # outside their respective windows.
    q=Q[:,7:36]
    prefixes=[q]
    if args.prefix_bank:
        prefix=json.loads(args.prefix_bank.read_text())
        prefixes=[]
        for source in prefix["prefixes"]:
            spec=json.loads(Path(source["bundle"]).expanduser().read_text())["pickup_probe"]["arm_reference_banks"][0]
            assert spec["reference_sha256"]==c["reference_sha256"] and digest(spec["path"])==spec["sha256"]
            with np.load(spec["path"]) as z:pre=z["body"][source["slot"]]
            cutoff=fade((source["end_s"]-t)/.30)[:,None]
            prefixes.append(np.where(cutoff==1.,pre,q+(pre-q)*cutoff))
    args.output.mkdir(parents=True,exist_ok=False)
    report=dict(complete=False,source_assets=str(args.assets.resolve()),source_sha256=digest(args.assets),
        adjustment_source_sha256=digest(args.prefix_bank) if args.prefix_bank else None,
        clip=c["clip"],opening_s=s,method=__doc__,batches=[],fits=[])
    paths=[]
    for params in [(.065,.0,0.,0.,.43),(.10,.0,0.,0.,.38),
                   (.12,.0,0.,.65,.6),(.05,.0,.08,.32,.5),
                   (.068,.009,0.,0.,.43),(.095,.009,0.,.42,.55),
                   (.13,.012,0.,.6,.42),(.08,.005,.065,.35,.27)]:
        delta=opt.path(*params)
        fit=dict(width_s=params[0],height_m=params[1],lag_s=params[2],hold=params[3],regularization=params[4],
                 maximum_step_rad=float(np.max(abs(np.diff(delta+q[opt.index][:,opt.cols],axis=0)))),
                 peak_edit_rad=float(abs(delta).max()))
        paths.append(delta)
        report["fits"].append(fit)
        print("TRANSFER",fit,flush=True)
    for batch in range(2):
        recipes=[];body=[];fingers=[]
        for k,x in enumerate(qmc.Sobol(4,scramble=True,seed=803+batch).random_base2(5)):
            which=k%len(prefixes)
            a=k%len(paths)
            w=[.4,.68,.86,1.][k//8] if batch==0 else 1.
            bidx=a if batch==0 else int(x[0]*len(paths))
            p=0. if batch==0 else float(x[1])
            dx=w*((1-p)*paths[a]+p*paths[bidx])
            shift=0. if batch==0 else float(x[2]*.18-.055)
            path=prefixes[which].copy()
            path[np.ix_(opt.index,opt.cols)] += dx
            assert abs(path-q).max()<.39
            assert abs(np.diff(path,axis=0)).max()<.2401
            body.append(path)
            fingers.append(retime(t,motor,s,shift) if shift else None)
            recipes.append(dict(first=a,second=bidx,interpolate=p,weight=w,finger_advance_s=shift,prefix=which))
        result=export(args.output/f"group{batch}",b,mf,c,t,names,np.array(body),fingers,recipes)
        report["batches"].append(result)
    report["complete"]=True
    (args.output/"report.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
