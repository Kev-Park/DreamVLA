"""Build grasp exit proposals guided by observed support and hand clearance.

Keep the saved approach exactly unless a separately attributed approach bank
is provided. Fit a smooth wrist route over the object during withdrawal, with
bounded compensation for contact compression and the demonstrated displacement
of the supported object. Explore local timing/routing without editing physics.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc
from .prepare_load_transfer import Transfer, pulse, retime, export
from .prepare_load_relief import bound_delta
from .reference_diagnostics import RegisteredModel,digest
from .refit_contact_transition import fade, ends


def exit_offset(times, spec, shift, travel, unload):
    first,top,off,end = spec["clearance_interval_s"]
    h = pulse(times,first,top,off,end) * spec["clearance_m"]
    # Keep the hands above the surface until after the swept fingers clear
    # the rim, even if the endpoint is clear in both compared samples.
    d = pulse(times,-.78,-.18,.28,.91)[:,None] * (shift*travel)
    d[:,2] += unload*pulse(times,-.62,-.23,.055,.45) + h
    return d


def read_profile(p):
    return json.loads(Path(p).expanduser().read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","spec","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    spec=read_profile(a.spec)
    b=read_profile(a.assets)
    refs=Path(b["reference_dir"])
    mf=read_profile(refs/"manifest.json")
    c,=[v for v in mf["clips"] if v["clip"]==spec["clip"]]
    model=RegisteredModel(refs,c)
    t,Q,O,names=model.load()
    with np.load(refs/c["reference"]) as z:motor=z["finger_joint_positions"].copy()
    begin=c["contact_release_evidence"]["finger_opening_interval_frames"][0]
    s=begin/30
    shift=O[-1,:3]-O[begin,:3]
    shift[2]=0.
    shift*=min(1.,.042/max(1.e-6,np.linalg.norm(shift)))
    opt=Transfer(model,t,Q,O,names,s,dict(begin_s=-.94,full_s=-.71,leave_s=spec["clearance_interval_s"][2]+.18,
             finish_s=spec["clearance_interval_s"][3]+.12))
    q=Q[:,7:36]
    prefixes=[q]
    if spec.get("prefixes"):
        prefixes=[]
        for source in spec["prefixes"]:
            bank=read_profile(source["bundle"])["pickup_probe"]["arm_reference_banks"][0]
            assert bank["reference_sha256"]==c["reference_sha256"] and digest(bank["path"])==bank["sha256"]
            with np.load(bank["path"]) as z:pre=z["body"][source["slot"]]
            cutoff=fade((source["end_s"]-t)/.30)[:,None]
            prefixes.append(np.where(cutoff==1.,pre,q+(pre-q)*cutoff))
    a.output.mkdir(parents=True,exist_ok=False)
    report=dict(complete=False,source_assets=str(a.assets.resolve()),source_sha256=digest(a.assets),spec=spec,
        spec_sha256=digest(a.spec),clip=c["clip"],opening_s=s,method=__doc__,batches=[],fits=[])
    # The first set focuses on release while the second advances or delays the
    # descent relative to digit opening, preserving the original video clock.
    paths=[]
    for width,lag,hold,reg,height,travel in [
        (.067,.000,0.,.42,.013,.0),(.068,.000,.0,.50,.020,.18),
        (.060,.008,.5,.35,.012,.24),(.09,.018,.35,.55,.016,.35),
        (.116,.0,.55,.39,.014,.48),(.055,.034,.0,.46,.008,.40),
        (.130,.014,.4,.58,.016,.12),(.100,.035,.15,.35,.018,.0),
        (.065,-.028,.50,.41,.022,.32),(.085,-.065,.0,.35,.026,.04),
        (.130,-.050,.3,.46,.016,.18),(.054,-.038,.15,.74,.020,.42)]:
        def corridor(u,xyz,rot):
            return np.broadcast_to(exit_offset(u,spec,shift,travel,height)[:,None,:],xyz.shape)
        dx=opt.path(width,0.,lag,hold,reg,corridor)
        proposed=Q[opt.index].copy()
        proposed[:,7+opt.cols]+=dx
        wp,_=ends(model,proposed,opt.O,names,opt.active)
        fit=dict(width_s=width,height_m=height,lag_s=lag,hold=hold,regularization=reg,travel=travel,
             max_step_rad=float(abs(np.diff(proposed[:,7+opt.cols],axis=0)).max()),
             peak_edit_rad=float(abs(dx).max()),max_z_shift=(wp[:,:,2]-opt.pos[:,:,2]).max(0).tolist())
        paths.append(dx)
        report["fits"].append(fit)
        print("CORRIDOR",fit,flush=True)
    limits=np.array([model.m.joint(n).range for n in names[:29]])
    for group in range(2):
        recipes=[];body=[];fingers=[]
        for k,x in enumerate(qmc.Sobol(6,scramble=True,seed=251+group).random_base2(5)):
            which=int(x[5]*len(prefixes))
            aidx=int(x[0]*len(paths));bidx=int(x[1]*len(paths))
            w=float(x[2])
            # A small family of monotone curves, including unmoved drive timing.
            advance=0. if group==0 and k%2==0 else float((x[3]-.25)*.105)
            dx=(1-w)*paths[aidx]+w*paths[bidx]
            path=prefixes[which].copy()
            path[np.ix_(opt.index,opt.cols)] += dx
            path=q + bound_delta(q,path-q,*limits.T)
            assert abs(path-q).max()<.39
            assert abs(np.diff(path,axis=0)).max()<.2401
            body.append(path)
            fingers.append(retime(t,motor,s,advance) if advance else None)
            recipes.append(dict(first=aidx,second=bidx,interpolate=w,finger_advance_s=advance,prefix=which))
        result=export(a.output/f"group{group}",b,mf,c,t,names,np.array(body),fingers,recipes)
        report["batches"].append(result)
    report["complete"]=True
    (a.output/"report.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
