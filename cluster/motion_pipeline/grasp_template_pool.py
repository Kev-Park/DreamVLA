"""Generate object-relative DreamControl preshapes for native validation.

Reuses the existing hand-shape fitter, with native joint-frame calibration.
Templates are hypotheses, not accepted grasps or executable trajectories.
"""
import argparse,json,subprocess
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from .grasp import Grip,turn
from .reference_diagnostics import RegisteredModel,digest
from .native_hand_bounds import planning_bounds
from .contact_normals import contacts,opposition


def refine_opposed_shape(g,basis,location,center,fingers):
    """Refine actual nearest-pad normals, rather than contact distance alone.

    The isolated wrist stays fixed while the object is transformed into its
    proposed relative frame, as in Grip.shape. Full native loading remains the
    acceptance test; an opposing-normal fit is only a grip hypothesis.
    """
    m,d=g.m,g.d;g.s.pose(g.s.parent,g.start,0)
    W=d.xpos[g.wrist].copy();U=d.xmat[g.wrist].reshape(3,3).copy();V=U@basis.T
    from scipy.spatial.transform import Rotation
    d.mocap_quat[g.mc]=Rotation.from_matrix(V).as_quat()[[3,0,1,2]]
    prior=np.r_[center[0],center[1]*g.sign,fingers];lo,hi=m.jnt_range[g.fid].T
    lower=np.r_[.092,.025,lo];upper=np.r_[.169,.097,hi]
    lower=np.maximum(lower,prior-np.r_[.02,.025,np.full(7,.6)]);upper=np.minimum(upper,prior+np.r_[.02,.025,np.full(7,.6)])
    hand=set(g.hand);avoid=set();history=[];value=np.clip(prior,lower+1e-9,upper-1e-9)
    def pose(v):
        c=np.array([v[0],v[1]*g.sign,0.]);d.qpos[g.fc]=v[2:];d.mocap_pos[g.mc]=W+U@c-V@location;mj.mj_fwdPosition(m,d)
    for outer in range(3):
        pose(value);found=contacts(g.s,[g])
        if found is None:break
        pairs,original=found
        for hit in d.contact:
            a,b=int(hit.geom1),int(hit.geom2)
            if a in hand and b in hand and hit.dist<.001:avoid.add(tuple(sorted((a,b))))
        fixed=sorted(avoid)
        def sample(v):
            pose(v);rows=[]
            for k,(a,b) in enumerate(pairs):
                pts=np.zeros(6);gap=mj.mj_geomDistance(m,d,a,b,.2,pts)
                normal=original[k,4:].copy()
                if 1e-9<abs(gap)<.199:
                    normal=(pts[3:]-pts[:3])/gap
                    if normal@(d.geom_xpos[b]-d.geom_xpos[a])<0:normal=-normal
                rows.append(np.r_[gap,.5*(pts[3:]+pts[:3])-d.xipos[g.oid],normal])
            return np.array(rows)
        def residual(v):
            z=sample(v);gaps=g.distances();self_gap=np.array([mj.mj_geomDistance(m,d,a,b,.02,None) for a,b in fixed])
            return np.r_[6000*np.minimum(0.,gaps-.00021),1450*(z[:,0]-.00044),3.*opposition(z[:,1:4],z[:,4:]),6000*np.minimum(0.,self_gap-.00015),(v-prior)*np.r_[12.,12.,np.full(7,.18)]]
        before=float(np.linalg.norm(opposition(original[:,1:4],original[:,4:])))
        fit=least_squares(residual,value,bounds=(lower,upper),max_nfev=65,diff_step=1e-4,ftol=1e-9,xtol=1e-9,gtol=1e-9);value=fit.x;after=sample(value)
        history.append(dict(outer=outer,evaluations=fit.nfev,opposition_residual_before=before,opposition_residual_after=float(np.linalg.norm(opposition(after[:,1:4],after[:,4:]))),maximum_contact_gap_m=float(abs(after[:,0]).max())))
    pose(value)
    return np.array([value[0],value[1]*g.sign,0.]),value[2:],g.distances(),dict(method=refine_opposed_shape.__doc__,history=history,accepted=False,requires_native_load_screen=True)


def generate(references,number,output):
    manifest=json.loads((references/'manifest.json').read_text());clip=manifest['clips'][number-1]
    model=RegisteredModel(references,clip);clock,Q,objects,names=model.load();index=sum(clip['contact_interval'])//2
    if clip.get('native_hand_target_limits'):
        joints=np.array([model.m.joint(n).id for n in names[29:]])
        model.m.jnt_range[joints]=planning_bounds(model,names[29:])
    model.pose(Q[index],objects[index],names);raw=model.d.qpos.copy();pos=model.d.mocap_pos[model.mocap].copy();quat=model.d.mocap_quat[model.mocap].copy()
    class Adapter:
        def __init__(self):
            self.m,self.d,self.mj=model.m,model.d,mj;self.names=[self.m.joint(j).name for j in range(self.m.njnt)]
            self.parent=raw[None];self.obj=model.object_geoms;self.active=clip['active_hands'];self.hand={s:np.concatenate(list(model.hands[s].values())).tolist() for s in self.active}
            self.track=pos[None]
        def pose(self,x,i,_):
            self.d.qpos[:]=x[i];self.d.mocap_pos[model.mocap]=pos;self.d.mocap_quat[model.mocap]=quat;mj.mj_fwdPosition(self.m,self.d)
        def arm_ids(self,side):return np.array([j for j,n in enumerate(self.names) if n and n.startswith(side+'_') and any(k in n for k in ['shoulder','elbow','wrist'])])
        def body(self,g):return self.m.body(self.m.geom_bodyid[g]).name
    adapter=Adapter();adapter.pose(adapter.parent,0,0);O=model.R@pos+model.t;B=model.R@model.d.xmat[model.obj].reshape(3,3)
    grips={s:Grip(adapter,s,0,0) for s in clip['active_hands']}
    pool=[];crate=len(clip['active_hands'])==2
    hypotheses=[(0.,0.),(-.32,.4),(.32,.4),(0.,.78),(-.62,.78),(.62,.78),(0.,1.08),(0.,-.4)] if crate else [(0.,.36),(.375,.36),(-.375,.36),(.75,.36),(-.75,.36),(0.,.75),(.375,.75),(-.375,.75)]
    for k,(angle,tilt) in enumerate(hypotheses):
        fingers=Q[index,36:].copy();frames={};diagnostics={}
        for side,g in grips.items():
            basis=g.basis(angle,1)
            if crate:basis=turn(g.inward,np.sign(g.rel@g.axis)*tilt)@basis
            else:basis=turn(basis[:,1],tilt)@basis
            location=g.center+g.axis*(0. if crate else .026)
            c,f,gaps=g.shape(basis,location)
            normal_fit=None
            if crate:c,f,gaps,normal_fit=refine_opposed_shape(g,basis,location,c,f)
            frames[side]=dict(position=(O+B@(location-basis@c)).tolist(),rotation=(B@basis).tolist())
            selected=[j for j,n in enumerate(names[29:]) if n.startswith(side+'_hand_')]
            source_names=[model.m.joint(j).name for j in g.fid]
            lookup=dict(zip(source_names,f))
            for j in selected:fingers[j]=lookup[names[29+j]]
            diagnostics[side]=dict(minimum_geometric_gap_m=float(gaps.min()),angle_rad=angle,tilt_rad=tilt,opposed_normal_refinement=normal_fit,source='Native-frame isolated shape and nearest-contact normal fit. Geometry and force proxies do not establish retention; native load screening remains mandatory.')
        pool.append(dict(index=k,wrist_frames=frames,reference_fingers=fingers.tolist(),diagnostics=diagnostics))
        print('GRASP_TEMPLATE',clip['clip'],k,flush=True)
    output.mkdir(parents=True,exist_ok=False);report=dict(complete=True,accepted=False,clip=clip['clip'],source_reference=str(references/clip['reference']),source_sha256=clip['reference_sha256'],reference_manifest_sha256=digest(references/'manifest.json'),frame=index,revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),templates=pool)
    (output/'templates.json').write_text(json.dumps(report,indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--references',type=Path,required=True);p.add_argument('--clip',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();generate(a.references,a.clip,a.output)
