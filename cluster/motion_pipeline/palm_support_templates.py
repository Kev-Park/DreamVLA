"""Fit load-bearing rim grasp proposals before arm retargeting.

The actual palm supports the rim from below and index/middle pads close above;
unused thumb geometry remains clear. Geometry and native drive limits determine
the shape. These are hypotheses only, requiring native loading, insertion,
complete source-task replay and synchronized visual/quantitative approval.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from .grasp import Grip,turn
from .reference_diagnostics import RegisteredModel,digest
from .native_hand_bounds import planning_bounds


def shape(g,basis,location,upper_digit,side_clamp=False,rim_pinch=False):
    m,d=g.m,g.d;g.s.pose(g.s.parent,0,0);W=d.xpos[g.wrist].copy();U=d.xmat[g.wrist].reshape(3,3).copy();V=U@basis.T
    from scipy.spatial.transform import Rotation
    d.mocap_quat[g.mc]=Rotation.from_matrix(V).as_quat()[[3,0,1,2]]
    palm=max(g.groups[3],key=lambda h:m.geom_pos[h,0]);pads=[int(g.tip[0]) if rim_pinch else palm,int(g.tip[1 if upper_digit=='middle' else 2])];up=g.sign*U[:,1];hand=set(g.hand)
    outside=side_clamp or rim_pinch
    prior=d.qpos[g.fc].copy();seed=prior.copy()
    for i,j in enumerate(g.fid):
        if any(s in m.joint(j).name for s in ['index','middle']):seed[i]=g.sign*1.25
    # Enter at the distal edge of the palm. Centering a lattice wall through
    # the palm creates an infeasible interior basin instead of supporting the
    # rim's accessible outer lip.
    lo,hi=m.jnt_range[g.fid].T;lower=np.r_[.05 if outside else .10,.012,-.04,lo];upper=np.r_[.135 if outside else .19,.09,.04,hi];start=np.r_[.085 if outside else .14,.025,0.,seed]
    def sample(v):
        c=np.array([v[0],v[1]*g.sign,v[2]]);d.qpos[g.fc]=v[3:];d.mocap_pos[g.mc]=W+U@c-V@location;mj.mj_fwdPosition(m,d);mj.mj_collision(m,d)
        gaps=g.distances();contacts=[]
        for geom in pads:
            choices=[];others=np.array(g.obj if outside and geom!=palm else [g.rail]);bounds=np.linalg.norm(d.geom_xpos[others]-d.geom_xpos[geom],axis=1)-m.geom_rbound[others]-m.geom_rbound[geom];best_gap=1.
            for k in np.argsort(bounds):
                if bounds[k]>best_gap:break
                other=others[k]
                p=np.zeros(6);gap=mj.mj_geomDistance(m,d,geom,int(other),1.,p);choices.append((gap,int(other),p.copy()))
                best_gap=min(best_gap,gap)
            gap,other,p=min(choices,key=lambda z:z[0]);normal=(p[3:]-p[:3])/gap if abs(gap)>1e-9 else up.copy()
            if normal@(d.geom_xpos[other]-d.geom_xpos[geom])<0:normal=-normal
            normal/=max(np.linalg.norm(normal),1e-9);contacts.append((gap,normal,p.copy()))
        self_depth=max([0.]+[-float(c.dist) for c in d.contact if int(c.geom1) in hand and int(c.geom2) in hand])
        return c,gaps,contacts,self_depth
    def residual(v):
        c,gaps,contacts,sd=sample(v);normal=np.r_[3*(contacts[0][1]+(up if rim_pinch else -up)),3*(contacts[1][1]+(-up if outside else up))]
        return np.r_[5000*np.minimum(0.,gaps-(-.0004 if outside else .00015)),1500*(np.array([a[0] for a in contacts])-(-.00025 if outside else .00035)),normal,5000*max(0.,sd-.0001),(v-start)*np.r_[3.,3.,3.,np.full(7,.01)]]
    starts=[start.copy() for _ in range(3)]
    for v,(proximal,distal) in zip(starts,[(.15,.1),(.2,.15),(.25,.2)] if outside else [(.4,1.4),(.7,1.2),(1.,.9)]):
        for i,j in enumerate(g.fid):
            name=m.joint(j).name
            if any(s in name for s in ['index','middle']):v[3+i]=g.sign*(proximal if '_0_' in name else distal)
    for v,opposition in zip(starts,[-1.2,0.,1.2]):
        for i,j in enumerate(g.fid):
            name=m.joint(j).name
            if 'thumb_0_' in name:v[3+i]=opposition
            elif 'thumb_' in name:v[3+i]=g.sign*.7 if rim_pinch else 0.
    fits=[least_squares(residual,np.clip(v,lower+1e-7,upper-1e-7),bounds=(lower,upper),max_nfev=100,diff_step=1e-4,ftol=1e-8,xtol=1e-8,gtol=1e-8) for v in starts];best=min(fits,key=lambda x:np.linalg.norm(residual(x.x)));c,gaps,contacts,sd=sample(best.x)
    valid=bool(gaps.min()>(-.00075 if outside else -.0005) and sd<.001 and max(abs(a[0]) for a in contacts)<.003 and ((contacts[0][1]@up<-.5) if rim_pinch else (contacts[0][1]@up>.5)) and all((a[1]@up>.5 if outside else a[1]@up<-.5) for a in contacts[1:]))
    terms=[]
    for digit,geom,contact in zip(['thumb' if rim_pinch else 'palm',upper_digit],pads,contacts):
        ids=[i for i,j in enumerate(g.fid) if '_'+digit+'_' in m.joint(j).name];dofs=m.jnt_dofadr[g.fid[ids]];P,A=np.zeros((2,3,m.nv));mj.mj_jac(m,d,P,A,contact[2][:3],int(m.geom_bodyid[geom]));terms.append((np.array(ids,dtype=int),contact[1]@P[:,dofs]))
    worst=int(np.argmin(gaps));return c,best.x[3:],terms,dict(valid=valid,side_clamp=side_clamp,rim_pinch=rim_pinch,primary_digit='thumb' if rim_pinch else 'palm',target_grasp_contact_compression_m=.00025 if outside else 0.,upper_digit=upper_digit,primary_gap_m=float(contacts[0][0]),finger_gap_m=float(contacts[1][0]),normal_dots=[float(a[1]@up) for a in contacts],minimum_hand_object_gap_m=float(gaps.min()),worst_hand_geom=m.geom(g.hand[worst]).name,hand_self_depth_m=sd,hand_frame_offset=c.tolist(),objective_norm=float(np.linalg.norm(residual(best.x))),evaluations=sum(f.nfev for f in fits))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['assets','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--clips',nargs='+',required=True);p.add_argument('--strategy',choices=['palm_up','side_clamp','rim_pinch'],default='palm_up');a=p.parse_args();bundle=json.loads(a.assets.read_text());refs=Path(bundle['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());oldroot=Path(bundle['grasp_search_geometry']['template_root']);a.output.mkdir(parents=True,exist_ok=False);root=a.output/'templates';root.mkdir();reports=[]
    for c in manifest['clips']:
        folder=root/c['clip'];folder.mkdir();oldfile=oldroot/c['clip']/'templates.json'
        if c['clip'] not in a.clips:(folder/'templates.json').symlink_to(oldfile.resolve());continue
        old=json.loads(oldfile.read_text());model=RegisteredModel(refs,c);clock,Q,O,names=model.load();q=Q[0];obj=O[0];model.pose(q,obj,names);raw=model.d.qpos.copy();pos=model.d.mocap_pos[model.mocap].copy();quat=model.d.mocap_quat[model.mocap].copy()
        joints=np.array([model.m.joint(n).id for n in names[29:]]);model.m.jnt_range[joints]=planning_bounds(model,names[29:])
        class Adapter:
            def __init__(self):
                self.m,self.d,self.mj=model.m,model.d,mj;self.names=[self.m.joint(j).name for j in range(self.m.njnt)];self.parent=raw[None];self.obj=model.object_geoms;self.active=c['active_hands'];self.hand={s:np.concatenate(list(model.hands[s].values())).tolist() for s in self.active};self.track=pos[None]
            def pose(self,x,i,_):self.d.qpos[:]=x[i];self.d.mocap_pos[model.mocap]=pos;self.d.mocap_quat[model.mocap]=quat;mj.mj_fwdPosition(self.m,self.d)
            def arm_ids(self,side):return np.array([j for j,n in enumerate(self.names) if n and n.startswith(side+'_') and any(k in n for k in ['shoulder','elbow','wrist'])])
            def body(self,g):return self.m.body(self.m.geom_bodyid[g]).name
        adapter=Adapter();grips={s:Grip(adapter,s,0,0) for s in c['active_hands']};baseO=model.R@pos+model.t;baseB=model.R@model.d.xmat[model.obj].reshape(3,3);pool=[copy.deepcopy(old['templates'][0])];diagnostics=[]
        for bay_sign,tilt in [(1,0.),(-1,0.),(1,.25),(-1,.25),(1,-.25),(-1,-.25),(1,.5)]:
            fingers=q[36:].copy();motor=fingers.copy();frames={};checks=[]
            for side,g in grips.items():
                X=g.inward;Y=g.up*g.sign;basis=g.basis(0.) if a.strategy!='palm_up' else np.column_stack([X,Y,np.cross(X,Y)]);basis=turn(g.axis,tilt)@basis;bay=bay_sign*(1 if side=='left' else -1)*g.length*.5;location=g.center+g.axis*bay;options=[shape(g,basis,location,digit,a.strategy=='side_clamp',a.strategy=='rim_pinch') for digit in ['middle','index']];center,angles,terms,check=min(options,key=lambda x:(not x[3]['valid'],x[3]['objective_norm']));checks.append(dict(side=side,**check));frames[side]=dict(position=(baseO+baseB@(location-basis@center)).tolist(),rotation=(baseB@basis).tolist());lookup={model.m.joint(j).name:i for i,j in enumerate(g.fid)}
                command=angles.copy()
                for ids,gradient in terms:
                    if len(ids):command[ids]+=np.clip(8.*gradient,-3.,3.)/15.
                bounds=planning_bounds(model,[model.m.joint(j).name for j in g.fid]);command=np.clip(command,bounds[:,0],bounds[:,1])
                for j,n in enumerate(names[29:]):
                    if n in lookup:fingers[j]=angles[lookup[n]];motor[j]=command[lookup[n]]
            diagnostics.append(dict(bay_sign=bay_sign,tilt_rad=tilt,checks=checks));print('PALM_UP_SHAPE',c['clip'],bay_sign,tilt,checks,flush=True)
            if all(x['valid'] for x in checks):pool.append(dict(index=len(pool),wrist_frames=frames,reference_fingers=fingers.tolist(),motor_reference=motor.tolist(),loaded_contact_hypothesis=dict(method=__doc__,checks=checks,palm_support=a.strategy=='palm_up',opposed_digit_pinch=a.strategy=='rim_pinch',native_validated=False)))
        old.update(templates=pool,palm_up_hypotheses=diagnostics);(folder/'templates.json').write_text(json.dumps(old,indent=2));reports.append(dict(clip=c['clip'],generated=len(pool)-1,diagnostics=diagnostics))
    bundle['grasp_search_geometry']['template_root']=str(root.resolve());(a.output/'bundle.json').write_text(json.dumps(bundle,indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,clips=reports),indent=2))


if __name__=='__main__':main()
