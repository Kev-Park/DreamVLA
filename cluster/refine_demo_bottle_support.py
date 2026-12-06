"""Search a collision-free bottle grasp with bounded static load support.

Allows wrist/object orientation changes; it does not alter the object's world
trajectory. Results remain isolated candidates, not dynamics certificates.
"""
import argparse,json
from pathlib import Path
import mujoco,numpy as np
from scipy.optimize import differential_evolution,linprog,minimize
from scipy.spatial.transform import Rotation
from fit_demo_dreamcontrol_hands import kin

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False)
m=mujoco.MjModel.from_xml_path(str(a.source/'canonical_hand_scene.xml'));m.opt.disableflags=0;m.geom_margin[:]=.003;d=mujoco.MjData(m)
old=json.loads((a.source/'bottle_enclosure_axisz.json').read_text())['best'];oid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'demo_object');obj=np.flatnonzero((m.geom_bodyid==oid)&(m.geom_contype!=0))
groups=[[g for g in range(m.ngeom) if m.geom_contype[g] and '_hand_'+digit in (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) or '')] for digit in ['thumb','index','middle']]
qa=m.jnt_qposadr[1:];seed=np.r_[old['object_center_in_wrist'],Rotation.from_quat(np.array(old['object_quaternion_in_wrist'])[[1,2,3,0]]).as_rotvec(),old['finger_qpos']]
bounds=[(.07,.16),(.03,.12),(-.04,.04)]+[(-.65,.65)]*3+[tuple(v) for v in m.jnt_range[1:]]
best=float('inf');calls=0
def measure(x):
    d.qpos[:7]=[0,0,0,1,0,0,0];d.qpos[qa]=x[6:];d.mocap_pos[0]=x[:3];d.mocap_quat[0]=Rotation.from_rotvec(x[3:6]).as_quat()[[3,0,1,2]];kin(m,d)
    gaps=[];columns=[]
    for group in groups:
        options=[]
        for g in group:
            for h in obj:
                pts=np.zeros(6);gap=float(mujoco.mj_geomDistance(m,d,g,int(h),1.,pts));options.append((gap,int(h),pts))
        gap,h,pts=min(options,key=lambda v:v[0]);gaps.append(gap);R=d.geom_xmat[h].reshape(3,3);size=m.geom_size[h];surfaces=[]
        for point in pts.reshape(2,3):
            local=R.T@(point-d.geom_xpos[h]);radius=np.linalg.norm(local[:2]);radial=radius-size[0];cap=abs(local[2])-size[1]
            normal=np.r_[local[:2]/max(radius,1e-12),0.] if radial>=cap else np.array([0.,0.,np.sign(local[2])])
            surfaces.append((abs(max(radial,cap)),point,-R@normal))
        _,point,normal=min(surfaces,key=lambda v:v[0]);t=np.cross(normal,[0,0,1] if abs(normal[2])<.9 else [1,0,0]);t/=np.linalg.norm(t);u=np.cross(normal,t)
        for tangent in [t,-t,u,-u]:
            force=normal+.5*tangent;columns.append(np.r_[force,np.cross(point-d.xipos[oid],force)])
    # Bottle stays upright in the reconstructed world: express gravity in the
    # candidate wrist frame rather than accidentally testing a tilted bottle.
    W=np.array(columns).T;desired=np.r_[d.xmat[oid].reshape(3,3)[:,2]*m.body_mass[oid]*np.linalg.norm(m.opt.gravity),[0.,0.,0.]];n=W.shape[1]
    fit=linprog(np.r_[np.zeros(n),[1,1,1,30,30,30],[1,1,1,30,30,30]],A_ub=np.array([np.r_[np.ones(n),np.zeros(12)]]),b_ub=[50.],A_eq=np.column_stack([W,np.eye(6),-np.eye(6)]),b_eq=desired,bounds=(0,None),method='highs')
    residual=float(fit.fun) if fit.success else 1e3
    depth=max([max(0.,-float(c.dist)) for c in d.contact]+[max(0.,-min(gaps))])
    return np.array(gaps),depth,residual
def cost(x):
    global best,calls
    gaps,depth,residual=measure(x);value=1e6*np.sum((gaps-.0003)**2)+1e9*depth**2+1e3*residual**2+.001*np.sum((x-seed)**2);calls+=1
    if value<best:
        best=value;row=dict(score=float(value),parameters=x.tolist(),object_center_in_wrist=x[:3].tolist(),object_quaternion_in_wrist=Rotation.from_rotvec(x[3:6]).as_quat()[[3,0,1,2]].tolist(),finger_qpos=x[6:].tolist(),digit_gaps_m=gaps.tolist(),max_penetration_m=depth,static_wrench_residual=residual,friction=.5,normal_force_limit_N=50.,candidate_only=True)
        (a.destination/'best_candidate.json').write_text(json.dumps(row,indent=2))
    if calls%500==0:print(json.dumps(dict(calls=calls,best=best)),flush=True)
    return value
result=differential_evolution(cost,bounds,x0=seed,maxiter=150,popsize=8,seed=1,workers=1,polish=False)
def constraints(x):
    gaps,depth,_=measure(x)
    return np.r_[gaps-.00015,.0008-gaps,1e-8-depth]
polished=minimize(cost,result.x,method='SLSQP',bounds=bounds,constraints=[dict(type='ineq',fun=constraints)],options=dict(maxiter=300,ftol=1e-10))
(a.destination/'completion.json').write_text(json.dumps(dict(optimizer_success=bool(result.success),evaluations=calls,score=float(result.fun),full_motion_not_checked=True),indent=2));print('SUPPORT_SEARCH_COMPLETE',flush=True)
