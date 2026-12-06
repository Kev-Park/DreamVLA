"""Refine actual articulated bottle enclosure, including opposing contact normals."""
import argparse,json
from pathlib import Path
import mujoco,numpy as np
from scipy.optimize import minimize,differential_evolution
from fit_demo_dreamcontrol_hands import kin
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('destination',type=Path);a=p.parse_args();a.destination.mkdir(parents=True,exist_ok=False)
m=mujoco.MjModel.from_xml_path(str(a.source/'canonical_hand_scene.xml'));d=mujoco.MjData(m);m.opt.disableflags=0;m.geom_margin[:]=.003;m.pair_margin[:]=.003
old=json.loads((a.source/'bottle_enclosure_axisz.json').read_text())['best'];obj=np.array([g for g in range(m.ngeom) if m.body_mocapid[m.geom_bodyid[g]]>=0 and m.geom_contype[g]]);groups=[]
for digit in ['thumb','index','middle']:
    groups.append([g for g in range(m.ngeom) if m.geom_contype[g] and '_hand_'+digit in (mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_BODY,int(m.geom_bodyid[g])) or '')])
joints=list(range(1,m.njnt));qa=m.jnt_qposadr[joints];seed=np.r_[old['object_center_in_wrist'][:2],old['finger_qpos']];bounds=[(.08,.21),(.015,.14)]+[tuple(m.jnt_range[j]) for j in joints];calls=0
def measure(x):
    d.qpos[qa]=x[2:];d.mocap_pos[0]=[x[0],x[1],0];d.mocap_quat[0]=old['object_quaternion_in_wrist'];kin(m,d)
    gaps=[];angles=[]
    for group in groups:
        candidates=[]
        for g in group:
            for h in obj:
                points=np.zeros(6);gap=float(mujoco.mj_geomDistance(m,d,g,int(h),1.,points));candidates.append((gap,points))
        gap,points=min(candidates,key=lambda pair:pair[0]);gaps.append(gap)
        # Cylinder radial normals remain well defined across zero distance;
        # subtracting coincident closest points flips at numerical tangency.
        normal=d.mocap_pos[0]-points[3:];angles.append(np.arctan2(normal[1],normal[0]))
    angular_gaps=np.diff(np.r_[np.sort(angles),np.sort(angles)[0]+2*np.pi]);depth=max([max(0.,-float(c.dist)) for c in d.contact]+[max(0.,-min(gaps))])
    return np.array(gaps),float(max(angular_gaps)),depth
def cost(x):
    global calls
    gaps,angular_gap,depth=measure(x);value=1e6*np.sum((gaps-.0003)**2)+1e9*depth**2+100*max(0.,angular_gap-(np.pi-.15))**2+.001*np.sum((x-seed)**2);calls+=1
    if calls%300==0:print(json.dumps(dict(calls=calls,cost=float(value),digit_gaps_m=gaps.tolist(),max_angular_gap_deg=float(np.degrees(angular_gap)),penetration_m=depth)),flush=True)
    return value
rows=[];best=None
def clearance(x):
    gaps,_,_=measure(x)
    minimum=min([float(c.dist) for c in d.contact]+[.003])
    return np.r_[gaps-.00015,.0008-gaps,minimum-.00005]
near_bounds=[(max(lo,float(value)-radius),min(hi,float(value)+radius)) for (lo,hi),value,radius in zip(bounds,seed,[.025,.025]+[.4]*len(joints))]
# Search beyond the old enclosure, which traps all digits on one side.
global_fit=differential_evolution(cost,bounds,maxiter=500,popsize=15,seed=0,workers=1,polish=False,x0=seed)
(a.destination/'global_configuration.json').write_text(json.dumps(dict(parameters=global_fit.x.tolist(),score=float(global_fit.fun)),indent=2))
for trial,initial in enumerate([global_fit.x,seed]):
    result=minimize(cost,initial,method='SLSQP',bounds=bounds,constraints=[dict(type='ineq',fun=clearance)],options=dict(maxiter=500,ftol=1e-12))
    gaps,angle,depth=measure(result.x);row=dict(trial=trial,optimizer_success=bool(result.success),score=float(result.fun),object_center_in_wrist=[*result.x[:2],0.],finger_qpos=result.x[2:].tolist(),digit_gaps_m=gaps.tolist(),max_angular_gap_deg=float(np.degrees(angle)),max_penetration_m=depth)
    rows.append(row)
    if best is None or row['score']<best['score']:best=row
    (a.destination/'grasp_refinement.json').write_text(json.dumps(dict(candidate_only=True,static_force_and_full_robot_motion_not_certified=True,best=best,trials=rows),indent=2))
print('BOTTLE_GRASP_REFINEMENT_COMPLETE',flush=True)
