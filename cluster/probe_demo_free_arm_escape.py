"""Probe bounded geometric escape directions before another nonlinear fit.

Finite-difference kinematics plus linear programming test six box faces. Every
proposed pose is checked nonlinearly against all fixed boxes. Diagnostic only;
no pose is promoted and hand/self/continuous audits are still required.
"""
import argparse,json,os,sys
from pathlib import Path
import numpy as np
import torch,mujoco
from scipy.optimize import linprog
from demo_human_surface import load_surface
from demo_triangle_box import triangle_box_overlap

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('correction',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
src=a.source.resolve();out=a.destination.resolve();d=dict(np.load(a.correction));frame=int(d['source_frame']);h=dict(np.load(src/'human_parameters.npz'));meta=json.loads((src/'retarget_receipt.json').read_text())
out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);root=Path.home()/'kevin/GVHMR';os.chdir(root);sys.path.insert(0,str(root))
from hmr4d.utils.body_model.smplx_lite import SmplxLite
model=load_surface(SmplxLite().eval(),src);t=lambda x:torch.tensor(np.asarray(x),dtype=torch.float32);model.other_default_pose=t(h['incam_other_pose'][frame:frame+1])
params={k:t(h['incam_'+k][frame:frame+1]) for k in ['body_pose','betas','global_orient','transl']};indices=np.array([3*(j-1)+k for j in [13,16,18,20] for k in range(3)])
R=np.array(meta['camera_to_robotworld_rotation']);C=np.array(meta['camera_position']);scale=meta['human_to_robot_scale'];faces=d['faces']
m=mujoco.MjModel.from_xml_path(str(src/'scene.xml'));state=mujoco.MjData(m);mujoco.mj_forward(m,state)
g=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'table_top')
if g<0 or m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_BOX:raise ValueError('Expected table box')
rotation=state.geom_xmat[g].reshape(3,3);center=state.geom_xpos[g];size=m.geom_size[g]
def surface(delta):
    pose=params['body_pose'].clone();pose[:,indices]+=t(delta)
    with torch.no_grad():v=model(**dict(params,body_pose=pose))[0].numpy()
    return (v+d['offset'])@R.T*scale+C
initial=surface(np.zeros(12));local=(initial-center)@rotation;hit=triangle_box_overlap(local[faces],size);selected=np.unique(faces[hit])
with torch.no_grad():reference=model(**params)[0].numpy()
if not np.allclose(reference,d['reference_vertices'],atol=1e-6,rtol=0):raise ValueError('Correction belongs to a different source pose')
labels=model.lbs_weights.argmax(1).numpy()
if not np.isin(labels[selected],[13,16,18,20,*range(25,40)]).all():raise ValueError('Affected vertices extend beyond free left arm')
J=[];epsilon=.0005
for j in range(12):
    step=np.zeros(12);step[j]=epsilon
    J.append(((surface(step)-surface(-step))/(2*epsilon)@rotation)[selected])
J=np.stack(J,-1);rows=[];deltas=[]
for axis in range(3):
    for sign in (-1,1):
        A=np.zeros((len(selected)+24,24));b=np.zeros(len(selected)+24)
        A[:len(selected),:12]=-sign*J[:,axis,:]
        b[:len(selected)]=sign*local[selected,axis]-size[axis]-.0002
        A[len(selected):len(selected)+12,:12]=np.eye(12);A[len(selected):len(selected)+12,12:]=-np.eye(12)
        A[len(selected)+12:,:12]=-np.eye(12);A[len(selected)+12:,12:]=-np.eye(12)
        result=linprog(np.r_[np.zeros(12),np.ones(12)],A_ub=A,b_ub=b,bounds=[(-.08,.08)]*12+[(0,.08)]*12,method='highs')
        row=dict(axis=axis,sign=sign,linear_feasible=bool(result.success),message=result.message)
        if result.success:
            delta=result.x[:12];world=surface(delta);remaining={}
            for geom in range(m.ngeom):
                if not m.geom_contype[geom] or m.geom_type[geom]!=mujoco.mjtGeom.mjGEOM_BOX:continue
                body=int(m.geom_bodyid[geom]);fixed=True
                while body:
                    if m.body_jntnum[body] or m.body_mocapid[body]>=0:fixed=False;break
                    body=int(m.body_parentid[body])
                if not fixed:continue
                q=(world-state.geom_xpos[geom])@state.geom_xmat[geom].reshape(3,3);count=int(triangle_box_overlap(q[faces],m.geom_size[geom]).sum())
                if count:remaining[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,geom)]=count
            row.update(maximum_joint_component_change_rad=float(abs(delta).max()),nonlinear_box_crossings=remaining,delta=delta.tolist())
            deltas.append(delta)
        rows.append(row);print('ESCAPE_DIRECTION',json.dumps(row),flush=True)
report=dict(frame=frame,affected_vertices=len(selected),joint_component_bound_rad=.08,directions=rows,
    scope='Linearized pose feasibility and exact nonlinear triangle/box check only; self/contact/temporal checks not performed',source_parameters_unchanged=True)
(out/'escape_probe.json').write_text(json.dumps(report,indent=2))

# Re-linearize only feasible directions, retaining the original absolute joint
# bounds and accumulating newly crossing vertices. This is a diagnostic search,
# not a proof of feasibility/infeasibility or a trajectory promotion.
refinements=[]
for row in rows:
    if not row['linear_feasible']:continue
    axis,sign=row['axis'],row['sign'];delta=np.array(row['delta']);active=selected.copy();history=[]
    for iteration in range(8):
        world=surface(delta);q=(world-center)@rotation
        crossing=triangle_box_overlap(q[faces],size)
        history.append(dict(iteration=iteration,table_crossings=int(crossing.sum()),delta=delta.tolist()))
        if not crossing.any():break
        active=np.union1d(active,np.unique(faces[crossing]))
        if not np.isin(labels[active],[13,16,18,20,*range(25,40)]).all():
            history[-1]['stopped']='Crossing expanded beyond free arm';break
        derivatives=[]
        for j in range(12):
            step=np.zeros(12);step[j]=epsilon
            derivatives.append(((surface(delta+step)-surface(delta-step))/(2*epsilon)@rotation)[active,axis])
        jac=np.stack(derivatives,-1);n=len(active);A=np.zeros((n+24,24));b=np.zeros(n+24)
        A[:n,:12]=-sign*jac;b[:n]=sign*q[active,axis]-size[axis]-.0002-sign*(jac@delta)
        A[n:n+12,:12]=np.eye(12);A[n:n+12,12:]=-np.eye(12)
        A[n+12:,:12]=-np.eye(12);A[n+12:,12:]=-np.eye(12)
        result=linprog(np.r_[np.zeros(12),np.ones(12)],A_ub=A,b_ub=b,bounds=[(-.08,.08)]*12+[(0,.08)]*12,method='highs')
        history[-1]['linear_status']=result.message
        if not result.success:break
        delta=result.x[:12]
    refinements.append(dict(axis=axis,sign=sign,iterations=history))
    print('ESCAPE_REFINEMENT',json.dumps(refinements[-1]),flush=True)
report['sequential_refinements']=refinements
(out/'escape_probe.json').write_text(json.dumps(report,indent=2))
