"""Turn an attributed stance proposal into an unqualified whole-motion seed.

The proposal changes initial placement and planted support positions only.
Independent object/scene/grasp targets and physical fingers remain unchanged.
The downstream full-window solver and native pickup replay must still pass.
"""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .reference_diagnostics import digest


def build(model,Q,objects,names,proposal_path,worker):
    spec=json.loads(Path(proposal_path).read_text())
    assert spec['complete'] and not spec['accepted'] and not spec['training_gate_passed']
    assert spec['clip']==model.clip['clip'] and spec['joint_names']==list(names)
    assert spec['source_worker_report_sha256']==digest(Path(worker)/'report.json')
    indices=np.array(spec['variable_coordinates']);np.testing.assert_array_equal(indices,np.r_[0,1,2,np.arange(7,36)])
    assert spec['after_residual_norm']<.5,'A failed sampled stance is not a useful full-motion initializer'
    assert spec['sampled_body_collision_maximum_m']<=.001,'A known-pairs-only stance cannot initialize the full motion'
    delta=np.array(spec['initial_root_translation_world_m'])
    bound=float(spec['bound_per_axis_m']);assert 0.<bound<=.25
    assert abs(delta[:2]).max()<=bound and delta[2]==0.
    original=Q.copy();model.pose(Q[0],objects[0],names,collisions=False)
    supports={}
    for bodyname,offset in spec['support_displacement_world_m'].items():
        body=model.m.body(bodyname).id;offset=np.array(offset)
        assert abs(offset[:2]).max()<=.12 and offset[2]==0.
        supports[body]=(model.d.xpos[body].copy()+model.R.T@(delta+offset),model.d.xmat[body].reshape(3,3).copy())
    leg_columns=np.array([7+j for j,name in enumerate(names[:29]) if any(token in name for token in ['hip_','knee_','ankle_'])])
    leg_joints=np.array([model.m.joint(names[j-7]).id for j in leg_columns]);dofs=model.m.jnt_dofadr[leg_joints]
    Q[:,:3]+=delta
    endpoint_checks=[]
    for frame in [0,len(Q)-1]:
        initial=Q[frame].copy()
        # The proposed initial XY placement stays fixed. The free-space
        # ending may recenter the pelvis over the same planted feet; freezing
        # an old retargeted endpoint XY can make an otherwise valid new stance
        # artificially infeasible at native leg/ankle limits.
        root_columns=np.array([2]) if frame==0 else np.arange(3)
        columns=np.r_[root_columns,leg_columns]
        width=np.array([.06]) if frame==0 else np.array([.08,.08,.06])
        lower=np.r_[initial[root_columns]-width,model.m.jnt_range[leg_joints,0]]
        upper=np.r_[initial[root_columns]+width,model.m.jnt_range[leg_joints,1]]
        def value(v,jac=False):
            row=initial.copy();row[columns]=v;model.pose(row,objects[frame],names,collisions=False);rows=[]
            for body,(p,B) in supports.items():
                if jac:
                    P,A=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,P,A,body)
                    rows.extend([1000*np.c_[model.R.T[:,root_columns],P[:,dofs]],-100*np.c_[np.zeros((3,len(root_columns))),A[:,dofs]]])
                else:rows.extend([1000*(model.d.xpos[body]-p),100*Rotation.from_matrix(B@model.d.xmat[body].reshape(3,3).T).as_rotvec()])
            rows.append(np.eye(len(columns))*.001 if jac else .001*(v-initial[columns]))
            return np.vstack(rows) if jac else np.concatenate(rows)
        fit=least_squares(value,np.clip(initial[columns],lower,upper),jac=lambda v:value(v,True),bounds=(lower,upper),max_nfev=150,ftol=1e-11,xtol=1e-11,gtol=1e-11)
        Q[frame,columns]=fit.x
        scaled=float(abs(value(fit.x)[:12]).max());assert scaled<.05,('Initial/final planted stance IK failed',frame,scaled)
        endpoint_checks.append(dict(frame=frame,maximum_scaled_task_error=scaled,pelvis_delta_world_m=(Q[frame,:3]-original[frame,:3]).tolist()))
    frames=np.r_[0,spec['sample_frames'],len(Q)-1]
    sample=np.array(spec['fitted_sample_variables']);sample[:,:3]+=delta
    values=np.vstack([Q[0,indices],sample,Q[-1,indices]])
    Q[:,indices]=PchipInterpolator(frames,values,axis=0)(np.arange(len(Q)))
    np.testing.assert_array_equal(Q[:,3:7],original[:,3:7]);np.testing.assert_array_equal(Q[:,36:],original[:,36:])
    return Q,dict(proposal_path=str(Path(proposal_path).resolve()),proposal_sha256=digest(proposal_path),
                  initial_root_translation_world_m=delta.tolist(),support_displacement_world_m=spec['support_displacement_world_m'],
                  endpoint_checks=endpoint_checks,initializer='Shape-preserving interpolation of attributed body/stance samples, followed by full supported-target restoration',
                  pelvis_envelope_m=spec['diagnostic_pelvis_envelope_m'],
                  scene_object_grasp_targets_and_physical_fingers_fixed=True,accepted=False,training_gate_passed=False)
