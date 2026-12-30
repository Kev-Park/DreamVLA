"""Level an observed planar-base placement and preserve its fitted grasp frames.

Infer a prop's planar base from its largest thin box component. Use the fixed
support normal and a checksummed source-video support annotation, never a failed
simulated object trace. Preserve projected heading and lowest support clearance;
adjust only object tilt/normal position and small arm IK. Root, legs, waist,
physical fingers, motor references and source clock stay fixed. This candidate
requires paired source views, full clearance/continuity and fresh native pickup.
"""
import argparse,copy,json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit

p=argparse.ArgumentParser(description=__doc__)
for k in ['candidate','visual-evidence','output']:p.add_argument('--'+k,type=Path,required=True)
p.add_argument('--clip',required=True);p.add_argument('--support-node',required=True)
p.add_argument('--prior-arm-fit',type=Path,help='Checksummed failed arm-only fit, required to enable bounded waist correction');a=p.parse_args()
review=json.loads(a.visual_evidence.read_text());assert review['clip']==a.clip and review['observed_supported_release'] and review['source_video_review']
b=json.loads((a.candidate/'bundle.json').read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(v for v in manifest['clips'] if v['clip']==a.clip);model=RegisteredModel(refs,c);t,_,O,names=model.load()
with np.load(refs/c['reference']) as z:data={k:z[k].copy() for k in z.files}
Q=np.c_[data['root_pose_wxyz'],data['body_joint_positions'],data['finger_physical_joint_positions']];model.pose(Q[0],O[0],names)
receipt=Path(model.scene).parent/'collision_scene_receipt.json';scene=json.loads(receipt.read_text());table,=[v['geom_name'] for v in scene['parametric_room_proxy_coverage'] if v['node']==a.support_node];surface=model.vertices(model.m.geom(table).id);center=surface.mean(0);_,_,axes=np.linalg.svd(surface-center,full_matrices=False);normal=axes[-1];normal*=1 if normal[2]>0 else -1;assert normal[2]>.99
geoms=[g for g in model.object_geoms if model.m.geom_type[g]==mj.mjtGeom.mjGEOM_BOX and np.sort(model.m.geom_size[g])[0]<.2*np.sort(model.m.geom_size[g])[1]];assert geoms,'No identified planar base; annotate the support face explicitly before extending this method'
base=max(geoms,key=lambda g:np.prod(np.sort(model.m.geom_size[g])[-2:]));order=np.argsort(model.m.geom_size[base])[::-1];B=model.R@model.d.geom_xmat[base].reshape(3,3)[:,order]
if np.linalg.det(B)<0:B[:,1]*=-1
if B[:,2]@normal<0:B[:,1:]*=-1
assert B[:,2]@normal>.99,'The initial base is not aligned with the observed floor/support'
rot=Rotation.from_quat(O[:,[4,5,6,3]]);local_basis=rot[0].as_matrix().T@B
vertices=np.concatenate([model.vertices(g) for g in model.object_geoms]);local_vertices=rot[0].inv().apply(vertices-O[0,:3])
first=c['contact_release_evidence']['finger_opening_interval_frames'][0];source_time=data.get('source_video_time_s',t);assert abs(source_time[first]-review['first_supported_frame']/30)<1/30+.005
start=max(0,first-9);u=np.clip((t-t[start])/(t[first]-t[start]),0.,1.);strength=u*u*u*(10+u*(-15+6*u));newO=O.copy();old_gaps=[];new_gaps=[];tilts=[];new_tilts=[]
for i,(pose,A) in enumerate(zip(O,rot)):
    old=A.as_matrix();x=old@local_basis[:,0];x-=normal*(normal@x);x/=np.linalg.norm(x);desired=np.column_stack([x,np.cross(normal,x),normal])@local_basis.T
    delta=Rotation.from_matrix(desired@old.T);candidate=Rotation.from_rotvec(strength[i]*delta.as_rotvec())*A
    old_points=A.apply(local_vertices)+pose[:3];points=candidate.apply(local_vertices)+pose[:3]
    correction=float((old_points@normal).min()-(points@normal).min());newO[i,:3]+=correction*normal;newO[i,3:]=candidate.as_quat()[[3,0,1,2]]
    if strength[i]==0:newO[i]=pose
    old_gaps.append(float((old_points@normal).min()));new_gaps.append(float(((candidate.apply(local_vertices)+newO[i,:3])@normal).min()))
    tilts.append(float(np.arccos(np.clip((old@local_basis[:,2])@normal,-1,1))));new_tilts.append(float(np.arccos(np.clip((candidate.as_matrix()@local_basis[:,2])@normal,-1,1))))
np.testing.assert_allclose(old_gaps,new_gaps,atol=1e-10);np.testing.assert_array_equal(newO[:start+1],O[:start+1]);assert max(new_tilts[first:])<1e-6
waist_allowed=False
if a.prior_arm_fit:
    prior=json.loads(a.prior_arm_fit.read_text());assert prior['complete'] and prior['evidence']['source_bundle_sha256']==digest(a.candidate/'bundle.json')
    assert prior['evidence']['maximum_wrist_position_error_m']>.001;waist_allowed=True
columns=np.array([7+j for j,n in enumerate(names[:29]) if any(k in n for k in ['shoulder','elbow','wrist']) or (waist_allowed and n.startswith('waist_'))]);joints=np.array([model.m.joint(names[j-7]).id for j in columns]);dofs=model.m.jnt_dofadr[joints];result=Q.copy();targets={s:[] for s in c['active_hands']}
release_first,release_last=c['contact_release_evidence']['finger_opening_interval_frames'];v=np.clip((t-t[release_first])/(t[release_last]-t[release_first]),0.,1.);hand_strength=1-v*v*v*(10+v*(-15+6*v))
for i in range(len(t)):
    model.pose(Q[i],O[i],names,collisions=False);delta=Rotation.from_quat(newO[i,[4,5,6,3]])*rot[i].inv()
    for side in targets:
        body=model.m.body(side+'_wrist_yaw_link').id;position=model.R@model.d.xpos[body]+model.t;basis=model.R@model.d.xmat[body].reshape(3,3)
        changed=newO[i,:3]+delta.apply(position-O[i,:3]);blend=hand_strength[i]
        targets[side].append((model.R.T@(position+blend*(changed-position)-model.t),model.R.T@Rotation.from_rotvec(blend*delta.as_rotvec()).as_matrix()@basis))
errors=[];previous=np.zeros(len(columns))
for i in range(start+1,len(t)):
    if hand_strength[i]==0:previous[:]=0.;continue
    prior=Q[i,columns];width=np.array([.04 if names[j-7].startswith('waist_') else .18 for j in columns]);lower=np.maximum(model.m.jnt_range[joints,0],prior-width);upper=np.minimum(model.m.jnt_range[joints,1],prior+width)
    lower=np.maximum(lower,result[i-1,columns]-7.2/30);upper=np.minimum(upper,result[i-1,columns]+7.2/30);assert (lower<upper).all()
    def value(v,jac=False):
        row=Q[i].copy();row[columns]=v;model.pose(row,newO[i],names,collisions=False);rows=[]
        for side in targets:
            body=model.m.body(side+'_wrist_yaw_link').id;point,basis=targets[side][i]
            if jac:
                P,A=np.zeros((2,3,model.m.nv));mj.mj_jacBody(model.m,model.d,P,A,body);rows.extend([100*P[:,dofs],-10*A[:,dofs]])
            else:rows.extend([100*(model.d.xpos[body]-point),10*Rotation.from_matrix(basis@model.d.xmat[body].reshape(3,3).T).as_rotvec()])
        rows.extend([.002*np.eye(len(v)),.006*np.eye(len(v))] if jac else [.002*(v-prior),.006*(v-prior-previous)])
        return np.vstack(rows) if jac else np.concatenate(rows)
    seed=np.clip(prior+previous,lower+1e-9,upper-1e-9);fit=least_squares(value,seed,jac=lambda v:value(v,True),bounds=(lower,upper),max_nfev=60,ftol=1e-10,xtol=1e-10,gtol=1e-10);result[i,columns]=fit.x;previous=fit.x-prior;value(fit.x)
    for side in targets:
        body=model.m.body(side+'_wrist_yaw_link').id;point,basis=targets[side][i];errors.append(dict(frame=i,side=side,position_m=float(np.linalg.norm(model.d.xpos[body]-point)),rotation_rad=float(Rotation.from_matrix(basis@model.d.xmat[body].reshape(3,3).T).magnitude())))
np.testing.assert_array_equal(result[:,:19],Q[:,:19]);np.testing.assert_array_equal(result[:,36:],Q[:,36:]);np.testing.assert_array_equal(result[:start+1],Q[:start+1]);np.testing.assert_array_equal(result[hand_strength==0],Q[hand_strength==0])
a.output.mkdir(parents=True,exist_ok=False);outrefs=a.output/'references';states=a.output/'states';outrefs.mkdir();states.mkdir();new=copy.deepcopy(manifest)
evidence=dict(method=__doc__,source_bundle_sha256=digest(a.candidate/'bundle.json'),source_reference_sha256=c['reference_sha256'],visual_evidence_sha256=digest(a.visual_evidence),support_receipt_sha256=digest(receipt),base_geom=model.m.geom(base).name,support_normal_world=normal.tolist(),transition_frames=[start,first],original_final_base_tilt_deg=float(np.rad2deg(tilts[-1])),candidate_final_base_tilt_deg=float(np.rad2deg(new_tilts[-1])),maximum_object_translation_m=float(np.linalg.norm(newO[:,:3]-O[:,:3],axis=1).max()),lowest_support_clearance_preserved=True,maximum_arm_change_rad=float(abs(result[:,columns]-Q[:,columns]).max()),maximum_wrist_position_error_m=max(v['position_m'] for v in errors),maximum_wrist_rotation_error_rad=max(v['rotation_rad'] for v in errors),root_legs_waist_physical_fingers_motor_commands_clock_and_scene_unchanged=True,requires_native_and_visual_review=True)
evidence.update(waist_correction_allowed=waist_allowed,waist_bound_rad=.04 if waist_allowed else 0.,prior_arm_fit_sha256=digest(a.prior_arm_fit) if a.prior_arm_fit else None,hand_object_coupling_removed_over_observed_opening=True,unrelated_post_release_arms_bitwise_preserved=True,root_legs_waist_physical_fingers_motor_commands_clock_and_scene_unchanged=not waist_allowed,root_legs_physical_fingers_motor_commands_clock_and_scene_unchanged=True)
for v in new['clips']:
    dst=outrefs/v['reference']
    if v['clip']!=a.clip:dst.symlink_to((refs/v['reference']).resolve());continue
    data['body_joint_positions']=result[:,7:36];data['object_pose_wxyz']=newO;np.savez(dst,**data);v.update(reference_sha256=digest(dst),support_orientation_refinement=evidence)
metrics={};cases=[]
for label,values,objects,folder in [('parent',Q,O,refs),('candidate',result,newO,outrefs)]:
    f=states/(a.clip+'_'+label+'.npz');np.savez(f,time=t,qpos=values,object_pose_wxyz=objects,joint_names=np.array(names));metrics[label]=audit(model,t,values,objects,names,True);cases.append(dict(clip=a.clip,label=label,motion=int(a.clip[-2:]),data=f.name,data_sha256=digest(f),reference_dir=str(folder.resolve()),kinematic_calibration=c['kinematic_calibration'],termination=['Geometric support-orientation candidate; no physical pickup approval']))
(outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2));(a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,training_gate_passed=False,evidence=evidence,ik_errors=errors,clips=[dict(clip=a.clip,metrics=metrics)]),indent=2));print('SUPPORTED_OBJECT_LEVELING',evidence,flush=True)
