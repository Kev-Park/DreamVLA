"""Fit attributed grip targets with planted feet after arm-only failure.

Reuse the same bounded body-window solver for fresh grasp hypotheses. Keep
physical fingers, independent object/scene, source clock and initial placement
fixed. Pelvis/body motion is allowed after the documented arm-only reach or
body-obstruction diagnostic. Native pickup validation is still mandatory.
"""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
from .reference_diagnostics import RegisteredModel,digest
from .stance_lock import audit
from .supported_carry_clearance import SupportedCarryProblem


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['assets','worker','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--resume-state',type=Path,help='Attributed checkpoint from this exact physical worker; retains the original bounds and targets')
    p.add_argument('--stance-proposal',type=Path,help='Attributed sampled stance initializer; does not inherit qualification')
    a=p.parse_args();prior=json.loads((a.worker/'report.json').read_text());assert prior['complete'];name=prior['clips'][0]['clip']
    assert not (a.resume_state and a.stance_proposal),'Choose one attributed initializer'
    b=json.loads(a.assets.read_text());refs=Path(b['reference_dir']);manifest=json.loads((refs/'manifest.json').read_text());c=next(c for c in manifest['clips'] if c['clip']==name)
    model=RegisteredModel(refs,c);clock,parent,O,names=model.load()
    with np.load(a.worker/'states'/(name+'_candidate.npz')) as z:
        old_clock=z['time'].copy();old_object=z['object_pose_wxyz'].copy();Q=z['qpos'].copy()
    old_frames=len(Q);extension=None
    assert len(clock)>=old_frames
    np.testing.assert_array_equal(clock[:old_frames],old_clock);np.testing.assert_array_equal(O[:old_frames],old_object)
    if len(clock)>old_frames:
        extra=len(clock)-old_frames;annotation=c['supported_release_tail_extension']
        assert annotation['original_frames']==old_frames and annotation['extra_frames']==extra
        assert extra<=60
        np.testing.assert_array_equal(O[old_frames:],np.repeat(old_object[-1:],extra,axis=0))
        Q=np.concatenate([Q,np.repeat(Q[-1:],extra,axis=0)])
        extension=dict(extra_frames=extra,source_worker_frames=old_frames,stationary_supported_ending_only=True)
    reach=prior.get('rigid_grasp_restoration',{}).get('maximum_wrist_position_error_m',0.)
    obstruction=prior['clips'][0]['metrics']['candidate']['collision_240hz']['maximum_depth_m']
    assert reach>.0005 or obstruction>.001,'A body escalation needs an attributed preceding failure'
    # Current attributed targets can revise a supported ending or grip after
    # the documented arm-only failure. Do not silently restore stale targets
    # from that worker and thereby undo the revision.
    wc=json.loads((a.worker/'references/manifest.json').read_text())['clips'][0]
    c=copy.deepcopy(c)
    np.testing.assert_equal(c['capture_inputs'],wc['capture_inputs'])
    if not c.get('grasp_motion_targets'):
        for key in ['grasp_motion_targets','grasp_posture_lock','rigid_grasp_restoration']:
            if key in wc:c[key]=wc[key]
    physical_restoration=None
    if c.get('grasp_motion_targets'):
        spec=c['grasp_motion_targets'];assert digest(spec['path'])==spec['sha256']
        with np.load(spec['path']) as z:
            np.testing.assert_array_equal(clock,z['time']);physical=z['finger_physical_target'].copy()
        assert physical.shape==Q[:,36:].shape
        physical_restoration=dict(target_sha256=spec['sha256'],maximum_finger_change_rad=float(abs(physical-Q[:,36:]).max()),native_qualification_inherited=False)
        Q[:,36:]=physical
    comparison_parent=Q.copy();stance_evidence=None;stance_bound_parent=None
    if a.stance_proposal:
        from .supported_stance_seed import build
        Q,stance_evidence=build(RegisteredModel(refs,c),Q.copy(),O,names,a.stance_proposal,a.worker)
        shift=np.array(stance_evidence['initial_root_translation_world_m'])
        stance_bound_parent=comparison_parent.copy();stance_bound_parent[:,:3]+=shift
        c['root_initial_displacement_world_m']=(np.array(c.get('root_initial_displacement_world_m',[0.,0.,0.]))+Q[0,:3]-comparison_parent[0,:3]).tolist()
        c['supported_stance_seed']=stance_evidence
    model=RegisteredModel(refs,c);a.output.mkdir(parents=True,exist_ok=False);states=a.output/'states';outrefs=a.output/'references';states.mkdir();outrefs.mkdir()
    endpoint_alignment=None
    if c.get('grasp_motion_targets'):
        spec=c['grasp_motion_targets'];metadata=json.loads(Path(spec['metadata']).read_text())
        with np.load(spec['path']) as z:targets={k:z[k].copy() for k in z.files}
        release=c['contact_release_evidence'];endpoints={s:[] for s in c['active_hands']}
        for i in [0,len(Q)-1]:
            model.pose(Q[i],O[i],names,collisions=False)
            for side in endpoints:
                body=model.m.body(side+'_wrist_yaw_link').id
                endpoints[side].append((model.R@model.d.xpos[body]+model.t,model.R@model.d.xmat[body].reshape(3,3)))
        from .fixed_endpoint_priors import align
        targets,endpoint_alignment=align(targets,clock,metadata['wrist_arrival_frame'],release['finger_opening_interval_frames'][1],release['neutral_return_frame'],endpoints)
        target_file=a.output/'endpoint_aligned_targets.npz';np.savez(target_file,**targets)
        endpoint_alignment.update(parent_targets_sha256=spec['sha256'],fixed_endpoint_source_state_sha256=digest(a.worker/'states'/(name+'_candidate.npz')))
        metadata['fixed_endpoint_prior_alignment']=endpoint_alignment
        meta_file=a.output/'endpoint_aligned_targets.json';meta_file.write_text(json.dumps(metadata,indent=2))
        c['grasp_motion_targets']=dict(path=str(target_file.resolve()),sha256=digest(target_file),metadata=str(meta_file.resolve()))
        c['fixed_endpoint_prior_alignment']=endpoint_alignment;model=RegisteredModel(refs,c)
    problem=SupportedCarryProblem(model,Q,O,names,1,None,a.output,Q.copy())
    if stance_evidence:
        width=float(stance_evidence['pelvis_envelope_m']);assert 0.<width<=.20
        problem.low[:,:3]=stance_bound_parent[:,:3]-width
        problem.high[:,:3]=stance_bound_parent[:,:3]+width
    if a.resume_state:
        with np.load(a.resume_state) as z:
            np.testing.assert_array_equal(clock,z['time']);np.testing.assert_array_equal(O,z['object_pose_wxyz']);np.testing.assert_array_equal(names,z['joint_names']);initial=z['qpos'].copy()
        np.testing.assert_array_equal(initial[0],Q[0]);np.testing.assert_array_equal(initial[:,3:7],Q[:,3:7]);np.testing.assert_array_equal(initial[:,36:],Q[:,36:])
        values=initial[:,problem.indices];snapped=np.clip(values,problem.low,problem.high);excess=abs(snapped-values)
        # A prior sparse QP checkpoint can be a few microradians outside an
        # exact limit at its solver tolerance. Restore the actual bound before
        # continuing; do not enlarge bounds or inherit its acceptance.
        assert excess[:,:3].max()<1e-6 and excess[:,3:].max()<5e-5
        initial[:,problem.indices]=snapped
        seed_report=dict(resumed_state=str(a.resume_state.resolve()),resumed_state_sha256=digest(a.resume_state),original_bounds_and_targets_retained=True,maximum_numerical_bound_restoration_m=float(excess[:,:3].max()),maximum_numerical_bound_restoration_rad=float(excess[:,3:].max()))
    else:initial,seed_report=problem.restore_supported_targets(Q.copy())
    history=[dict(endpoint_restoration=seed_report)]
    np.savez(a.output/'supported_target_seed.npz',time=clock,qpos=initial,object_pose_wxyz=O,joint_names=np.array(names));print('SUPPORTED_GRASP_TARGETS',seed_report,flush=True)
    problem.add_dense(initial);problem.add_collisions(initial);result=problem.refine_windows(initial.copy(),history)
    np.testing.assert_array_equal(result[0],Q[0]);np.testing.assert_array_equal(result[:,3:7],Q[:,3:7]);np.testing.assert_array_equal(result[:,36:],Q[:,36:])
    metrics={};cases=[]
    for label,V in [('parent',comparison_parent),('candidate',result)]:
        metrics[label]=audit(model,clock,V,O,names,True);file=states/(name+'_'+label+'.npz');np.savez(file,time=clock,qpos=V,object_pose_wxyz=O,joint_names=np.array(names));cases.append(dict(clip=name,label=label,motion=int(name[-2:]),data=file.name,data_sha256=digest(file),kinematic_calibration=c['kinematic_calibration'],termination=['Supported grasp fit only; not physical pickup']))
    new=copy.deepcopy(manifest);evidence=dict(method=__doc__,source_worker_report=str((a.worker/'report.json').resolve()),source_worker_report_sha256=digest(a.worker/'report.json'),arm_only_maximum_wrist_error_m=reach,arm_only_maximum_collision_depth_m=obstruction,initial_root_bitwise_fixed=True,scene_object_clock_and_physical_fingers_fixed=True,maximum_root_trajectory_change_m=float(np.linalg.norm(result[:,:3]-Q[:,:3],axis=1).max()),release_hand_body_contacts_deferred_to_hand_editable_windows=True,endpoint_seed=seed_report,training_gate_passed=False)
    evidence.update(supported_ending_extension=extension,physical_target_restoration=physical_restoration,current_grasp_targets_sha256=c.get('grasp_motion_targets',{}).get('sha256'),fixed_endpoint_prior_alignment=endpoint_alignment)
    evidence['supported_stance_seed']=stance_evidence
    evidence['initial_root_delta_from_comparison_parent_world_m']=(result[0,:3]-comparison_parent[0,:3]).tolist()
    evidence['maximum_root_delta_from_comparison_parent_m']=float(np.linalg.norm(result[:,:3]-comparison_parent[:,:3],axis=1).max())
    evidence['initial_root_bitwise_fixed_scope']='Fixed relative to the attributed initializer during window projection; any preceding stance/placement change is reported separately.'
    for v in new['clips']:
        target=outrefs/v['reference']
        if v['clip']!=name:target.symlink_to((refs/v['reference']).resolve());continue
        with np.load(refs/v['reference']) as z:data={k:z[k].copy() for k in z.files}
        data.update(root_pose_wxyz=result[:,:7],body_joint_positions=result[:,7:36])
        if 'finger_physical_joint_positions' in data:
            # Body fitting operates on physical mesh poses. Keep the old
            # compensated motor channel distinct; the subsequent attributed
            # motor export and native replay remain mandatory.
            data['finger_physical_joint_positions']=result[:,36:]
        else:data['finger_joint_positions']=result[:,36:]
        np.savez(target,**data)
        v.update(c,reference_sha256=digest(target),supported_grasp_fit=evidence,local_repair_dofs=names[:29])
    (outrefs/'manifest.json').write_text(json.dumps(new,indent=2));b['reference_dir']=str(outrefs.resolve());(a.output/'bundle.json').write_text(json.dumps(b,indent=2));(states/'report.json').write_text(json.dumps(dict(complete=True,cases=cases,policy_evaluated=False),indent=2))
    (a.output/'report.json').write_text(json.dumps(dict(complete=True,accepted=False,executable=False,method=__doc__,finished=time.time(),calibration=c['kinematic_calibration'],supported_grasp_fit=evidence,history=history,unresolved_immutable_contacts=problem.immutable_contacts,clips=[dict(clip=name,metrics=metrics)]),indent=2));print('SUPPORTED_GRASP_FIT',name,evidence['maximum_root_trajectory_change_m'],metrics['candidate']['collision_240hz']['maximum_depth_m'],flush=True)


if __name__=='__main__':main()
