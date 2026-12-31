"""Assemble partial refinements against the exact preceding six-clip candidate."""
import argparse,copy,json,subprocess
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def ancestral_repair_scope(worker, parent, clip):
    """Accumulate attributed freedoms only until the exact paired parent.

    A later arm-only polish inherits an earlier documented passive-arm repair;
    it does not turn that earlier repair into an unexplained changed joint.
    Unconnected ancestry fails instead of widening permissions by tolerance.
    """
    wanted=digest(parent);allowed=set();history=[];visited=set()
    with np.load(parent) as z:paired={k:z[k].copy() for k in ['time','qpos','object_pose_wxyz','joint_names']}
    for _ in range(64):
        path=worker/'report.json';key=str(path.resolve())
        if key in visited:raise ValueError('Cyclic refinement ancestry')
        visited.add(key);report=json.loads(path.read_text());assert report['complete']
        allowed.update(report.get('optimization_joint_names',[]))
        history.append(dict(report=str(path.resolve()),sha256=digest(path),joint_names=report.get('optimization_joint_names',[])))
        source=report.get('initialization',{});file=Path(source.get('path',''))
        if not file.is_file():raise ValueError('Refinement lineage does not reach the exact paired parent: '+key)
        assert digest(file)==source['sha256']
        with np.load(file) as z:
            exact_arrays=all(np.array_equal(z[k],v) for k,v in paired.items())
        if digest(file)==wanted or exact_arrays:
            history[-1]['paired_parent_state_sha256']=wanted
            history[-1]['paired_parent_arrays_bitwise_equal']=exact_arrays
            return allowed,history
        worker=file.parent.parent
    raise ValueError('Unbounded refinement ancestry')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['parent','workers','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);refs=a.output/'references';states=a.output/'states';refs.mkdir();states.mkdir()
    old=json.loads((a.parent/'references/manifest.json').read_text());oldreport=json.loads((a.parent/'report.json').read_text());assert oldreport['complete']
    out=copy.deepcopy(old);out.update(status='contact_refinement_candidate_pending_review',training_started=False,refinement_parent_manifest_sha256=digest(a.parent/'references/manifest.json'),clips=[])
    report=dict(complete=False,accepted=False,executable=False,revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),method='Partial contact/rate refinement with unchanged preceding candidate for other clips. Paired parent is the exact preceding support candidate in every clip.',parent_manifest_sha256=digest(a.parent/'references/manifest.json'),clips=[],workers=[])
    sr=dict(complete=True,cases=[],success_assessed=False)
    for c in old['clips']:
        name=c['clip'];worker=a.workers/name;changed=(worker/'report.json').exists()
        parent=a.parent/'states'/(name+'_candidate.npz')
        if not parent.is_file():
            # Target-only exports can contain six references but only the
            # selected clip's seed state. Materialize other exact physical
            # parent states into this NEW output, without mutating the source.
            from .reference_diagnostics import RegisteredModel
            clock,Q,O,names=RegisteredModel(a.parent/'references',c).load()
            parent=states/(name+'_source.npz')
            np.savez(parent,time=clock,qpos=Q,object_pose_wxyz=O,joint_names=np.array(names))
            report.setdefault('materialized_parent_states',[]).append(dict(clip=name,data=str(parent),source_reference_sha256=c['reference_sha256'],physical_finger_channel_used=True))
        before=next((v for v in oldreport['clips'] if v['clip']==name),None)
        if before is None:
            # A partial supported worker retains unchanged reference symlinks
            # for the other clips without claiming fresh metrics for them.
            # Audit those exact physical arrays instead of inventing entries.
            from .reference_diagnostics import RegisteredModel
            from .stance_lock import audit
            model=RegisteredModel(a.parent/'references',c)
            clock,Q,O,names=model.load();metrics=audit(model,clock,Q,O,names,True)
            before=dict(clip=name,metrics=dict(candidate=metrics),metrics_provenance='Fresh audit of unchanged partial-worker reference')
        if changed:
            wr=json.loads((worker/'report.json').read_text());assert wr['complete'] and wr['comparison_parent']=='initialization candidate'
            selected=json.loads((worker/'references/manifest.json').read_text())['clips'][0]
            candidate=worker/'states'/(name+'_candidate.npz');reference=worker/'references'/selected['reference']
            row=copy.deepcopy(wr['clips'][0]);report['workers'].append(dict(path=str(worker),report_sha256=digest(worker/'report.json'),revision=wr['revision']))
        else:
            selected=copy.deepcopy(c);candidate=parent;reference=a.parent/'references'/c['reference']
            row=copy.deepcopy(before);row['metrics']['parent']=copy.deepcopy(before['metrics']['candidate'])
        assert digest(reference)==selected['reference_sha256']
        with np.load(parent) as x,np.load(candidate) as y:
            for key in ['time','object_pose_wxyz','joint_names']:np.testing.assert_array_equal(x[key],y[key])
            np.testing.assert_array_equal(x['qpos'][:,3:7],y['qpos'][:,3:7])
            displacement=y['qpos'][:,:3]-x['qpos'][:,:3]
            # A checked local support polish has a different scope from a
            # rigid arm-reach placement. Recognize that exact solver contract,
            # verify its bounds against the paired parent, and still require
            # the complete attributed joint lineage below. Never interpret an
            # arbitrary nonrigid root trajectory as a constant placement.
            from .polish_supported_constraints import SupportedPolishProblem
            supported=changed and wr.get('method')==SupportedPolishProblem.description and wr.get('finger_motor_reference_preserved') is True
            if supported:
                np.testing.assert_array_equal(x['qpos'][0],y['qpos'][0])
                assert abs(displacement).max()<=.005001
                legs=[7+j for j,n in enumerate(x['joint_names']) if any(k in str(n) for k in ['hip_','knee_','ankle_'])]
                assert abs(y['qpos'][:,legs]-x['qpos'][:,legs]).max()<=.120001
                selected['bounded_support_assembly']=dict(source_report_sha256=digest(worker/'report.json'),parent_state_sha256=digest(parent),maximum_axis_root_change_m=float(abs(displacement).max()),maximum_leg_joint_change_rad=float(abs(y['qpos'][:,legs]-x['qpos'][:,legs]).max()),initial_pose_bitwise_fixed=True,scene_object_clock_fixed=True,native_validation_required=True)
            if np.max(abs(displacement))>1e-10 and not supported:
                history=selected.get('root_placement_history') or [wr['coherent_root_placement']]
                assert any(v['accepted'] and v['scene_and_object_fixed'] and (v['arm_only_evidence']['arm_only_maximum_depth_m']>=.005 or v['arm_only_evidence']['arm_only_maximum_sampled_wrist_error_m']>=.015 or v.get('fixed_body_blockers')) for v in history)
                delta=np.array(selected['root_initial_displacement_world_m'])-np.array(c.get('root_initial_displacement_world_m',[0.,0.,0.]))
                np.testing.assert_allclose(displacement,np.tile(delta,(len(displacement),1)),atol=1e-9)
                assert abs(displacement[:,2]).max()<1e-10 and abs(displacement[:,:2]).max()<=.120001
            # Preserve every joint outside the attributed hierarchy. Legs remain
            # fixed; documented passive-arm/waist repairs may occur above them.
            allowed=set(selected.get('local_repair_dofs',[])) if changed else set()
            if changed and wr.get('optimization_joint_names'):
                allowed,lineage=ancestral_repair_scope(worker,parent,name)
                selected['refinement_dof_history']=lineage
                selected['local_repair_dofs']=sorted(allowed)
            if not supported:assert not any(any(k in n for k in ['hip_','knee_','ankle_']) for n in allowed)
            if changed and not allowed:allowed={str(n) for n in x['joint_names'] if any(k in str(n) for k in ['shoulder','elbow','wrist','_hand_'])}
            immobile=[7+j for j,n in enumerate(x['joint_names']) if str(n) not in allowed]
            np.testing.assert_array_equal(x['qpos'][:,immobile],y['qpos'][:,immobile])
            v=np.diff(y['qpos'][:,36:],axis=0)/np.diff(y['time'])[:,None]
            row['maximum_finger_speed_rad_s']=float(abs(v).max())
            for label,file in [('parent',parent),('candidate',candidate)]:
                filename=name+'_'+label+'.npz';(states/filename).symlink_to(file.resolve())
                sr['cases'].append(dict(clip=name,label=label,motion=int(name[-2:]),data=filename,data_sha256=digest(file),frames=len(x['time']),duration_s=float(x['time'][-1]),termination=['reference_end'],kinematic_calibration=selected['kinematic_calibration']))
        (refs/selected['reference']).symlink_to(reference.resolve());selected['refinement_parent_reference_sha256']=c['reference_sha256'];out['clips'].append(selected);report['clips'].append(row)
    report['numeric_gates']=dict(foot_drift_under_1mm=all(max(v['maximum_xy_displacement_from_initial_m'] for v in c['metrics']['candidate']['feet'].values())<.001 for c in report['clips']),
        no_penetration_over_1um_at_240hz=all(c['metrics']['candidate']['collision_240hz']['maximum_depth_m']<=1e-6 for c in report['clips']),
        finger_speed_under_3_rad_s=all(c['maximum_finger_speed_rad_s']<=3 for c in report['clips']))
    report['complete']=True
    for path,data in [(refs/'manifest.json',out),(states/'report.json',sr),(a.output/'report.json',report)]:path.write_text(json.dumps(data,indent=2,allow_nan=False))
    bundles=[p for p in [a.parent/'bundle.json',a.parent.parent/'bundle.json'] if p.is_file() and Path(json.loads(p.read_text())['reference_dir']).resolve()==(a.parent/'references').resolve()]
    if bundles:
        assert len({digest(p) for p in bundles})==1,'Ambiguous parent native assets'
        bundle=json.loads(bundles[0].read_text());bundle['reference_dir']=str(refs.resolve())
        bundle['reference_refinement_binding']=dict(source_bundle_sha256=digest(bundles[0]),report_sha256=digest(a.output/'report.json'),physics_unchanged=True,training_gate_passed=False)
        (a.output/'bundle.json').write_text(json.dumps(bundle,indent=2))
    print('ASSEMBLED_REFERENCE_REFINEMENTS',report['numeric_gates'])


if __name__=='__main__':main()
