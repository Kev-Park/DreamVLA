"""Recover a coherent body seed from a time/camera-matched ancestor.

This prepares an unaccepted initialization for AnyTO, never a solved trajectory.
Shared body joints and root are recovered together. Added hand joints, the object
path and the scene are preserved exactly. Root-only transplantation was rejected.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import mujoco
from .spec import load, digest
from .runtime import upstream, make_problem, audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('ancestor',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args();spec=load(args.spec);source=Path(spec['source'])
    ancestor=args.ancestor.expanduser().resolve();output=args.output.expanduser().resolve()
    upstream()
    current_file=(source/'g1_motion.npz').resolve()
    metadata=current_file.parent
    current_meta=source/'retarget_receipt.json' if (source/'retarget_receipt.json').exists() else metadata/'retarget_receipt.json'
    prior_meta=ancestor/'retarget_receipt.json'
    current=json.loads(current_meta.read_text());prior=json.loads(prior_meta.read_text())
    for key in ('camera_position','camera_to_robotworld_rotation','camera_intrinsics','fps'):
        assert np.array_equal(current[key],prior[key]), 'Coordinate/timebase mismatch: '+key
    values=dict(np.load(current_file));ref=dict(np.load(ancestor/'g1_motion.npz'))
    assert np.array_equal(values['time'],ref['time']) and float(values['fps'])==float(ref['fps'])
    original=values['qpos'];replacement=ref['qpos'][:,:7]
    assert len(original)==len(replacement) and np.isfinite(replacement).all()
    models=[]
    for scene in (source/'scene.xml',ancestor/'scene.xml'):
        model=mujoco.MjModel.from_xml_path(str(scene))
        models.append(model)
        bid=model.body(spec['robot_root']).id;joint=int(model.body_jntadr[bid])
        assert model.body_jntnum[bid]==1 and model.jnt_type[joint]==mujoco.mjtJoint.mjJNT_FREE
        assert model.jnt_qposadr[joint]==0
    assert np.allclose(np.linalg.norm(replacement[:,3:7],axis=1),1,atol=1e-6)
    output.mkdir(parents=True,exist_ok=False)
    validation=output/'validation';validation.mkdir()
    problem=make_problem(spec,validation)
    candidate=original.copy();candidate[:,:7]=replacement
    transferred=[];changed=set(range(7));current_model,ancestor_model=models
    for joint in range(ancestor_model.njnt):
        if ancestor_model.jnt_type[joint]==mujoco.mjtJoint.mjJNT_FREE:continue
        assert ancestor_model.jnt_type[joint]==mujoco.mjtJoint.mjJNT_HINGE
        name=ancestor_model.joint(joint).name
        target=current_model.joint(name).id
        assert current_model.jnt_type[target]==mujoco.mjtJoint.mjJNT_HINGE
        old=int(ancestor_model.jnt_qposadr[joint]);new=int(current_model.jnt_qposadr[target])
        candidate[:,new]=ref['qpos'][:,old];changed.add(new);transferred.append(name)
    preserved=sorted(set(range(current_model.nq))-changed)
    assert np.array_equal(candidate[:,preserved],original[:,preserved])
    Q=problem['Q'].copy()
    for old,new,width in problem['mapping']:Q[:,new:new+width]=candidate[:,old:old+width]
    before=audit(problem,problem['Q']);after=audit(problem,Q)
    values.update(qpos=candidate,root_translation=candidate[:,:3],root_quaternion_wxyz=candidate[:,3:7],joint_positions=candidate[:,7:])
    for stale in ('body_positions','foot_contact','fit_errors_m','orientation_errors_radians'):
        values.pop(stale,None)
    np.savez(output/'g1_motion.npz',**values)
    for name in ('scene.xml','object_motion.npz','retarget_receipt.json','human_parameters.npz','scene_parameters.json','hand_model.json','environment','contact_targets.json'):
        origin=source/name if (source/name).exists() else metadata/name
        if origin.exists():(output/name).symlink_to(origin.resolve(),target_is_directory=origin.is_dir())
    hashes=problem['hashes']|{str(p):digest(p) for p in (ancestor/'g1_motion.npz',ancestor/'scene.xml',current_meta,prior_meta)}
    report=dict(candidate_only=True,accepted=False,executable=False,source=str(source),ancestor=str(ancestor),
        input_sha256=hashes,output_motion_sha256=digest(output/'g1_motion.npz'),
        initialization_only=True,optimization_run=False,root_recovered=True,
        initial_root_translation_delta_m=(candidate[0,:3]-original[0,:3]).tolist(),
        maximum_root_translation_change_m=float(np.linalg.norm(candidate[:,:3]-original[:,:3],axis=1).max()),
        scene_geometry_unchanged=True,object_motion_unchanged=True,joint_coordinates_unchanged=False,
        transferred_joint_names=transferred,preserved_qpos_columns=preserved,
        baseline_metrics=before,metrics=after,
        pending=['Full source/alternate-view comparison','Foot support','Reachable grasp','Dense video fidelity','AnyTO constrained solve','Dynamics'])
    for path,expected in hashes.items():assert digest(path)==expected
    (output/'motion_adaptation_receipt.json').write_text(json.dumps(report,indent=2))
    (output/'report.json').write_text(json.dumps(dict(report,status='complete',next_action='Unaccepted reference recovery; audit before using as a solver seed'),indent=2))
    print(json.dumps(dict(before=before['free_body_continuity'],after=after['free_body_continuity'],penetration_m=after['maximum_penetration_m'])))


if __name__=='__main__':main()
