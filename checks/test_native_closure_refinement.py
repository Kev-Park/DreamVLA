"""Historical summary drive fields must not replace actually applied controls."""
import hashlib,json
from pathlib import Path
import numpy as np
from cluster.motion_pipeline.prepare_native_acquisition import refine_closure


def test_refinement_binds_actual_commands_and_keeps_body_initialization(tmp_path):
    names=[f'body{j}' for j in range(29)]+[f'{side}_hand_{digit}_{joint}_joint' for side in ['left','right'] for digit,count in [('thumb',3),('index',2),('middle',2)] for joint in range(count)]
    bank=tmp_path/'bank.npz';time=np.arange(301)/200;body=np.ones((301,29));initial=np.r_[np.zeros(3),1.,np.zeros(3),np.ones(29),np.zeros(14)]
    np.savez(bank,time=time,body_joint_positions=body,body_joint_velocities=np.zeros_like(body),physical_initial_qpos=initial,root_pose_wxyz=np.tile(initial[:7],(301,1)),finger_command_positions=np.ones((8,301,14)),joint_names=np.array(names))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assets=tmp_path/'bundle.json';assets.write_text(json.dumps({'grasp_acquisition_trajectory':{'clip':'clip05','path':str(bank),'sha256':sha(bank)}}))
    record=tmp_path/'case.npz';actual=np.linspace(-.8,.8,14)
    np.savez(record,joint_names=np.array(names),finger_target=np.full(14,99.),finger_target_applied=np.tile(actual,(5,1)))
    report=tmp_path/'report.json';report.write_text(json.dumps(dict(complete=True,search_complete=True,assets_path=str(assets),assets_sha256=sha(assets),acquisition_cases=[dict(data=record.name,data_sha256=sha(record))])))
    out=tmp_path/'refined';refine_closure(report,record.name,out)
    with np.load(out/'acquisition.npz') as z:
        np.testing.assert_array_equal(z['body_joint_positions'],body)
        np.testing.assert_array_equal(z['physical_initial_qpos'],initial)
        np.testing.assert_allclose(z['finger_command_positions'][:,-1],np.tile(actual,(8,1)))
        np.testing.assert_array_equal(z['finger_command_positions'][:,0],np.zeros((8,14)))
        assert not np.allclose(z['finger_command_positions'][0],z['finger_command_positions'][1])
    np.savez(record,joint_names=np.array(names),finger_target=np.full(14,99.),finger_target_applied=np.tile(actual,(5,1)),native_contact_min_separation=np.full((5,1),-.01))
    r=json.loads(report.read_text());r['acquisition_cases'][0]['data_sha256']=sha(record);r['object_contact_filter_bodies']=['left_hand_index_1_link'];report.write_text(json.dumps(r))
    opening=tmp_path/'opening';refine_closure(report,record.name,opening,mode='contact-opening')
    with np.load(opening/'acquisition.npz') as z:
        column=names[29:].index('left_hand_index_1_joint');others=[j for j in range(14) if j!=column]
        np.testing.assert_allclose(z['finger_command_positions'][:,-1,others],np.tile(actual[others],(8,1)))
        np.testing.assert_allclose(z['finger_command_positions'][0,-1],actual)
        assert abs(z['finger_command_positions'][-1,-1,column])<abs(actual[column])
        np.testing.assert_array_equal(z['body_joint_positions'],body)
