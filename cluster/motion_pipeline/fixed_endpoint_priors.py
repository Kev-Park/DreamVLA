"""Align free-space wrist priors with fixed, attributed robot endpoints.

An initial placement correction must not simultaneously freeze the robot's new
initial pose and pin its wrists to the old world-space endpoint. Fade endpoint
offsets only outside the object-interaction targets; retain loaded targets exactly.
"""
import copy
import numpy as np
from scipy.spatial.transform import Rotation


def smooth(x):
    x=np.clip(x,0.,1.);return x*x*x*(10+x*(-15+6*x))


def align(values,clock,arrival,departure,returned,endpoints):
    assert 0<arrival<departure<returned<len(clock)
    out={k:v.copy() for k,v in values.items()};records={}
    head=1-smooth(clock/clock[arrival]);tail=smooth((clock-clock[departure])/(clock[returned]-clock[departure]))
    for side,poses in endpoints.items():
        p=values[side+'_position_world'];B=values[side+'_rotation_world']
        dp=[poses[k][0]-p[i] for k,i in [(0,0),(1,-1)]]
        dr=[Rotation.from_matrix(poses[k][1]@B[i].T).as_rotvec() for k,i in [(0,0),(1,-1)]]
        out[side+'_position_world']=p+head[:,None]*dp[0]+tail[:,None]*dp[1]
        out[side+'_rotation_world']=Rotation.from_rotvec(tail[:,None]*dr[1]).as_matrix()@Rotation.from_rotvec(head[:,None]*dr[0]).as_matrix()@B
        for key in [side+'_position_world',side+'_rotation_world']:
            np.testing.assert_array_equal(out[key][arrival:departure+1],values[key][arrival:departure+1])
        records[side]=dict(initial_position_offset_world_m=dp[0].tolist(),final_position_offset_world_m=dp[1].tolist(),initial_rotation_offset_world_rad=dr[0].tolist(),final_rotation_offset_world_rad=dr[1].tolist())
    return out,dict(method=__doc__,wrist_offsets=records,loaded_and_opening_wrist_targets_bitwise_preserved_frames=[arrival,departure],fixed_body_endpoint_poses_unchanged=True,scene_object_clock_and_finger_targets_unchanged=True,free_space_transition='Quintic, zero endpoint velocity and acceleration',qualification_inherited=False)
