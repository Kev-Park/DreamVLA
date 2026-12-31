"""Rigid hand-patch queries around a measured contact, without moving the object.

The inverse transform is used only for geometric queries against a fixed hand.
Candidate references apply the forward transform to the hand, keeping the
independent object trajectory fixed. The algebra is shared to avoid drift.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def forward_points(points,pivot,basis,rotvec,shift,weight=1.):
    delta=basis@Rotation.from_rotvec(weight*np.asarray(rotvec)).as_matrix()@basis.T
    return (np.asarray(points)-pivot)@delta.T+pivot+basis@(weight*np.asarray(shift))


def inverse_object_query(obj,pivot,basis,rotvec,shift):
    delta=basis@Rotation.from_rotvec(rotvec).as_matrix()@basis.T
    query=np.asarray(obj).copy()
    query[:3]=pivot+delta.T@(obj[:3]-pivot-basis@np.asarray(shift))
    matrix=delta.T@basis
    query[3:]=Rotation.from_matrix(matrix).as_quat()[[3,0,1,2]]
    return query
