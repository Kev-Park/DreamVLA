"""Smooth object-relative targets from an observed, explicitly unqualified grasp."""
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.spatial.transform import Rotation
from .reference_diagnostics import digest


def interpolate(progress, values, query):
    values=np.asarray(values);zero=np.zeros(values.shape[1:])
    spline=make_interp_spline(progress,values,k=5,bc_type=([(1,zero),(2,zero)],[(1,zero),(2,zero)]))
    return spline(np.clip(query,0.,1.))


def plan(held_object,names,side,spec):
    file=Path(spec['path']);assert digest(file)==spec['sha256'] and spec['unqualified']
    with np.load(file) as z:
        t=z['time'];ids=np.unique(np.r_[np.arange(0,len(t),10),len(t)-1]);assert len(ids)>=6
        progress=(t[ids]-t[0])/(t[-1]-t[0]);cols=np.array([j for j,n in enumerate(names[29:]) if n.startswith(side+'_')]);assert len(cols)==7
        O=Rotation.from_quat(np.asarray(held_object)[[4,5,6,3]]).as_matrix()
        local=z[side+'_position_object'][ids];offset=(local-local[-1])@O.T
        basis=z[side+'_rotation_object'][ids];delta=O@(basis@basis[-1].T)@O.T
        values=np.c_[offset,Rotation.from_matrix(delta).as_rotvec(),z['finger_physical'][ids][:,cols]]
        motors=z['finger_motor'][ids][:,cols]
    dense=np.linspace(0.,1.,1001);path=interpolate(progress,values,dense)
    rate=np.gradient(path,dense,axis=0)
    duration=max(float(t[-1]-t[0]),float(abs(rate[:,6:]).max()/2.3),float(np.linalg.norm(rate[:,:3],axis=1).max()/.8),float(np.linalg.norm(rate[:,3:6],axis=1).max()/4.))
    evidence=dict(method=__doc__,observed_progress_knots=progress.tolist(),motor_waypoints=motors.tolist(),waypoints=values.tolist(),
        source_spec=spec,finger_columns=cols.tolist(),finger_start_column=6,sampling_scale=np.r_[np.full(3,.06),np.full(3,.4),np.full(7,.6)].tolist(),
        minimum_duration_s=duration,physical_geometry_only=False,native_qualification_inherited=False,full_scene_replay_required=True,
        interpolation='Quintic interpolating spline at 20-Hz observed control points, zero endpoint velocity and acceleration; dense checks and window fitting remain mandatory')
    return values,cols,evidence


def motor(evidence,progress):
    return interpolate(evidence['observed_progress_knots'],evidence['motor_waypoints'],progress)


def compose_motor(physical_proposal,motor_proposal,fitted_physical,limits):
    """Retain observed preload/history while applying the fitted pose delta."""
    assert physical_proposal.shape==motor_proposal.shape==fitted_physical.shape
    raw=motor_proposal+(fitted_physical-physical_proposal)
    output=np.clip(raw,limits[:,0],limits[:,1])
    return output,dict(maximum_motor_clamp_adjustment_rad=float(abs(raw-output).max()),
        measured_motor_history_preserved_before_physical_fit_delta=True,
        added_velocity_feedforward=False,command_limits_unchanged=True)
