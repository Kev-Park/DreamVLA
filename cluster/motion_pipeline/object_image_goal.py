"""Dense, confidence-weighted source outline evidence for the moving object."""
import json
import numpy as np
from .audit_object_evidence import object_vertices


def add_goal(nlp, compiled, body, native_model, camera, tracking_path, first, last, fps, intervals):
    import casadi as ca
    from anyto.dynamics import _quat_to_mat_sx
    from anyto.math import poly
    tracking=json.loads(tracking_path.read_text())
    boxes=np.asarray(tracking['boxes_xywh']);confidence=np.asarray(tracking['confidence'])
    if last>=len(boxes) or abs(float(tracking['fps'])-fps)>1e-8:
        raise ValueError('Object image evidence has a different timebase')
    points=ca.DM(object_vertices(native_model).T)
    K=ca.DM(camera['intrinsics']);C=ca.DM(np.asarray(camera['camera_to_world_rotation']).T)
    cp=ca.DM(camera['position']);b=compiled.phases[0]['bodies']['object'];sb=compiled.body_syms['object']
    duration=(last-first)/fps
    for frame in range(first,last+1):
        relative=(frame-first)/(last-first)*intervals;k=min(int(relative),intervals-1);fraction=relative-k
        observed=np.r_[boxes[frame,:2],boxes[frame,:2]+boxes[frame,2:]]
        weight=float(np.clip(confidence[frame],0,1))
        def objective(q,v,a,am,a1,fraction=fraction,observed=observed,weight=weight):
            pose,_,_=poly(q,body.sv*v,body.sa*a,body.sa*am,body.sa*a1,
                          duration/intervals,fraction,sb['integ'],floating_base=True)
            world=_quat_to_mat_sx(pose[3:7])@points+ca.repmat(pose[:3],1,points.shape[1])
            projected=K@(C@(world-ca.repmat(cp,1,points.shape[1])))
            pixels=projected[:2,:]/ca.repmat(projected[2,:],2,1)
            # Smooth support envelope; at most 2*log(vertex_count) px bias.
            lower=[-2*ca.logsumexp(-pixels[j,:].T/2) for j in (0,1)]
            upper=[2*ca.logsumexp(pixels[j,:].T/2) for j in (0,1)]
            error=(ca.vertcat(*(lower+upper))-ca.DM(observed))/30.
            return weight*ca.sum1(2*(ca.sqrt(1+error**2)-1))/(4*(last-first+1))
        nlp.minimize(objective,[b['Q'][:,k:k+1],b['Vs'][:,k:k+1],b['As'][:,k:k+1],b['Ams'][:,k:k+1],b['As'][:,k+1:k+2]])
    return dict(frames=last-first+1,method=tracking['method'],pixel_residual_scale=30.,
                smooth_extrema_scale_px=2.,maximum_envelope_bias_px=float(2*np.log(points.shape[1])),
                limitations=tracking['limitations'],orientation_measured=False)
