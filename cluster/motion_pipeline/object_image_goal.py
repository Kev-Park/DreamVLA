"""Dense, confidence-weighted source outline evidence for the moving object."""
import json
import numpy as np
from .audit_object_evidence import object_vertices


def initial_object_path(native_model,camera,tracking_path,state,target,first,last):
    """A small source-conditioned translation fit, used only for initialization."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation,Slerp
    from scipy.special import logsumexp
    count=target.shape[1];alpha=np.linspace(0,1,count)
    poses=np.repeat(state,count,axis=1)
    poses[:3]=state[:3]+(target[:3,-1:]-state[:3])*alpha
    poses[3:7]=Slerp([0,1],Rotation.from_quat(np.array([state[3:7,0],target[3:7,-1]])))(alpha).as_quat().T
    local=object_vertices(native_model);rotations=Rotation.from_quat(poses[3:7].T).as_matrix()
    C=np.asarray(camera['camera_to_world_rotation']);cp=np.asarray(camera['position']);K=np.asarray(camera['intrinsics'])
    tracking=json.loads(tracking_path.read_text());frames=np.linspace(first,last,count).round().astype(int)
    boxes=np.asarray(tracking['boxes_xywh'])[frames];observed=np.c_[boxes[:,:2],boxes[:,:2]+boxes[:,2:]]
    confidence=np.asarray(tracking['confidence'])[frames]
    def edges(position):
        points=(local[None]@rotations.transpose(0,2,1)+position[:,None,:]-cp)@C
        if points[:,:,2].min()<=0:raise ValueError('Initial object path crosses the camera plane')
        uv=points@K.T;uv=uv[:,:,:2]/uv[:,:,2:]
        return np.c_[-2*logsumexp(-uv/2,axis=1),2*logsumexp(uv/2,axis=1)]
    def positions(x):return np.vstack([state[:3,0],x.reshape(count-1,3)])
    depth_reference=(target[:3].T-cp)@C[:,2]
    def residual(x):
        xyz=positions(x)
        return np.r_[((edges(xyz)-observed)*np.sqrt(confidence[:,None])/30.).ravel(),
                     ((xyz-cp)@C[:,2]-depth_reference)/.25,
                     (np.diff(xyz,n=2,axis=0)/.10).ravel()]
    lo=np.tile(np.minimum(target[:3].min(axis=1),state[:3,0])-.1,(count-1,1))
    hi=np.tile(np.maximum(target[:3].max(axis=1),state[:3,0])+.1,(count-1,1))
    lo[-1]=target[:3,-1]-.029;hi[-1]=target[:3,-1]+.029
    start=poses[:3,1:].T.ravel();before=abs(edges(poses[:3].T)-observed)
    fitted=least_squares(residual,np.clip(start,lo.ravel()+1e-9,hi.ravel()-1e-9),
                         bounds=(lo.ravel(),hi.ravel()),loss='soft_l1',max_nfev=120)
    if not fitted.success:raise ValueError('Source-conditioned object initialization did not converge')
    poses[:3]=positions(fitted.x).T
    return poses,dict(method='Source-box fit with weak depth and translation-curvature priors; initialization only',
                      maximum_iterations=120,evaluations=fitted.nfev,
                      mean_box_edge_error_before_px=float(before.mean()),
                      mean_box_edge_error_after_px=float(abs(edges(poses[:3].T)-observed).mean()),
                      frames=frames.tolist(),physical_feasibility_established=False,
                      depth_prior_scale_m=.25,curvature_prior_scale_m=.10)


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
