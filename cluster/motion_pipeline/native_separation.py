"""Hard separating-axis constraints for active unchanged native convex colliders.

Axes are optimization variables. This is exact per selected convex pair; newly
active pairs still require the independent full native collision audit.
"""
import numpy as np
import mujoco
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from .runtime import native_collision_pairs,kinematics


def add_clearance(nlp,robot,obj,model,data,registration,rq,oq,initial_robot,initial_object):
    import casadi as ca
    from anyto.refine import _prepare_pair_bounds,_active_candidate_pairs
    R=np.asarray(registration['rotation']);t=np.asarray(registration['translation'])
    def native(q):
        result=q.copy();result[:3]=R.T@(q[:3]-t)
        result[3:7]=(Rotation.from_matrix(R.T)*Rotation.from_quat(q[3:7])).as_quat()[[3,0,1,2]]
        return result
    data.qpos[:]=native(initial_robot)
    oid=model.body('demo_object').id;mc=model.body_mocapid[oid]
    oo=native(initial_object);data.mocap_pos[mc]=oo[:3];data.mocap_quat[mc]=oo[3:7]
    kinematics(model,data)
    pairs=native_collision_pairs(model,'pelvis','demo_object')
    pa,radii=_prepare_pair_bounds(model,pairs)
    active=[];axes=[];cache={}
    for a,b in _active_candidate_pairs(model,data,pa,radii,.005):
        witness=np.zeros(6);gap=mujoco.mj_geomDistance(model,data,int(a),int(b),.005,witness)
        if gap>=.005:continue
        normal=(witness[3:]-witness[:3])/gap if abs(gap)>1e-9 else data.geom_xpos[b]-data.geom_xpos[a]
        if np.linalg.norm(normal)<1e-9:raise ValueError('Cannot initialize separation axis for coincident colliders')
        axes.append(R@normal/np.linalg.norm(normal));active.append((int(a),int(b)))
    axis_var=nlp.var(3,len(active),lb=-1.,ub=1.)
    def descriptor(gid):
        if gid in cache:return cache[gid]
        body=model.body(int(model.geom_bodyid[gid])).name
        owner='robot' if robot.tree.exist_frame(body) else 'object' if obj.tree.exist_frame(body) else 'static'
        row=dict(owner=owner,body=body,kind=int(model.geom_type[gid]),size=model.geom_size[gid].copy(),
                 pos=model.geom_pos[gid].copy(),rot=Rotation.from_quat(model.geom_quat[gid][[1,2,3,0]]).as_matrix(),
                 world_pos=R@data.geom_xpos[gid]+t,world_rot=R@data.geom_xmat[gid].reshape(3,3))
        if row['kind']==mujoco.mjtGeom.mjGEOM_MESH:
            mid=model.geom_dataid[gid];start=model.mesh_vertadr[mid];count=model.mesh_vertnum[mid]
            verts=np.asarray(model.mesh_vert[start:start+count]);row['vertices']=verts[ConvexHull(verts).vertices]
        elif row['kind'] not in (mujoco.mjtGeom.mjGEOM_BOX,mujoco.mjtGeom.mjGEOM_SPHERE,mujoco.mjtGeom.mjGEOM_CAPSULE,mujoco.mjtGeom.mjGEOM_CYLINDER):
            raise ValueError(f'Unimplemented exact support function: {model.geom(gid).name}')
        cache[gid]=row;return row
    descriptions=[(descriptor(a),descriptor(b)) for a,b in active]
    def support(desc,n,trees):
        if desc['owner']=='static':center=ca.DM(desc['world_pos']);rotation=ca.DM(desc['world_rot'])
        else:
            rob,rotations,positions=trees[desc['owner']]
            fid=rob.tree.get_frame_id(desc['body']);frame=rob.tree.frames[fid]
            body_rot=rotations[frame.parent_joint]@ca.DM(frame.R)
            center=positions[fid]+body_rot@ca.DM(desc['pos']);rotation=body_rot@ca.DM(desc['rot'])
        local=rotation.T@n;kind=desc['kind'];size=desc['size']
        if kind==mujoco.mjtGeom.mjGEOM_BOX:radius=ca.dot(ca.fabs(local),ca.DM(size))
        elif kind==mujoco.mjtGeom.mjGEOM_SPHERE:radius=size[0]*ca.sqrt(ca.sumsqr(local)+1e-20)
        elif kind==mujoco.mjtGeom.mjGEOM_CAPSULE:radius=size[0]*ca.sqrt(ca.sumsqr(local)+1e-20)+size[1]*ca.fabs(local[2])
        elif kind==mujoco.mjtGeom.mjGEOM_CYLINDER:radius=size[0]*ca.sqrt(ca.sumsqr(local[:2])+1e-20)+size[1]*ca.fabs(local[2])
        else:radius=ca.mmax(ca.DM(desc['vertices'])@local)
        return ca.dot(n,center)+radius
    def gaps(q,o,n):
        rr,_,rf=robot.tree.sx_frames_fk(q);orr,_,of=obj.tree.sx_frames_fk(o)
        trees={'robot':(robot,rr,rf),'object':(obj,orr,of)}
        return ca.vertcat(*[-support(a,n[:,i],trees)-support(b,-n[:,i],trees) for i,(a,b) in enumerate(descriptions)])
    # A single block owns all axis variables; no accidental column broadcasting.
    nlp.subject_to(lambda q,o,n:[(gaps(q,o,ca.reshape(n,3,len(active))),0,np.inf),
        (ca.sum1(ca.reshape(n,3,len(active))**2).T,1,1)], [rq,oq,axis_var.reshape(-1,1,order='F')])
    qsym=ca.SX.sym('q',robot.nq);osym=ca.SX.sym('o',obj.nq);nsym=ca.SX.sym('axis',3,len(active))
    evaluator=ca.Function('native_separation_gaps',[qsym,osym,nsym],[gaps(qsym,osym,nsym)])
    return axis_var,np.array(axes).T,evaluator,dict(active_pairs=len(active),total_native_pairs=len(pairs),
        pairs=[[model.geom(a).name,model.geom(b).name] for a,b in active],
        exact_convex_support=True,global_scene_clearance_certified=False)
