"""Hard separating-axis constraints for active unchanged native convex colliders.

Axes stay in a verified hemisphere during each solve and refresh from native geometry.
Selected vertex constraints are a relaxation. Every omitted vertex and every
native collision pair must pass independent auditing before clearance is claimed.
"""
import numpy as np
import itertools
import mujoco
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation
from .runtime import native_collision_pairs,kinematics


def set_native_state(model,data,robot,q,o,registration):
    R=np.asarray(registration['rotation']);t=np.asarray(registration['translation'])
    def native(x):
        result=x.copy();result[:3]=R.T@(x[:3]-t)
        result[3:7]=(Rotation.from_matrix(R.T)*Rotation.from_quat(x[3:7])).as_quat()[[3,0,1,2]]
        return result
    assert model.nmocap==0, 'Full pair coverage requires the validated free-object model'
    rq=native(q);oq=native(o)
    rj=int(model.body_jntadr[model.body('pelvis').id]);ra=int(model.jnt_qposadr[rj])
    data.qpos[ra:ra+7]=rq[:7]
    for name,iq in zip(robot.names,robot.iq):data.qpos[model.jnt_qposadr[model.joint(name).id]]=rq[iq]
    oa=model.jnt_qposadr[model.joint('motion_pipeline_object_free').id]
    data.qpos[oa:oa+7]=oq
    kinematics(model,data)


def add_clearance(nlp,robot,obj,model,data,registration,rq,oq,initial_robot,initial_object,support_surfaces,required_pairs=(),cut_history=None,full_pairs=(),compact_full_support=False):
    import casadi as ca
    from anyto.refine import _prepare_pair_bounds,_active_candidate_pairs
    R=np.asarray(registration['rotation']);t=np.asarray(registration['translation'])
    set_native_state(model,data,robot,initial_robot,initial_object,registration)
    pairs=native_collision_pairs(model,'pelvis','demo_object')
    pa,radii=_prepare_pair_bounds(model,pairs)
    active=[];axes=[];cache={};native_gaps=[];uncertain_axes=[];censored=[]
    # Retain previously constrained pairs across active-set refreshes.
    retained={tuple(sorted((model.geom(a).id,model.geom(b).id))) for a,b in required_pairs}
    if not retained.issubset(set(pairs)):raise ValueError('Historical pair outside native collision coverage')
    candidates=set(map(tuple,_active_candidate_pairs(model,data,pa,radii,.02)))|retained
    for a,b in sorted(candidates):
        witness=np.zeros(6);gap=mujoco.mj_geomDistance(model,data,int(a),int(b),.02,witness)
        if gap>=.02 and (a,b) not in retained:continue
        uncertain=gap>=.02 or abs(gap)<1e-9 or abs(np.linalg.norm(witness[3:]-witness[:3])-abs(gap))>1e-5
        normal=data.geom_xpos[b]-data.geom_xpos[a] if uncertain else (witness[3:]-witness[:3])/gap
        uncertain_axes.append(bool(uncertain));censored.append(bool(gap>=.02))
        if np.linalg.norm(normal)<1e-9:raise ValueError('Cannot initialize separation axis for coincident colliders')
        axes.append(R@normal/np.linalg.norm(normal));active.append((int(a),int(b)));native_gaps.append(float(gap))
    axis_var=nlp.var(3,len(active),lb=-1.,ub=1.)
    offset_var=nlp.var(len(active),1)
    free_axes=[]
    for i,(a,b) in enumerate(active):
        ga,gb=model.geom(a).name,model.geom(b).name
        if ga in support_surfaces:axes[i]=np.asarray(support_surfaces[ga]);nlp.bound(axis_var[:,i],axes[i],axes[i])
        elif gb in support_surfaces:axes[i]=-np.asarray(support_surfaces[gb]);nlp.bound(axis_var[:,i],axes[i],axes[i])
        else:free_axes.append(i)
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
    def projection_bounds(desc,n,trees):
        if desc['owner']=='static':center=ca.DM(desc['world_pos']);rotation=ca.DM(desc['world_rot'])
        else:
            rob,rotations,positions=trees[desc['owner']]
            fid=rob.tree.get_frame_id(desc['body']);frame=rob.tree.frames[fid]
            body_rot=rotations[frame.parent_joint]@ca.DM(frame.R)
            center=positions[fid]+body_rot@ca.DM(desc['pos']);rotation=body_rot@ca.DM(desc['rot'])
        local=rotation.T@n;kind=desc['kind'];size=desc['size']
        if kind==mujoco.mjtGeom.mjGEOM_BOX:
            radius=ca.DM(np.asarray(list(itertools.product((-1.,1.),repeat=3)))*size)@local
        elif kind==mujoco.mjtGeom.mjGEOM_SPHERE:radius=size[0]*ca.sqrt(ca.sumsqr(local)+1e-20)
        elif kind==mujoco.mjtGeom.mjGEOM_CAPSULE:
            radius=size[0]*ca.sqrt(ca.sumsqr(local)+1e-20)+ca.vertcat(size[1]*local[2],-size[1]*local[2])
        elif kind==mujoco.mjtGeom.mjGEOM_CYLINDER:
            radius=size[0]*ca.sqrt(ca.sumsqr(local[:2])+1e-20)+ca.vertcat(size[1]*local[2],-size[1]*local[2])
        else:radius=ca.DM(desc['vertices'])@local
        return ca.dot(n,center)+radius
    def gaps(q,o,n):
        rr,_,rf=robot.tree.sx_frames_fk(q);orr,_,of=obj.tree.sx_frames_fk(o)
        trees={'robot':(robot,rr,rf),'object':(obj,orr,of)}
        return ca.vertcat(*[-ca.mmax(projection_bounds(a,n[:,i],trees))-ca.mmax(projection_bounds(b,-n[:,i],trees)) for i,(a,b) in enumerate(descriptions)])
    qsym=ca.SX.sym('q',robot.nq);osym=ca.SX.sym('o',obj.nq);nsym=ca.SX.sym('axis',3,len(active))
    evaluator=ca.Function('native_separation_gaps',[qsym,osym,nsym],[gaps(qsym,osym,nsym)])
    rr,_,rf=robot.tree.sx_frames_fk(ca.DM(initial_robot));orr,_,of=obj.tree.sx_frames_fk(ca.DM(initial_object))
    trees={'robot':(robot,rr,rf),'object':(obj,orr,of)}
    # MuJoCo witness ordering varies between native narrow-phase shape pairs.
    # Select orientation using actual convex support, not witness sign alone.
    flipped_axes=[];linear_separator_fallbacks=[]
    for i in free_axes:
        a,b=descriptions[i]
        def separation(axis):
            n=ca.DM(axis)
            return -float(ca.evalf(ca.mmax(projection_bounds(a,n,trees))))-float(ca.evalf(ca.mmax(projection_bounds(b,-n,trees))))
        original=axes[i].copy()
        candidates=[original,-original]
        if uncertain_axes[i]:candidates.extend(list(np.eye(3))+list(-np.eye(3)))
        axes[i]=max(candidates,key=separation)
        if separation(axes[i])>separation(original)+1e-12:flipped_axes.append(i)
        if censored[i] and separation(axes[i])<0:
            # Exact small LP finds a separator for distant polyhedral pairs when
            # world-axis/center guesses are insufficient. Check the full support.
            def world_vertices(desc):
                if desc['kind']==mujoco.mjtGeom.mjGEOM_MESH:local=desc['vertices']
                elif desc['kind']==mujoco.mjtGeom.mjGEOM_BOX:local=np.asarray(list(itertools.product((-1.,1.),repeat=3)))*desc['size']
                else:raise ValueError('Distant curved primitive needs a certified separator')
                return local@desc['world_rot'].T+desc['world_pos']
            va,vb=world_vertices(a),world_vertices(b)
            lhs=np.vstack([np.c_[va,-np.ones(len(va)),.5*np.ones(len(va))],
                           np.c_[-vb,np.ones(len(vb)),.5*np.ones(len(vb))]])
            result=linprog([0,0,0,0,-1],A_ub=lhs,b_ub=np.zeros(len(lhs)),
                bounds=[(-1,1)]*3+[(None,None),(0,None)],method='highs')
            if not result.success or result.x[4]<1e-7:raise ValueError(f'No verified separator for retained distant pair {active[i]}')
            candidate=result.x[:3]/np.linalg.norm(result.x[:3])
            if separation(candidate)<1e-7:raise ValueError('LP separator failed independent support validation')
            axes[i]=candidate;linear_separator_fallbacks.append(i)
    # Separation is invariant to positive axis scaling. A linear hemisphere
    # constraint prevents the zero vector without a nonlinear unit-sphere equality.
    for i in free_axes:
        direction=ca.DM(axes[i])
        nlp.subject_to(lambda n,direction=direction:[(ca.dot(direction,n),.5,np.inf)],[axis_var[:,i:i+1]])
    # Smooth inner approximation with explicit full-support separation audit.
    # Omitted vertices are never treated as verified clearance.
    cut_history=cut_history or {};full_pair_names={frozenset(p) for p in full_pairs};working_cuts={};full_rows=0;selected_rows=0
    for i,(a,b) in enumerate(descriptions):
        key='|'.join(model.geom(g).name for g in active[i]);old=cut_history.get(key,{})
        chosen={}
        for label,desc,direction in (('a',a,axes[i]),('b',b,-axes[i])):
            values=np.asarray(ca.evalf(projection_bounds(desc,ca.DM(direction),trees))).ravel();full_rows+=len(values)
            indices=set(old.get(label,[]))
            if compact_full_support or frozenset(model.geom(g).name for g in active[i]) in full_pair_names:indices.update(range(len(values)))
            else:indices.update(np.argsort(values)[-min(4,len(values)):].tolist())
            if any(j<0 or j>=len(values) for j in indices):raise ValueError('Native vertex ordering changed')
            chosen[label]=sorted(indices);selected_rows+=1 if compact_full_support else len(indices)
        working_cuts[key]=chosen
        def separating_pair(q,o,n,offset,a=a,b=b,chosen=chosen):
            rr,_,rf=robot.tree.sx_frames_fk(q);orr,_,of=obj.tree.sx_frames_fk(o)
            current={'robot':(robot,rr,rf),'object':(obj,orr,of)}
            va=projection_bounds(a,n,current)[chosen['a']]-offset
            vb=projection_bounds(b,-n,current)[chosen['b']]+offset
            # max(v) <= 0 is exactly equivalent to every v_i <= 0.
            # This is nonsmooth at support switches; no smoothing or geometry
            # relaxation is introduced. Independent dense audits remain required.
            if compact_full_support:va=ca.mmax(va);vb=ca.mmax(vb)
            return [(va,-np.inf,0),(vb,-np.inf,0)]
        nlp.subject_to(separating_pair,[rq,oq,axis_var[:,i:i+1],offset_var[i:i+1]])
    def audit_cuts(q,o,n,offset):
        rr,_,rf=robot.tree.sx_frames_fk(ca.DM(q));orr,_,of=obj.tree.sx_frames_fk(ca.DM(o))
        current={'robot':(robot,rr,rf),'object':(obj,orr,of)};expanded={};worst=0.;violations=[]
        for i,(a,b) in enumerate(descriptions):
            key='|'.join(model.geom(g).name for g in active[i]);expanded[key]={}
            for label,desc,direction,sign in (('a',a,n[:,i],-1),('b',b,-n[:,i],1)):
                values=np.asarray(ca.evalf(projection_bounds(desc,ca.DM(direction),current))).ravel()+sign*float(offset[i,0])
                old=set(working_cuts[key][label]);missing=[j for j in range(len(values)) if j not in old and values[j]>1e-7]
                missing.sort(key=lambda j:values[j],reverse=True)
                if missing:
                    worst=max(worst,float(values[missing[0]]));violations.append(dict(pair=key,side=label,maximum_omitted_violation_m=float(values[missing[0]])))
                expanded[key][label]=sorted(old|set(missing[:8]))
        return dict(next_vertex_cuts=expanded,maximum_omitted_vertex_violation_m=worst,omitted_vertex_failures=violations)
    offsets=np.array([.5*(float(ca.evalf(ca.mmax(projection_bounds(a,ca.DM(axes[i]),trees))))-
                         float(ca.evalf(ca.mmax(projection_bounds(b,-ca.DM(axes[i]),trees))))) for i,(a,b) in enumerate(descriptions)])[:,None]
    initial_gaps=np.asarray(evaluator(initial_robot,initial_object,np.array(axes).T)).ravel()
    diagnostics=[]
    for i,(a,b) in enumerate(descriptions):
        n=ca.DM(axes[i])
        def support(desc,axis):return float(ca.evalf(ca.mmax(projection_bounds(desc,axis,trees))))
        actual_a=dict(a,owner='static');actual_b=dict(b,owner='static')
        native_support_gap=-support(actual_a,n)-support(actual_b,-n)
        diagnostics.append(dict(pair=[model.geom(g).name for g in active[i]],
            native_gap_m=native_gaps[i],native_distance_censored=censored[i],witness_fallback=uncertain_axes[i],symbolic_gap_m=float(initial_gaps[i]),
            native_transform_support_gap_m=native_support_gap,
            flipped_axis_gap_m=-support(a,-n)-support(b,n),
            symbolic_vs_native_support_error_m=max(abs(support(a,n)-support(actual_a,n)),abs(support(b,-n)-support(actual_b,-n))),
            axis=axes[i].tolist()))
    maximum_transform_error=max(row['symbolic_vs_native_support_error_m'] for row in diagnostics)
    if maximum_transform_error>1e-8:raise ValueError(f'Symbolic/native support mismatch: {maximum_transform_error}')
    return axis_var,np.array(axes).T,offset_var,offsets,evaluator,audit_cuts,dict(active_pairs=len(active),total_native_pairs=len(pairs),
        pairs=[[model.geom(a).name,model.geom(b).name] for a,b in active],retained_pairs=len(retained),broadphase_margin_m=.02,
        formulation=('exact full-support maxima; nonsmooth at support switches' if compact_full_support else 'smooth vertex cutting-plane relaxation; full omitted-vertex audit required'),active_vertex_cuts=working_cuts,full_support_rows=full_rows,selected_support_rows=selected_rows,fully_materialized_pairs=([[model.geom(a).name,model.geom(b).name] for a,b in active] if compact_full_support else [list(p) for p in full_pairs]),fixed_support_axes=len(active)-len(free_axes),fixed_inner_axes=len(active)-len(free_axes),minimum_axis_projection=.5,
        minimum_initial_separation_m=float(initial_gaps.min()),
        maximum_initial_support_vs_native_gap_difference_m=max([abs(float(initial_gaps[i])-native_gaps[i]) for i in range(len(active)) if not uncertain_axes[i]] or [0.]),
        linear_separator_fallbacks=linear_separator_fallbacks,reoriented_axis_count=len(flipped_axes),initial_pair_diagnostics=diagnostics,exact_convex_support_audit=True,all_vertices_constrained=compact_full_support,global_scene_clearance_certified=False)
