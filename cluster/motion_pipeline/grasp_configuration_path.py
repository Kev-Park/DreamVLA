"""Bounded configuration-space acquisition between attributed hand endpoints.

Plan wrist translation and physical finger joints together, adding bounded wrist
rotation only when fixed-orientation acquisition fails. Clear endpoints do
not imply their coupled interpolation can pass a rail or lattice post. This
hand/object path is an IK target proposal, never full-body or native approval.
"""
import numpy as np


class AcquisitionPlanningFailure(ValueError):
    def __init__(self,message,evidence):
        super().__init__(message);self.evidence=evidence


def connect(start,goal,valid,low,high,scale,seed=301230,budget=1800):
    """Deterministic bounded bidirectional RRT, checking every edge densely."""
    start,goal=np.asarray(start,float),np.asarray(goal,float)
    low,high,scale=map(np.asarray,(low,high,scale));rng=np.random.default_rng(seed)
    checks=0
    def edge(a,b):
        nonlocal checks
        n=max(1,int(np.ceil(np.max(abs((b-a)/scale))*30)))
        for u in np.linspace(0.,1.,n+1):
            checks+=1
            if not valid((1-u)*a+u*b):return False
        return True
    if not valid(start) or not valid(goal):raise ValueError('Acquisition endpoint is not clear')
    if edge(start,goal):return np.array([start,goal]),dict(method='Dense clear direct edge',checks=checks,nodes=2)
    trees=[([start.copy()],[-1]),([goal.copy()],[-1])]
    def extend(tree,target):
        points,parents=tree;A=np.array(points)
        near=int(np.argmin(np.sum(((A-target)/scale)**2,axis=1)));delta=target-A[near]
        distance=np.linalg.norm(delta/scale)
        if distance<1.e-12:return near,True
        base=min(1.,.35/distance)
        # Loaded contact can admit a small safe move while every 0.35-scale
        # straight extension leaves its narrow basin. Shorten the proposed
        # edge, never its collision checks or the accepted clearance limits.
        for fraction in [1.,.5,.25,.125,.0625,.03125,.015625,.0078125]:
            progress=base*fraction;next_=A[near]+delta*progress
            if edge(A[near],next_):
                points.append(next_);parents.append(near)
                return len(points)-1,progress>=1.-1.e-12
        return None,False
    def chain(tree,index):
        points,parents=tree;out=[]
        while index>=0:out.append(points[index]);index=parents[index]
        return out[::-1]
    for iteration in range(budget):
        side=iteration%2;other=1-side
        mode=rng.random()
        if mode<.25:target=trees[other][0][int(rng.integers(len(trees[other][0])))]
        elif mode<.65:
            # Contact escape often needs a finger or wrist coordinate to move
            # before other joints can follow. Retain global samples, but also
            # explore sparse local moves instead of perturbing every joint.
            target=trees[side][0][int(rng.integers(len(trees[side][0])))].copy()
            cols=rng.choice(len(target),size=min(len(target),int(rng.integers(1,4))),replace=False)
            target[cols]+=rng.uniform(-.45,.45,len(cols))*scale[cols];target=np.clip(target,low,high)
        else:target=rng.uniform(low,high)
        i,_=extend(trees[side],target)
        if i is None:continue
        target=trees[side][0][i]
        for _ in range(24):
            j,joined=extend(trees[other],target)
            if j is None:break
            if joined:
                a,b=chain(trees[side],i),chain(trees[other],j)
                path=np.array(a+b[-2::-1] if side==0 else b+a[-2::-1])
                # Shortcuts retain checked edges, not an unchecked spline.
                for _ in range(100):
                    if len(path)<3:break
                    a,b=sorted(rng.choice(len(path),2,replace=False))
                    if b>a+1 and edge(path[a],path[b]):path=np.vstack([path[:a+1],path[b:]])
                assert all(edge(a,b) for a,b in zip(path[:-1],path[1:]))
                return path,dict(method='Bounded bidirectional RRT with dense checked shortcuts',checks=checks,nodes=sum(len(t[0]) for t in trees),iterations=iteration+1,seed=seed)
    A,B=[np.array(t[0])/scale for t in trees]
    distance=np.linalg.norm(A[:,None]-B[None,:],axis=-1);i,j=np.unravel_index(np.argmin(distance),distance.shape)
    evidence=dict(iterations=budget,checks=checks,tree_sizes=[len(t[0]) for t in trees],minimum_normalized_frontier_distance=float(distance[i,j]),start_frontier_path=chain(trees[0],int(i)),goal_frontier_path=chain(trees[1],int(j)),seed=seed)
    evidence['start_frontier_path']=[v.tolist() for v in evidence['start_frontier_path']];evidence['goal_frontier_path']=[v.tolist() for v in evidence['goal_frontier_path']]
    raise AcquisitionPlanningFailure(f'No clear bounded acquisition path after {budget} RRT iterations and {checks} checks; tree sizes {evidence["tree_sizes"]}',evidence)


def sample(path,progress,scale=None,evidence=None):
    """C2 stops at checked segment ends; no unchecked corner smoothing."""
    if evidence and 'observed_progress_knots' in evidence:
        from .observed_acquisition_path import interpolate
        return interpolate(evidence['observed_progress_knots'],path,progress)
    # Constant normalized arc speed would still kink at a corner. Separate
    # quintic segments have zero first/second derivatives at every endpoint.
    scale=np.r_[np.full(min(3,path.shape[1]),.06),np.full(max(0,path.shape[1]-3),.6)] if scale is None else np.asarray(scale)
    distance=np.linalg.norm(np.diff(path,axis=0)/scale,axis=1)
    keep=np.r_[True,distance>1.e-10];path=path[keep]
    distance=np.linalg.norm(np.diff(path,axis=0)/scale,axis=1)
    knots=np.r_[0.,np.cumsum(distance)];knots/=knots[-1]
    p=np.clip(np.asarray(progress),0.,1.);i=np.minimum(np.searchsorted(knots,p,side='right')-1,len(path)-2);i=np.maximum(i,0)
    u=(p-knots[i])/(knots[i+1]-knots[i]);u=u**3*(10+u*(-15+6*u))
    return (1-u[:,None])*path[i]+u[:,None]*path[i+1]


def wrist_pose(held,origin,translation,rotvec):
    """Rigidly move a diagnostic hand about its wrist; no physical root change."""
    from scipy.spatial.transform import Rotation
    delta=Rotation.from_rotvec(rotvec);q=np.asarray(held,dtype=float).copy()
    q[:3]=origin+np.asarray(translation)+delta.apply(held[:3]-origin)
    q[3:7]=(delta*Rotation.from_quat(held[[4,5,6,3]])).as_quat()[[3,0,1,2]]
    return q


def path_scale(evidence):
    return np.asarray(evidence['sampling_scale'])


def path_fingers(values,evidence):
    return values[:,evidence['finger_start_column']:]


def path_rotations(values,evidence,object_rotation,source_object_rotation):
    from scipy.spatial.transform import Rotation
    if evidence['finger_start_column']==3:return np.broadcast_to(np.eye(3),(len(values),3,3)).copy()
    # Rotation coordinates are fixed world axes at the measured grip. Carry
    # the relative rotation with the independently observed object orientation.
    local=source_object_rotation.T@Rotation.from_rotvec(values[:,3:6]).as_matrix()@source_object_rotation
    return object_rotation@local@np.swapaxes(object_rotation,1,2)


def ordered_bridge(start,goal,valid,scale,groups):
    """Try checked coordinate-group routes around a blocked diagonal corner."""
    from itertools import permutations
    checks=0
    for order in permutations(groups):
        path=[np.asarray(start).copy()];clear=True
        for group in order:
            point=path[-1].copy();point[group]=np.asarray(goal)[group]
            if np.array_equal(point,path[-1]):continue
            n=max(2,int(np.ceil(np.max(abs((point-path[-1])/scale))*50)))
            for u in np.linspace(0.,1.,n+1):
                checks+=1
                if not valid((1-u)*path[-1]+u*point):clear=False;break
            if not clear:break
            path.append(point)
        if clear:
            return np.array(path),dict(method='Dense checked ordered coordinate-group bridge',checks=checks,coordinate_groups=[list(g) for g in order])
    return None,dict(method='No checked coordinate-group bridge',checks=checks)


def contact_escape(start,goal,valid,clearance,low,high,scale):
    """Reverse constrained continuation out of a loaded endpoint's narrow basin.

    Numerical optimization only proposes a step. Each saved edge is checked by
    the same independent geometric validity predicate used for the RRT.
    """
    from scipy.optimize import minimize
    start,goal,low,high,scale=map(np.asarray,(start,goal,low,high,scale))
    path=[goal.copy()];history=[];checks=0
    def edge(a,b):
        nonlocal checks
        for u in np.linspace(0.,1.,max(3,int(np.ceil(np.max(abs((b-a)/scale))*50))+1)):
            checks+=1
            if not valid((1-u)*a+u*b):return False
        return True
    for step in range(80):
        current=path[-1]
        if edge(current,start):
            return np.array([start]+path[::-1]),dict(method='Reverse constrained contact continuation with independently checked edges',steps=history,checks=checks)
        accepted=False
        c0=clearance(current);eps=1.e-5
        linear=np.column_stack([(clearance(current+scale*np.eye(len(current))[j]*eps)-c0)/eps for j in range(len(current))])
        for trust in [.12,.04,.015]:
            bounds=list(zip(np.maximum((low-current)/scale,-trust),np.minimum((high-current)/scale,trust)))
            target=(start-current)/scale
            fit=minimize(lambda d:.5*np.sum((d-target)**2),np.zeros(len(current)),jac=lambda d:d-target,
                bounds=bounds,constraints=[dict(type='ineq',fun=lambda d:clearance(current+scale*d)),dict(type='ineq',fun=lambda d:c0+linear@d,jac=lambda d:linear)],
                method='SLSQP',options=dict(maxiter=45,ftol=1.e-10))
            proposal=current+scale*fit.x
            progress=np.linalg.norm(target)-np.linalg.norm((start-proposal)/scale)
            if progress>1.e-5 and edge(current,proposal):
                path.append(proposal);history.append(dict(step=step,trust=trust,progress=float(progress),solver_success=bool(fit.success)));accepted=True;break
        if not accepted:break
    return None,dict(method='Constrained escape failed; no path accepted',steps=history,checks=checks)


def plan(model,held,obj,names,side,opened,offset):
    # This stage has always checked only the selected hand/object and hand/self
    # pairs. Avoid computing ignored whole-room/donor-body contacts on each RRT
    # query; restore every collider bit even when the planner fails. Full-body
    # fitting/auditing and native simulation use the unchanged complete scene.
    import mujoco as mj
    hand=np.unique(np.concatenate(list(model.hands[side].values())))
    keep=np.unique(np.r_[hand,model.object_geoms]);mask=np.ones(model.m.ngeom,dtype=bool);mask[keep]=False
    original=(model.m.geom_contype.copy(),model.m.geom_conaffinity.copy())
    try:
        model.m.geom_contype[mask]=0;model.m.geom_conaffinity[mask]=0
        return _plan(model,held,obj,names,side,opened,offset)
    finally:
        model.m.geom_contype[:]=original[0];model.m.geom_conaffinity[:]=original[1]
        mj.mj_fwdPosition(model.m,model.d)


def _plan(model,held,obj,names,side,opened,offset):
    from .native_hand_bounds import planning_bounds
    cols=np.array([j for j,n in enumerate(names[29:]) if n.startswith(side+'_')])
    start=np.r_[offset,opened[cols]];goal=np.r_[np.zeros(3),held[36+cols]]
    limits=planning_bounds(model,[names[29+j] for j in cols])
    lo=np.r_[np.minimum(-.06,np.asarray(offset)-.03),np.maximum(limits[:,0],np.minimum(start[3:],goal[3:])-.25)]
    hi=np.r_[np.maximum([.06,.06,.09],np.asarray(offset)+.03),np.minimum(limits[:,1],np.maximum(start[3:],goal[3:])+.25)]
    hand=np.unique(np.concatenate(list(model.hands[side].values())))
    bodies={int(model.m.geom_bodyid[g]) for g in hand}
    contact_reference=model.clip.get('measured_loaded_contact_reference')
    envelope=float(contact_reference['maximum_nominal_load_contact_m']) if contact_reference else 0.
    assert 0<=envelope<=.001
    source_faces={};hand_set=set(map(int,hand));object_set=set(map(int,model.object_geoms))
    if envelope:
        model.pose(held,obj,names)
        for c in model.d.contact:
            a,b=int(c.geom1),int(c.geom2)
            if a in object_set and b in hand_set:a,b=b,a
            if a in hand_set and b in object_set and c.dist<0:
                normal=np.array(c.frame[:3])*(1 if int(c.geom1)==a else -1)
                source_faces.setdefault((a,b),[]).append(normal)
    model.pose(held,obj,names,collisions=False)
    wrist=model.m.body(side+'_wrist_yaw_link').id
    origin=model.R@model.d.xpos[wrist]+model.t
    hand_radius=max(float(np.linalg.norm(model.d.geom_xpos[g]-model.d.xpos[wrist])+model.m.geom_rbound[g]) for g in hand)
    def pose(v):
        finger_start=len(v)-len(cols)
        q=wrist_pose(held,origin,v[:3],v[3:6] if finger_start==6 else np.zeros(3));q[36+cols]=v[finger_start:]
        model.pose(q,obj,names)
    rejections={}
    def reject(reason):
        rejections[reason]=rejections.get(reason,0)+1
        return False
    def valid(v):
        pose(v)
        gap=model.gaps(hand)['gap_m']
        if not envelope and gap<.00005:return reject('positive clearance')
        if envelope and gap<0:
            if gap < -envelope:return reject('measured load envelope')
            # Contact may slide during closure, but it must stay on an
            # observed source face. Reject another rail or the opposite side
            # of a thin wall instead of allowing a contact-envelope shortcut.
            for c in model.d.contact:
                a,b=int(c.geom1),int(c.geom2)
                if a in object_set and b in hand_set:a,b=b,a
                if a not in hand_set or b not in object_set or c.dist>=0:continue
                normal=np.array(c.frame[:3])*(1 if int(c.geom1)==a else -1)
                if (a,b) not in source_faces:return reject('new compressed geometry pair')
                if max(normal@n for n in source_faces[a,b])<.8:return reject('opposite compressed face')
        # Native model exclusions remain authoritative for adjacent links.
        for contact in model.d.contact:
            if contact.dist<-.000001 and all(int(model.m.geom_bodyid[g]) in bodies for g in [contact.geom1,contact.geom2]):return reject('hand self contact')
        return True
    def clearance(v):
        pose(v)
        # Each digit's object gap supplies a local numerical gradient. The
        # source-face validator independently rejects opposite/new-rail contact
        # and every saved interpolation; these margins never grant approval.
        gaps=[model.gaps(g)['gap_m']+envelope for g in model.hands[side].values() if len(g)]
        self_gap=min([float(c.dist)+1.e-6 for c in model.d.contact if all(int(model.m.geom_bodyid[g]) in bodies for g in [c.geom1,c.geom2])]+[.01])
        return np.r_[gaps,self_gap]
    scale=np.r_[np.full(3,.06),np.full(len(cols),.6)];failed_fixed=None;finger_start=3
    try:path,evidence=connect(start,goal,valid,lo,hi,scale)
    except ValueError as error:
        failed_fixed=str(error);finger_start=6
        start=np.r_[start[:3],np.zeros(3),start[3:]];goal=np.r_[goal[:3],np.zeros(3),goal[3:]]
        # The cheap 6/9 cm box is not an embodiment-independent reach bound.
        # Give a long hand room to pass above/outside a rim in the fallback.
        # Keep the downward bound: this is not a route under a supported prop.
        span=max(.09,1.1*hand_radius)
        lo=np.r_[np.minimum(lo[:2],-span),lo[2],np.full(3,-.6),lo[3:]]
        hi=np.r_[np.maximum(hi[:3],span),np.full(3,.6),hi[3:]]
        scale=np.r_[np.full(3,.06),np.full(3,.4),np.full(len(cols),.6)]
        path,escape=contact_escape(start,goal,valid,clearance,lo,hi,scale) if envelope else (None,None)
        if path is None:
            import json
            probes=[]
            for size in [1.e-5,.001,.01]:
                before=rejections.copy();clear=[]
                for j in range(len(goal)):
                    for sign in [-1.,1.]:
                        v=goal.copy();v[j]+=sign*scale[j]*size
                        if np.all(v>=lo) and np.all(v<=hi) and valid(v):clear.append([j,int(sign)])
                probes.append(dict(normalized_step=size,clear_coordinate_directions=clear,rejections={k:v-before.get(k,0) for k,v in rejections.items()}))
            print('ACQUISITION_ENDPOINT_DIAGNOSTIC',json.dumps(dict(side=side,escape=escape,goal_coordinate_probes=probes)),flush=True)
            try:path,evidence=connect(start,goal,valid,lo,hi,scale,seed=301231)
            except AcquisitionPlanningFailure as error:
                left=np.array(error.evidence['start_frontier_path']);right=np.array(error.evidence['goal_frontier_path'])
                groups=[[2],[0,1],list(range(3,finger_start)),list(range(finger_start,len(goal)))];groups=[g for g in groups if g]
                bridge,ordered_report=ordered_bridge(left[-1],right[-1],valid,scale,groups)
                if bridge is None:
                    bridge,bridge_report=contact_escape(left[-1],right[-1],valid,clearance,lo,hi,scale)
                    bridge_report['ordered_bridge']=ordered_report
                else:bridge_report=ordered_report
                if bridge is not None:
                    path=np.vstack([left[:-1],bridge,right[-2::-1]])
                    evidence=dict(method='Sparse-contact RRT with constrained nearest-frontier bridge',rrt=error.evidence,bridge=bridge_report)
                else:
                    error.evidence.update(failed_contact_escape=escape,failed_frontier_bridge=bridge_report,goal_coordinate_probes=probes,side=side,finger_start_column=finger_start,sampling_scale=scale.tolist());raise
            evidence['failed_contact_escape']=escape
        else:evidence=escape
    dense=sample(path,np.linspace(0.,1.,1001),scale);assert all(valid(v) for v in dense)
    change=np.diff(dense,axis=0)*1000
    seconds=max(float(abs(change[:,finger_start:]).max())/2.3,float(np.linalg.norm(change[:,:3],axis=1).max())/.4,.35)
    if finger_start==6:seconds=max(seconds,float(np.linalg.norm(change[:,3:6],axis=1).max())/3.)
    evidence.update(finger_start_column=finger_start,sampling_scale=scale.tolist(),wrist_rotation_enabled=finger_start==6,fixed_orientation_failure=failed_fixed,wrist_rotation_coordinates='World-axis rotvec about measured wrist, transported in object frame; endpoints unchanged',maximum_wrist_rotation_component_rad=.6 if finger_start==6 else 0.,diagnostic_root_transform_only=True,hand_geometry_radius_m=hand_radius,fallback_translation_extent_derived_from_hand_geometry=True,query_scope='Selected hand/object and hand/self only; complete collider masks restored before returning',full_scene_body_ik_and_native_checks_unchanged=True)
    evidence.update(side=side,waypoints=path.tolist(),finger_columns=cols.tolist(),bounds_lower=lo.tolist(),bounds_upper=hi.tolist(),minimum_duration_s=seconds,physical_geometry_only=True,minimum_hand_object_gap_m=.00005,body_ik_and_native_replay_required=True,interpolation='Piecewise quintic with zero velocity and acceleration at checked waypoints')
    if contact_reference:evidence.update(method='Contact-aware '+evidence['method'],minimum_hand_object_gap_m=-envelope,minimum_gap_away_from_compressed_source_faces_m=0.,measured_source_face_contact_envelope_m=envelope,source_contact_face_normal_minimum_dot=.8,source_contact_geom_pairs=[[model.m.geom(a).name,model.m.geom(b).name] for a,b in source_faces],opposite_face_or_new_rail_contact_rejected=True,native_physics_and_final_gates_unchanged=True)
    return path,cols,evidence
