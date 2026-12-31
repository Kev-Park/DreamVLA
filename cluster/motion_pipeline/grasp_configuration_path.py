"""Bounded configuration-space acquisition between attributed hand endpoints.

Plan wrist translation and physical finger joints together. Clear endpoints do
not imply their coupled interpolation can pass a rail or lattice post. This
hand/object path is an IK target proposal, never full-body or native approval.
"""
import numpy as np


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
        distance=np.linalg.norm(delta/scale);next_=A[near]+delta*min(1.,.35/max(distance,1.e-12))
        if not edge(A[near],next_):return None,False
        points.append(next_);parents.append(near)
        return len(points)-1,distance<=.35
    def chain(tree,index):
        points,parents=tree;out=[]
        while index>=0:out.append(points[index]);index=parents[index]
        return out[::-1]
    for iteration in range(budget):
        side=iteration%2;other=1-side
        if rng.random()<.25:target=trees[other][0][int(rng.integers(len(trees[other][0])))]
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
    raise ValueError(f'No clear bounded acquisition path after {budget} RRT iterations and {checks} checks')


def sample(path,progress):
    """C2 stops at checked segment ends; no unchecked corner smoothing."""
    # Constant normalized arc speed would still kink at a corner. Separate
    # quintic segments have zero first/second derivatives at every endpoint.
    scale=np.r_[np.full(3,.06),np.full(path.shape[1]-3,.6)]
    distance=np.linalg.norm(np.diff(path,axis=0)/scale,axis=1)
    keep=np.r_[True,distance>1.e-10];path=path[keep]
    distance=np.linalg.norm(np.diff(path,axis=0)/scale,axis=1)
    knots=np.r_[0.,np.cumsum(distance)];knots/=knots[-1]
    p=np.clip(np.asarray(progress),0.,1.);i=np.minimum(np.searchsorted(knots,p,side='right')-1,len(path)-2);i=np.maximum(i,0)
    u=(p-knots[i])/(knots[i+1]-knots[i]);u=u**3*(10+u*(-15+6*u))
    return (1-u[:,None])*path[i]+u[:,None]*path[i+1]


def plan(model,held,obj,names,side,opened,offset):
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
    def valid(v):
        q=held.copy();q[:3]+=v[:3];q[36+cols]=v[3:]
        model.pose(q,obj,names)
        gap=model.gaps(hand)['gap_m']
        if not envelope and gap<.00005:return False
        if envelope and gap<0:
            if gap < -envelope:return False
            # Contact may slide during closure, but it must stay on an
            # observed source face. Reject another rail or the opposite side
            # of a thin wall instead of allowing a contact-envelope shortcut.
            for c in model.d.contact:
                a,b=int(c.geom1),int(c.geom2)
                if a in object_set and b in hand_set:a,b=b,a
                if a not in hand_set or b not in object_set or c.dist>=0:continue
                normal=np.array(c.frame[:3])*(1 if int(c.geom1)==a else -1)
                if (a,b) not in source_faces or max(normal@n for n in source_faces[a,b])<.8:return False
        # Native model exclusions remain authoritative for adjacent links.
        for contact in model.d.contact:
            if contact.dist<-.000001 and all(int(model.m.geom_bodyid[g]) in bodies for g in [contact.geom1,contact.geom2]):return False
        return True
    path,evidence=connect(start,goal,valid,lo,hi,np.r_[np.full(3,.06),np.full(len(cols),.6)])
    dense=sample(path,np.linspace(0.,1.,1001));assert all(valid(v) for v in dense)
    change=np.diff(dense,axis=0)*1000
    seconds=max(float(abs(change[:,3:]).max())/2.3,float(np.linalg.norm(change[:,:3],axis=1).max())/.4,.35)
    evidence.update(side=side,waypoints=path.tolist(),finger_columns=cols.tolist(),bounds_lower=lo.tolist(),bounds_upper=hi.tolist(),minimum_duration_s=seconds,physical_geometry_only=True,minimum_hand_object_gap_m=.00005,body_ik_and_native_replay_required=True,interpolation='Piecewise quintic with zero velocity and acceleration at checked waypoints')
    if contact_reference:evidence.update(method='Contact-aware '+evidence['method'],minimum_hand_object_gap_m=-envelope,minimum_gap_away_from_compressed_source_faces_m=0.,measured_source_face_contact_envelope_m=envelope,source_contact_face_normal_minimum_dot=.8,source_contact_geom_pairs=[[model.m.geom(a).name,model.m.geom(b).name] for a,b in source_faces],opposite_face_or_new_rail_contact_rejected=True,native_physics_and_final_gates_unchanged=True)
    return path,cols,evidence
