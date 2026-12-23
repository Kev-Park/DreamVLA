"""Object-relative normal refinement of an existing audited DreamControl grasp.

The parent includes a fixed root, calibrated object and timed hold. Only the
task arm(s) and fingers can change. All forces here are optimization proxies.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import nnls

from . import grasp
from .spec import digest
from .source_view import compare


def driver():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--over-edge',action='store_true',help='Also test an earlier approach above the tabletop')
    a=p.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import review_world_motion as rw
    parent=a.parent.resolve()
    old=grasp.read(parent/'report.json')
    assert old['complete'] and old['clip']==parent.name and 'contact_interval' in old
    def file(name):
        f,=[Path(k) for k in old['input_sha256'] if k.endswith('/'+name)]
        if digest(f)!=old['input_sha256'][str(f)]:
            raise ValueError('Input changed '+name)
        return f
    args=dict(scene=file('scene.xml').parent,replay=file('replay_receipt.json'),
              registration=file('audit.json'),holosoma=file('dreamcontrol_motion.npz'),
              human_view=file('view_inputs.npz'),object=file('object_world.npz'),
              association=file('association.json'),video=file(old['clip']+'.mov'),
              parent=parent,hands=list(old['hands']),mode='grasp',normal_pass=True,
              over_edge=a.over_edge)
    with np.load(parent/'object_world.npz') as o,np.load(args['object']) as ref:
        for k in ('time','position','quaternion_wxyz'):
            np.testing.assert_array_equal(o[k],ref[k])
    a.output.mkdir(parents=True,exist_ok=False)
    rw.run(old['clip'],a.output,args)


def normalized(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-10)


def opposition(points,normals):
    """For each hand direct the thumb at the centroid of the other two contacts."""
    p=points.reshape(-1,3,3)
    n=normals.reshape(-1,3,3)
    axis=normalized(.5*(p[:,1]+p[:,2])-p[:,0])
    opposing=.5*(n[:,1]+n[:,2])
    return np.concatenate([n[:,0]-axis,opposing+axis,n[:,0]+opposing],axis=1).ravel()


def force_map(points,normals,mu,scale):
    """Friction pyramid in scene coordinates. Points are relative to the COM."""
    up=np.zeros_like(normals)
    up[:,2]=1
    up[abs(normals[:,2])>.9]=[1,0,0]
    t=normalized(np.cross(normals,up))
    u=np.cross(normals,t)
    force=normals[:,None]+mu[:,None,None]*np.stack([t,-t,u,-u],axis=1)
    torque=np.cross(points[:,None],force)/scale
    return np.concatenate([force,torque],axis=2).reshape(-1,6).T


def normal_loss(z,mu,up,scale,axial=False):
    """Fit nonnegative contact loads, then linearize at fixed loads.

    The slower independent static check still enforces exact balance and force
    budgets. The solve here uses a reduced friction cone for extra margin.
    """
    def matrix(a):
        return force_map(a[:,1:4],a[:,4:],.85*mu,scale)
    B=matrix(z)
    target=np.r_[up,0.,0.,0.]
    weights=nnls(np.vstack([B,.025*np.eye(B.shape[1])]),
                 np.r_[target,np.zeros(B.shape[1])],maxiter=300)[0]
    def residual(a):
        gaps=a[:,0]
        # A bottle grasp needs the thumb at a height spanned by the fingers.
        # Bias toward the nearest opposing digit while retaining load sharing.
        height=[]
        if axial:
            h=a[:,1:4]@up
            height=[105*(h[0]-.12*h[1]-.88*h[2])]
        return np.r_[1800*(gaps-.0004),4800*np.minimum(0.,gaps-.00015),
                     1.4*opposition(a[:,1:4],a[:,4:]),8.*(matrix(a)@weights-target),height]
    return residual


def witness(s,a,b):
    pts=np.empty(6)
    gap=s.mj.mj_geomDistance(s.m,s.d,a,b,.015,pts)
    if gap>=.015 or abs(gap)<1.e-9:return None
    n=pts[3:]-pts[:3]
    if abs(np.linalg.norm(n)-abs(gap))>1.e-6:return None
    n/=gap
    if n@(s.d.geom_xpos[b]-s.d.geom_xpos[a])<0:n=-n
    return np.r_[gap,.5*(pts[3:]+pts[:3])-s.d.xipos[s.m.body('demo_object').id],n]


def contacts(s,grips):
    """Use one closest primitive per finger. Do not multiply seam contacts."""
    pairs=[]
    data=[]
    for g in grips:
        for group in g.groups[:3]:
            best=.009
            pick=None
            for a in group:
                lower=np.linalg.norm(s.d.geom_xpos[s.obj]-s.d.geom_xpos[a],axis=1)
                lower-=s.m.geom_rbound[s.obj]+s.m.geom_rbound[a]
                for j in np.argsort(lower):
                    if lower[j]>=best:break
                    b=s.obj[j]
                    v=witness(s,a,b)
                    if v is not None and v[0]<best:
                        pick=(a,b,v)
                        best=v[0]
            if pick is None:return None
            a,b,v=pick
            pairs.append((a,b))
            data.append(v)
    return pairs,np.array(data)


def linearize(s,grips,x,i,cols):
    """Freeze nearest features for one derivative. Reassociate at each iterate."""
    item=contacts(s,grips)
    if item is None:return None
    pairs,z=item
    mu=np.array([min(.5,s.m.geom_friction[a,0],s.m.geom_friction[b,0]) for a,b in pairs])
    fn=normal_loss(z,mu,s.R[2],.045 if len(grips)==1 else .14,s.axial)
    r=fn(z)
    J=np.zeros((len(r),len(cols)))
    # Compute the Jacobian of the small residual in the contact frame first.
    A=np.zeros((len(r),z.size))
    for k in range(z.size):
        probe=z.copy()
        probe.flat[k]+=1.e-6
        A[:,k]=(fn(probe)-r)*1.e6
    h=.00012
    for j,col in enumerate(cols):
        row=x[i].copy()
        row[col]+=h
        s.set_pose(row,i)
        s.mj.mj_fwdPosition(s.m,s.d)
        dz=np.zeros_like(z)
        first=3*(j//14)
        for k in range(first,first+3):
            v=witness(s,*pairs[k])
            if v is None:continue
            dz[k]=(v-z[k])/h
            # Handle nonsmooth feature switches at sharp edges.
            if np.linalg.norm(dz[k,4:])>50. or np.linalg.norm(dz[k,1:4])>3.:
                dz[k,1:]=0.
        J[:,j]=A@dz.ravel()
    s.pose(x,i,0)
    return J,r


def safe_step(s,base,target,begin,end):
    """Restore the parent locally at any unresolved 240 Hz collision."""
    step=target-base
    weight=np.ones(s.N)
    for trial in range(9):
        x=base+weight[:,None]*step
        hits=s.scan(x,8,max(0,begin-1),min(s.N,end+1))
        if not hits:return x
        mask=np.zeros(s.N)
        for t,*_ in hits:
            mask[int(t):int(t)+2]=1.
        reduction=gaussian_filter1d(maximum_filter1d(mask,11),1.8)
        weight*=1.-reduction*(.6 if trial<5 else 1.)
        weight[weight<.001]=0.
    return base.copy()


def optimize(s,grips,base):
    from locality_ik import temporal_cost,increment
    a,b=grips[0].start,grips[0].end
    left,right=max(1,a-15),min(s.N,b+16)
    ids=np.concatenate([np.r_[g.arm,g.fid] for g in grips])
    cols=s.m.jnt_qposadr[ids]
    s.dofs=s.m.jnt_dofadr[ids]
    n=right-left
    D,J=temporal_cost(n)
    lo,hi=s.m.jnt_range[ids].T
    w=np.tile([240.,240,240,110,30,30,30,5,5,5,5,5,5,5],len(grips))
    bounds=np.tile([.045,.045,.045,.08,.17,.17,.17]+[.32]*7,len(grips))
    if s.axial:
        bounds=np.array([.18,.18,.18,.24,.70,.70,.70]+[.85]*7)
        w*=.20
    prior=base[left:right,cols]
    x=base.copy()
    for it in range(32 if s.axial else 9):
        pose=x[left:right,cols]
        rhs=-((D+J)@(pose-prior))*w
        H=np.tile(np.diag(.5*w+3.),(n,1,1))
        costs=[]
        for i in range(a,b+1):
            s.pose(x,i,0)
            r=i-left
            line=linearize(s,grips,x,i,cols)
            if line is not None:
                A,v=line
                H[r]+=A.T@A
                rhs[r]-=A.T@v
                costs.append(np.linalg.norm(v))
            for (u,v),(depth,p,normal) in s.contacts().items():
                grad=normal@(s.jac(int(s.m.geom_bodyid[v]),p)-s.jac(int(s.m.geom_bodyid[u]),p))
                H[r]+=4.e7*np.outer(grad,grad)
                rhs[r]+=4.e7*grad*(depth+.0002)
        delta=increment(H,rhs,D+J,w,np.maximum(lo,prior-bounds)-pose,np.minimum(hi,prior+bounds)-pose)
        if s.axial:
            # A single joint near its limit must not shrink the step of every
            # other pose. Share the trust region over neighboring poses only.
            size=maximum_filter1d(np.max(abs(delta),axis=1),9)
            scale=np.minimum(.65,.056/np.maximum(size,1e-8))
            x[left:right,cols]=pose+delta*scale[:,None]
        else:
            x[left:right,cols]=pose+delta*min(.66,.075/max(1.e-8,np.max(abs(delta))))
        print('NORMAL',it,len(costs),round(float(np.median(costs)),4) if costs else None,flush=True)
    # After reaching the new grasp, recover submillimetre gaps without
    # allowing a large normal change. Never accept a new collision.
    if s.axial:
        grasp.project_pads(s,grips,x,polish=True)
        # Linear interpolation back to the parent can push a fingertip
        # through the cylinder. First separate the new pose in its own frame.
        s.kernel=np.linalg.inv(sum(temporal_cost(s.N)))
        s.pull=np.ones(s.N)
        for stride in (1,8):
            for iteration in range(8):
                if not s.separate(x,stride,iteration+10):break
        if s.scan(x,8):
            # A full separation step can alternate between the two sides
            # of a narrow cylinder. Dampen corrections before any fallback.
            for stride,count in ((1,18),(8,28)):
                for iteration in range(count):
                    before=x.copy()
                    if not s.separate(x,stride,iteration+10):break
                    x[:]=before+.29*(x-before)
            if not s.scan(x,8):
                s.centered=True
                x=grasp.tighten(s,grips,x)
        keep=x[:,cols].copy()
        x[:]=base
        x[:,cols]=keep
    if len(grips)==2:
        # Leave a stable rail grasp alone away from the failing interval.
        focus=np.zeros(s.N)
        for i in range(a,b+1):
            s.pose(base,i,0)
            focus[i]=float(not grasp.wrench(s,grips)[0])
        strength=gaussian_filter1d(maximum_filter1d(focus,9),2.)
        x=base+strength[:,None]*(x-base)
    return safe_step(s,base,x,0,s.N)

def trace(s,g,x,begin,end):
    rows=[]
    for i in range(begin,end+1):
        s.pose(x,i,0)
        rows.append((s.R@(s.d.xpos[g.wrist]-g.path[i])).tolist())
    p=np.array(rows)
    return dict(start=begin,end=end,wrist_rel_world_m=rows,
                length_m=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()),
                peak_speed=float(30*np.linalg.norm(np.diff(p,axis=0),axis=1).max()))


def over_edge(s,g,x):
    """Test a smooth flexion arc above the edge before the closing motion."""
    a=g.start
    left=max(1,a-103)
    right=a-6
    cols=np.r_[g.ac,g.fc]
    pitch=s.m.jnt_qposadr[s.m.joint(g.side+'_shoulder_pitch_joint').id]
    elbow=s.m.jnt_qposadr[s.m.joint(g.side+'_elbow_joint').id]
    lo,hi=s.m.jnt_range[np.r_[g.arm,g.fid]].T
    old=trace(s,g,x,left,a)
    best=old['length_m']
    chosen=x
    info=dict(parent=old,tested=0,clear=0)
    # Blend from the recorded early reach directly into the open hand, so
    # the previously repaired lateral excursion cannot seed this segment.
    from locality_ik import temporal_cost
    s.kernel=np.linalg.inv(sum(temporal_cost(s.N)))
    s.pull=np.ones(s.N)
    pool=[]
    for length in (57,76,89):
        for shoulder,flex in ((.20,-.35),(.35,-.35),(.16,0.),(.0,-.5),(.1,-.75),(.26,-.08)):
            q=x.copy()
            t=np.clip((np.arange(s.N)-left)/length,0.,1.)
            blend=grasp.ramp(t)
            early=grasp.ramp((np.arange(s.N)-left)/16.)
            close=grasp.ramp((np.arange(s.N)-right+10)/10.)
            weight=(early*(1.-close))[:,None]
            interp=(1.-blend[:,None])*x[left,cols]+blend[:,None]*x[right,cols]
            q[:,cols]+=weight*(interp-q[:,cols])
            lift=16*(t*(1-t))**2*(1.-close)
            q[:,pitch]-=shoulder*lift
            q[:,elbow]+=flex*lift
            q[:,cols]=np.clip(q[:,cols],lo,hi)
            info['tested']+=1
            hits=s.scan(q,1,left,right+1)
            new=trace(s,g,q,left,a)
            depth=max([h[1] for h in hits]+[0.])
            rank=new['length_m']+depth*10+.001*len(hits)+.08*new['peak_speed']
            pool.append((rank,q,length,shoulder,flex,depth))
    for rank,q,length,shoulder,flex,depth in sorted(pool,key=lambda z:z[0])[:6]:
        for stride in (1,8):
            for k in range(10):
                if not s.separate(q,stride,k+10):break
        # Enforce the frozen grasp and torso, including other joints that
        # might be touched by a general robot separation routine.
        mix=grasp.ramp((np.arange(s.N)-left)/9.)*grasp.ramp((a-np.arange(s.N))/7.)
        path=x.copy()
        path[:,cols]+=mix[:,None]*(q[:,cols]-x[:,cols])
        new=trace(s,g,path,left,a)
        hits=s.scan(path,8,left-1,a+1)
        print('ARC',length,shoulder,flex,depth,new['length_m'],new['peak_speed'],len(hits),flush=True)
        if hits or new['length_m']>=best or new['peak_speed']>old['peak_speed']:continue
        chosen=path
        best=new['length_m']
        info['clear']+=1
        info.update(length=length,shoulder=shoulder,elbow=flex)
    info['candidate']=trace(s,g,chosen,left,a)
    print('APPROACH',info['clear'],old['length_m'],best,flush=True)
    return chosen,info


def normal_stats(s,grips,x,moving):
    rows=[]
    for i in np.flatnonzero(moving):
        s.pose(x,i,0)
        view=contacts(s,grips)
        if view is None:continue
        _,z=view
        n=z[:,4:].reshape(-1,3,3)
        dot=np.sum(n[:,0]*normalized(-n[:,1]-n[:,2]),axis=1)
        error=np.degrees(np.arccos(dot.clip(-1,1)))
        rows.append(dict(frame=int(i),opposition_deg=error.tolist(),points_com_m=z[:,1:4].tolist(),
                         normals=z[:,4:].tolist(),gaps_m=z[:,0].tolist()))
    return dict(frames=rows,median_deg=float(np.median([max(r['opposition_deg']) for r in rows])) if rows else None)


def refine(inputs,s,dest,meta,save,review,camera,track,moving):
    from locality_ik import __file__ as solver
    parent=inputs['parent']
    old=grasp.read(parent/'report.json')
    for f in [Path(__file__),Path(grasp.__file__),Path(solver)]+[parent/name for name in
            ('refined.npz','report.json','grasp.json','refined.mp4','refined.jpg','object_world.npz')]:
        meta['input_sha256'][str(f)]=digest(f)
    meta.update(parent=str(parent),complete=False,executable=False,method='Surface normal refinement',
                hands=old['hands'],contact_interval=old['contact_interval'],static_test=old['static_test'],
                source='Fixed approved scene, recorded object and previous G1 grip',mass_kg=old['mass_kg'])
    save()
    grips=[grasp.Grip(s,side,*old['contact_interval']) for side in s.active]
    g=grips[0]
    s.axial=bool(len(grips)==1 and track[g.start,2]-s.parent[g.start,2]<-.30)
    meta['axial_balance']=s.axial
    if s.scan(s.parent,8):raise ValueError('Parent collision')
    x=optimize(s,grips,s.parent)
    if inputs['over_edge']:
        assert len(grips)==1
        x,meta['approach']=over_edge(s,grips[0],x)
    save()
    np.testing.assert_array_equal(x[:,:22],s.parent[:,:22])
    assert np.isfinite(x).all()
    result=dict(comparison=s.compare(x,camera))
    normal={}
    for key,q in [('parent',s.parent),('refined',x)]:
        item=grasp.audit(s,grips,q,moving)
        item['collision_240hz']=s.stats(s.scan(q,8))
        item['support_range_m']=s.frame_support(q)
        result[key]=item
        normal[key]=normal_stats(s,grips,q,moving)
        print('CHECK',key,item['summary'],'collision',item['collision_240hz']['peak_m'],
              'degrees',normal[key]['median_deg'],flush=True)
    if result['parent']['summary']!=grasp.read(parent/'grasp.json')['refined']['summary']:
        raise ValueError('Repeated parent audit changed')
    for name,doc in [('grasp',result),('normals',normal),
                     ('source_view',compare(s.m,inputs['human_view'],camera,s.parent,x,1220,960))]:
        (dest/(name+'.json')).write_text(json.dumps(doc,allow_nan=False))
    shutil.copyfile(inputs['object'],dest/'object_world.npz')
    for ext in ('npz','mp4','jpg'):
        shutil.copyfile(parent/('refined.'+ext),dest/('parent.'+ext))
    meta['stages']['parent']=old['stages']['refined']
    review('refined',x)
    for path,sha in meta['input_sha256'].items():
        if digest(path)!=sha:raise ValueError('Input changed: '+path)
    meta['complete']=True
    save()


if __name__=='__main__':
    driver()
