"""Synthesize object-relative DreamControl grips independently of human fingers.

Inputs are frozen scene, calibrated object and audited robot kinematics. Solve
hands, arms, then trunk. Preserve stance during hip pivots. No simulation.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from .kinematic import moving_frames
from .spec import digest


def read(f):
    return json.loads(f.read_text())


def unit(v):
    length=np.linalg.norm(v)
    if length < 1e-8:
        raise ValueError('Degenerate grasp axis')
    return v/length


def turn(axis,theta):
    return Rot.from_rotvec(axis*theta).as_matrix()


def shortlist(choices):
    """Keep a low-tilt fallback even when the sweep excludes zero tilt."""
    if not choices:
        raise ValueError('Empty grasp search')
    best=sorted(choices,key=lambda c:c[0])
    extra=min(range(len(best)),key=lambda i:abs(best[i][6]))
    return best[:4]+([best[extra]] if extra>=4 else [])


def driver():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source_audit',type=Path)
    p.add_argument('association',type=Path)
    p.add_argument('video',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--probe',action='store_true')
    p.add_argument('--retry-from',type=Path,help='Completed grip audit with missed contacts on this same source')
    p.add_argument('--grip',choices=('reach','centered','balanced'),default='reach',
                   help='Compare reach, centered grip and reduced wrist tilt on floor approaches')
    a=p.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import review_world_motion as rw
    audit=read(a.source_audit)
    paths=[Path(k) for k in audit['input_sha256']]
    for f in paths:
        if digest(f)!=audit['input_sha256'][str(f)]:
            raise ValueError(f'Changed source {f}')
    parent,=[f.parent for f in paths if f.name=='refined.npz' and (f.parent/'repair.json').is_file()]
    doc=read(parent/'report.json')
    def get(name):
        f,=[Path(k) for k in doc['input_sha256'] if k.endswith('/'+name)]
        assert digest(f)==doc['input_sha256'][str(f)]
        return f
    view,=[f for f in paths if f.name=='view_inputs.npz']
    active=[side for side,c in read(parent/'repair.json')['contact_recovery'].items() if c['task_hand']]
    assert doc['clip']==audit['clip']==read(a.association)['clip']
    assert get('association.json').samefile(a.association)
    assert len(active) in (1,2) and doc['complete']
    x=dict(scene=get('scene.xml').parent,replay=get('replay_receipt.json'),registration=get('audit.json'),
           holosoma=get('dreamcontrol_motion.npz'),human_view=view,object=parent/'object_world.npz',
           video=a.video,association=a.association,parent=parent,hands=active,mode='grasp',probe=a.probe,
           retry=a.retry_from,grip=a.grip)
    a.output.mkdir(parents=True,exist_ok=False)
    rw.run(doc['clip'],a.output,x)


def frame(m,d,body):
    return d.xpos[body].copy(),d.xmat[body].reshape(3,3).copy()


class Grip:
    digits=('thumb','middle','index')

    def __init__(self,solver,side,start,end):
        self.s=solver
        self.mj=solver.mj
        m,d=self.m,self.d=solver.m,solver.d
        self.side=side
        self.sign=1 if side=='right' else -1
        self.arm=solver.arm_ids(side)
        self.fid=np.array([j for j,n in enumerate(solver.names) if n.startswith(side+'_hand_')])
        assert len(self.fid)==len(self.arm)==7
        self.ac=m.jnt_qposadr[self.arm]
        self.fc=m.jnt_qposadr[self.fid]
        self.wrist=m.body(side+'_wrist_yaw_link').id
        self.shoulder=m.body(side+'_shoulder_pitch_link').id
        self.start=start
        self.end=end
        self.oid=m.body('demo_object').id
        self.mc=m.body_mocapid[self.oid]
        self.obj=solver.obj
        self.hand=solver.hand[side]
        self.groups=[]
        for group in self.digits:
            self.groups.append([j for j in self.hand if '_'+group+'_' in solver.body(j)])
        self.groups.append([j for j in self.hand if not any(j in ids for ids in self.groups)])
        self.tip=np.array([next(g for g in ids if solver.body(g).endswith('_2_link' if i==0 else '_1_link'))
                           for i,ids in enumerate(self.groups[:3])])
        self.palm_ids=np.array(self.hand)
        self.crate=len(solver.active)==2
        solver.pose(solver.parent,start,0)
        self.o,self.B=frame(m,d,self.oid)
        self.rel=(d.xpos[self.shoulder]-self.o)@self.B
        self.path=solver.track[:,:3]
        self.up=np.array([0.,0.,1.])
        if self.crate:
            across=(d.xpos[m.body('left_shoulder_pitch_link').id]-d.xpos[m.body('right_shoulder_pitch_link').id])@self.B
            k=np.argmax(abs(across[:2]))
            self.inward=np.eye(3)[k]*np.sign(across[k])*self.sign
            self.rail=max((int(g) for g in self.obj if m.geom_size[g,1-k]>.06 and
                            m.geom_pos[g]@self.inward<-.05),key=lambda g:m.geom_pos[g,2])
            self.center=m.geom_pos[self.rail].copy()
            self.axis=unit(np.cross(self.inward,self.up))
            self.length=m.geom_size[self.rail,1-k]
        else:
            if all(m.geom_type[j]==self.mj.mjtGeom.mjGEOM_CYLINDER for j in self.obj):
                j=max(self.obj,key=lambda j:m.geom_size[j,1])
                self.axis=self.B.T@d.geom_xmat[j].reshape(3,3)[:,2]
                self.center=m.geom_pos[j].copy()
            else:
                a,b=[(d.geom_xpos[m.geom('fitted_bottle_frustum_'+str(i)).id]-self.o)@self.B for i in (0,39)]
                self.axis=unit(b-a)
                self.center=(a+b)/2
            radial=self.center-self.rel
            self.inward=unit(radial-self.axis*(radial@self.axis))
        self.arms=set(self.arm.tolist())
        self.sample=np.unique(np.linspace(start,end,9,dtype=int))
        print(side,'shoulder',self.rel.round(3),'center',self.center.round(3),'axis',self.axis.round(3),
              'inward',self.inward.round(3),flush=True)

    def basis(self,angle,flip=1):
        if self.crate:
            x=turn(self.axis,angle)@(-self.up)
            y=turn(self.axis,angle)@self.inward*self.sign
        else:
            x=turn(self.axis,angle)@self.inward
            y=np.cross(self.axis*flip,x)
        return np.column_stack([x,y,np.cross(x,y)])

    def distances(self):
        m,d=self.m,self.d
        ids=self.palm_ids
        bounds=np.linalg.norm(d.geom_xpos[ids,None]-d.geom_xpos[self.obj],axis=2)
        bounds-=m.geom_rbound[ids,None]+m.geom_rbound[self.obj]
        gaps=np.full(len(ids),.35)
        for i,j in enumerate(ids):
            for k in np.argsort(bounds[i]):
                if bounds[i,k]>gaps[i]:
                    break
                gaps[i]=min(gaps[i],self.mj.mj_geomDistance(m,d,j,self.obj[k],.35,None))
        return gaps

    def shape(self,basis,location):
        """Fit the three digits on opposite sides in an isolated wrist frame."""
        m,d=self.m,self.d
        self.s.pose(self.s.parent,self.start,0)
        W,U=frame(m,d,self.wrist)
        V=U@basis.T
        d.mocap_quat[self.mc]=Rot.from_matrix(V).as_quat()[[3,0,1,2]]
        sign=self.sign
        seed=np.array([0.,-.38,-.86,1.12,.74,1.12,.74]) if self.crate else np.array([0.,.02,-.93,.52,1.24,.52,1.24])
        seed[1:]*=sign
        start=np.r_[([.136,.055] if self.crate else [.121,.061]),seed]
        lo,hi=m.jnt_range[self.fid].T
        lower,upper=np.r_[.092,.025,lo],np.r_[.169,.097,hi]
        indices=[self.hand.index(j) for j in self.tip]
        def residual(v,show=False):
            c=np.array([v[0],v[1]*sign,0])
            d.qpos[self.fc]=v[2:]
            d.mocap_pos[self.mc]=W+U@c-V@location
            self.mj.mj_fwdPosition(m,d)
            g=self.distances()
            xyz=(d.geom_xpos[self.tip]-W)@U-c
            # Thumb and opposing fingers must straddle the section, including
            # the curved pads. Keep thumb on the medial side of a crate rail.
            if self.crate:
                target=np.array([[.004,.026],[.008,-.026],[.008,-.026]])
            else:
                target=np.array([[-.041,.025],[.044,.022],[.044,.022]])
            xyz[:,1]*=sign
            bias=(xyz[:,:2]-target).ravel()
            return np.r_[np.minimum(0,g-.00021)*6000,(g[indices]-.00044)*1450,
                         bias*24,(v-start)*np.r_[12,12,np.ones(7)*.18]]
        fit=least_squares(residual,start,bounds=(lower,upper),max_nfev=42,diff_step=1e-4)
        if fit.cost>1.:
            opened=start.copy()
            opened[3:]*=.4
            other=least_squares(residual,opened,bounds=(lower,upper),max_nfev=60,diff_step=1e-4)
            if other.cost<fit.cost:fit=other
        residual(fit.x)
        g=self.distances()
        v=fit.x
        return np.array([v[0],v[1]*sign,0.]),v[2:],g

    def pose_error(self,target,U):
        p,R=frame(self.m,self.d,self.wrist)
        return np.r_[target-p,.105*Rot.from_matrix(U@R.T).as_rotvec()]

    def wrist_jac(self,dofs):
        P,A=np.empty((2,3,self.m.nv))
        self.mj.mj_jacBody(self.m,self.d,P,A,self.wrist)
        return np.vstack([P[:,dofs],.105*A[:,dofs]])

    def seek(self,initial,i,p,U,iters):
        row=initial.copy()
        ids=self.arm
        qa=self.ac
        lo,hi=self.m.jnt_range[ids].T
        for k in range(iters):
            self.s.set_pose(row,i)
            self.mj.mj_comPos(self.m,self.d)
            e=self.pose_error(p,U)
            if np.linalg.norm(e)<4e-5:break
            A=self.wrist_jac(self.m.jnt_dofadr[ids])
            cost=.0005 if k<6 else .00006
            H=A.T@A+cost*np.eye(len(ids))
            grad=A.T@e+.00001*(initial[qa]-row[qa])
            inc=np.linalg.solve(H,grad)
            bad=((row[qa]<=lo+.0001)&(inc<0))|((row[qa]>=hi-.0001)&(inc>0))
            if bad.any():
                H[bad,bad]+=1.
                inc=np.linalg.solve(H,grad)
            row[qa]=np.clip(row[qa]+inc/max(1.,abs(inc).max()/.35),lo,hi)
        self.s.set_pose(row,i)
        return row,np.linalg.norm(self.pose_error(p,U))

    def find(self):
        choices=[]
        if self.crate:
            near=np.sign(self.rel@self.axis)
            sites=(.008,.022) if self.s.centered else (.065,.087)
            options=[(angle,1,z*near,tilt) for angle in (0.,-.32,.32,-.62,.62)
                     for z in sites for tilt in (0.,.4,.78,1.08)]
        else:
            inclinations=(.55,) if self.s.balanced and self.rel@self.axis>=.44 else (0.,.36,.75)
            options=[(angle,flip,z,tilt) for flip in (1,-1) for angle in np.arange(-1.5,1.51,.375)
                     for z in ((.026,) if self.s.centered else (-.024,.026)) for tilt in inclinations]
        cache={}
        for angle,flip,z,tilt in options:
            basis=self.basis(angle,flip)
            location=self.center+self.axis*z
            if self.crate:
                basis=turn(self.inward,near*tilt)@basis
            else:
                basis=turn(basis[:,1],flip*tilt)@basis
            key=(angle if self.crate else flip,tilt)
            if key not in cache:
                seed=np.array([.104,.064]) if self.crate else np.array([.118,.057])
                cache[key]=(np.r_[seed[0],seed[1]*self.sign,0.],None,np.zeros(1))
            c,f,g=cache[key]
            U=self.B@basis
            offset=self.B@location-U@c
            errors=[];costs=[];clashes=[]
            for i in self.sample:
                seed=self.s.parent[i]
                row,e=self.seek(seed,i,self.path[i]+offset,U,13)
                errors.append(e)
                costs.append(np.linalg.norm((row-seed)[self.ac]))
                if not self.crate:
                    row[self.fc]=[0.,0.,-.58,.4,.75,.4,.75]
                    self.s.set_pose(row,i)
                    self.mj.mj_fwdPosition(self.m,self.d)
                    clashes.append(max([depth for (a,b),(depth,_,_) in self.s.contacts().items()
                                        if self.side in (self.s.arm(a),self.s.arm(b)) and
                                        'object' not in (self.s.kinds[a],self.s.kinds[b])]+[0.]))
            score=np.mean(errors)+.62*max(errors)+.008*np.mean(costs)+max(-g.min(),0)*4
            if self.s.centered and self.crate:
                score+=.12*abs(tilt-.78)
            if clashes:
                score+=1.5*max(clashes)+2*np.mean(clashes)
                # Prefer a thumb-up reach on a table. An inverted grasp can
                # have excellent pointwise reachability but require a wrist
                # reversal while the digits pass through the bottle.
                if self.s.retry and self.rel@self.axis<.44:
                    score+=.08*(flip<0)+.04*abs(tilt-.36)
                if self.s.centered:
                    # Minimize axial separation of the finger and thumb on
                    # the cylinder. Favor approach along the reach direction.
                    score+=.15*(flip<0)+.07*abs(angle-.375)
                    score+=.18*abs(tilt-(.36 if self.rel@self.axis<.44 else .75))
            choices.append((score,angle,flip,z,basis,location,tilt,errors))
        choices.sort(key=lambda c:c[0])
        for score,ang,flip,z,off,U,f,err in choices[:3]:
            print('GRIP',round(score,4),round(ang,2),flip,z,'mm',np.round(np.array(err)*1000,2),flush=True)
        best=np.inf
        for score,ang,flip,z,basis,location,tilt,err in shortlist(choices):
            c,f,gaps=self.shape(basis,location)
            penalty=max(0,-gaps.min())*40+10*max(gaps[self.hand.index(j)] for j in self.tip)
            print('FIT',round(score,3),round(ang,3),tilt,z,'gaps mm',np.round(gaps*1000,2),flush=True)
            if score+penalty<best:
                best=score+penalty
                self.U=self.B@basis
                self.offset=self.B@location-self.U@c
                self.f=f
                self.info=dict(angle=float(ang),flip=flip,tilt=tilt,location=z,position=self.offset.tolist(),
                               rotation=self.U.tolist(),fingers=f.tolist(),sample_errors_m=np.asarray(err).tolist())
            if penalty<.006:break


def retry_placement(s,inputs,meta,first,last):
    """Permit a small fixed offset only after a documented failed reach."""
    folder=inputs['retry']
    report=read(folder/'report.json')
    prior=read(folder/'grasp.json')['refined']['summary']
    from .quality import retry_evidence
    if not report['complete'] or report['clip']!=meta['clip'] or not retry_evidence(report,prior):
        raise ValueError('Expected a completed trial with grasp or reach deficiencies')
    required=[inputs['parent']/'refined.npz',inputs['object'],inputs['scene']/'scene.xml',inputs['association']]
    if any(report['input_sha256'][str(f)]!=digest(f) for f in required):
        raise ValueError('Incompatible previous trial')
    for name in ('report.json','grasp.json'):
        meta['input_sha256'][str(folder/name)]=digest(folder/name)
    history=report['pelvis_pivot']['history']
    assert history[0]['arm_only'] and history[0]['peak_m']>.002
    p=s.parent.copy()
    shift=np.zeros(2)
    # Only adjust placement when a residual remains after the torso solve.
    # A different grasp search is still available after a successful reach.
    if len(s.active)==1 and history[-1]['peak_m']>.002:
        g=Grip(s,s.active[0],first,last)
        relative=s.world_object+(s.R@g.B@g.center)-p[:,:3]
        # Bring a carry that passes the torso in front of the abdomen.
        # For a low pickup align laterally to avoid a cross-knee reach.
        if relative[first,2]>-.30:
            shift=np.clip(relative[-1,:2]-[.16,.14],-.14,.12)
        else:
            shift[1]=np.clip(relative[first,1],-.11,.11)
    elif s.balanced:
        # A late two-hand miss with a large residual indicates overextension
        # during placement. Use the crate centerline in the floor plane.
        frames=read(folder/'grasp.json')['refined']['frames']
        if any(not (r['near'] and r['pair'] and r['static'])
               for r in frames[len(frames)//2:]) and history[-1]['peak_m']>.01:
            ray=s.world_object[last,:2]-p[last,:2]
            shift=unit(ray)*np.clip(np.linalg.norm(ray)-.65,0.,.11)
    requested=shift.copy()
    if np.any(requested):
        # A common translation can hit the table or the crate at a different
        # point in the video. The subsequent arm solve cannot fix this.
        for factor in ([1.,.75,.5,.375,.25,.125,0.] if len(s.active)==2 else [1.]):
            shift=requested*factor
            p[:]=s.parent
            if not factor:break
            p[:,:2]+=shift
            for i in range(len(p)):
                s.pose(p,i,0)
                p[i,2]+=.00013-s.support()
            if abs(p[:,2]-s.parent[:,2]).max()>.004:
                raise ValueError('Placement crossed a support step')
            rigid=[h for h in s.scan(p,2) if s.rigid_conflict(*h[2:])]
            if not rigid:break
            print('REJECT PLACEMENT',shift,s.stats(rigid)['peak_m'],flush=True)
        else:
            raise ValueError('Rigid obstruction after placement')
    meta['retry']=dict(evidence=str(folder),prior=prior,arm_only_peak_m=history[0]['peak_m'],
                       requested_xy_m=requested.tolist(),constant_xy_m=shift.tolist(),
                       support_dz_m=(p[:,2]-s.parent[:,2]).tolist())
    print('RETRY',shift,s.frame_support(p),flush=True)
    s.parent=p


def solve(inputs,dest,meta,save,review,m,d,set_pose,kinds,R,local,names,gap,support,track,camera):
    from locality_ik import LocalityIK
    with np.load(inputs['parent']/'refined.npz') as file:
        assert list(file['joint_names'])==names
        parent=file['qpos']
    solver=LocalityIK(m,d,set_pose,kinds,R,local,parent,names)
    solver.geometry()
    solver.active=inputs['hands']
    solver.support=gap
    solver.support_geoms=support
    solver.world_object=track[:,:3]
    moving=moving_frames(track[:,:3])
    if inputs.get('normal_pass'):
        from .contact_normals import refine
        return refine(inputs,solver,dest,meta,save,review,camera,track,moving)
    first,last=np.flatnonzero(moving)[[0,-1]]
    start=int(first)-6
    end=int(last)+1 if len(solver.active)==2 else len(parent)-1
    assert 0<start<end<len(parent)
    np.testing.assert_allclose(abs(local[:,3:]@local[0,3:]),1.,atol=1e-5)
    solver.original=parent
    solver.retry=inputs['retry'] is not None
    solver.balanced=inputs['grip']=='balanced'
    solver.centered=solver.balanced or inputs['grip']=='centered'
    meta['grip_search']=inputs['grip']
    if solver.retry:
        retry_placement(solver,inputs,meta,start,end)
    if solver.centered:
        # Give the fingers more time to settle before lifting a crate or a
        # bottle from the table. Never retime the object or the input video.
        if len(solver.active)==2 or track[first,2]-parent[first,2]>-.30:
            start=max(1,int(first)-13)
    grips=[]
    for side in solver.active:
        g=Grip(solver,side,start,end)
        g.find()
        grips.append(g)
    if inputs['probe']:
        meta.update(complete=True,diagnostic_only=True)
        save()
        return
    trajectory(inputs,grips,solver,dest,meta,save,review,camera,track,moving)


def ramp(t):
    u=np.clip(t,0.,1.)
    return u**3*(10.+u*(-15.+6.*u))


def lean_about_hips(x,base,angles,hip_ids,pivot):
    """Rotate the upper body about the common lateral hip axis.

    Compensate both hip joints exactly. Hip origins, legs, feet and world
    stance are invariant at all recorded frames, including single support.
    """
    Q=Rot.from_quat(base[:,[4,5,6,3]])
    new=Q*Rot.from_rotvec(angles[:,None]*[0.,1.,0.])
    x[:,:3]=base[:,:3]+Q.apply(pivot)-new.apply(pivot)
    x[:,3:7]=new.as_quat()[:,[3,0,1,2]]
    x[:,hip_ids]=base[:,hip_ids]-angles[:,None]


def project_pads(s,grips,x,polish=False):
    """Correct each digit separately in a temporally regularized arm window."""
    from locality_ik import temporal_cost,increment
    m,d=s.m,s.d
    left,right=max(0,grips[0].start-20),min(s.N,grips[0].end+21)
    n=right-left
    D,J=temporal_cost(n)
    for g in grips:
        ids=g.fid if polish else np.r_[g.arm,g.fid]
        qa=m.jnt_qposadr[ids]
        s.dofs=m.jnt_dofadr[ids]
        prior=x[left:right,qa].copy()
        lo,hi=m.jnt_range[ids].T
        w=np.array([.016,.016,.016,.009,.003,.003,.003]+[.0009]*7)
        if polish:
            w=w[-7:]
            lo=np.maximum(lo,prior-.09)
            hi=np.minimum(hi,prior+.09)
        for it in range(6 if polish else 11):
            pose=x[left:right,qa]
            rhs=-(D@(pose-prior)+J@pose)*w
            H=np.tile(np.diag(.009*w+.0004),(n,1,1))
            for i in range(left,right):
                s.pose(x,i,0)
                r=i-left
                def add(v,amount,strength):
                    H[r]+=strength*np.outer(v,v)
                    rhs[r]+=strength*v*amount
                if g.start<=i<=g.end:
                    for group in g.groups[:3]:
                        best=.09
                        hit=None
                        for a in group:
                            bounds=np.linalg.norm(d.geom_xpos[g.obj]-d.geom_xpos[a],axis=1)
                            bounds-=m.geom_rbound[g.obj]+m.geom_rbound[a]
                            for k in np.argsort(bounds):
                                if bounds[k]>best:break
                                b=g.obj[k]
                                pts=np.zeros(6)
                                gap=s.mj.mj_geomDistance(m,d,a,b,.10,pts)
                                if gap<best:
                                    best=gap
                                    hit=(a,b,pts)
                        if hit is None or best<.000005 or (polish and best>.008):continue
                        a,b,pts=hit
                        normal=pts[:3]-pts[3:]
                        if abs(np.linalg.norm(normal)-best)>.000001:continue
                        normal/=best
                        # The two endpoint orders differ for some mesh/box pairs.
                        if normal@(d.geom_xpos[a]-d.geom_xpos[b])<0:normal=-normal
                        grad=normal@s.jac(int(m.geom_bodyid[a]),.5*(pts[:3]+pts[3:]))
                        add(grad,np.clip(.00040-best,-.012,.001),600. if polish else 120. if it<6 else 480.)
                for (u,v),(dep,p,normal) in s.contacts().items():
                    if g.side not in (s.arm(u),s.arm(v)):continue
                    grad=normal@(s.jac(int(m.geom_bodyid[v]),p)-s.jac(int(m.geom_bodyid[u]),p))
                    if np.linalg.norm(grad)>.00001:
                        add(grad,dep+.00028,3200.)
            step=increment(H,rhs,D+J,w,lo-pose,hi-pose)
            x[left:right,qa]=np.clip(pose+np.clip(.78*step,-.075,.075),lo,hi)


def tighten(s,grips,x):
    """Backtrack a bounded digit adjustment against full subframe clearance."""
    original=x.copy()
    def score(q):
        cost=0.
        for i in range(grips[0].start,grips[0].end+1):
            s.pose(q,i,0)
            for g in grips:
                gaps=g.distances()
                for group in g.groups[:3]:
                    z=min(gaps[g.hand.index(j)] for j in group)
                    cost+=min(abs(z-.0004),.01)
        return cost
    base=score(original)
    project_pads(s,grips,x,polish=True)
    delta=x-original
    if s.centered:
        # One collision on approach need not open the fingers for the whole
        # carry. Back off only around affected times and recheck subframes.
        from scipy.ndimage import gaussian_filter1d,maximum_filter1d
        strength=np.ones(s.N)
        for attempt in range(8):
            q=original+strength[:,None]*delta
            events=s.scan(q,8)
            if not events:
                cost=score(q)
                if cost<base:
                    print('LOCAL TIGHTEN',strength.mean(),base,cost,flush=True)
                    return q
                break
            mask=np.zeros(s.N)
            for t,*_ in events:
                mask[int(t):int(t)+2]=1.
            reduction=gaussian_filter1d(maximum_filter1d(mask,13),2.)
            strength*=1.-reduction*(.5 if attempt<5 else 1.)
            strength[strength<.001]=0.
    for alpha in (1.,.7,.45,.25,.12,.05):
        q=original+alpha*delta
        if not s.scan(q,8):
            cost=score(q)
            if cost<base:
                print('TIGHTEN',alpha,base,cost,flush=True)
                return q
    return original


def secure_stance(s,x,hips,pivot,lean,waist):
    """Back off a hip pivot if the pelvis would touch thighs or the object."""
    from scipy.ndimage import gaussian_filter1d,maximum_filter1d
    m=s.m
    hcols=m.jnt_qposadr[hips]
    wc=m.jnt_qposadr[waist]
    for trial in range(8):
        lean_about_hips(x,s.parent,lean,hcols,pivot)
        bad=np.zeros(s.N)
        for t,dep,a,b in s.scan(x,4):
            if s.arm(a) or s.arm(b):continue
            if any('ankle' in s.body(g) for g in (a,b)):continue
            bad[int(t)]=1.
        if not bad.any():break
        amount=np.clip(gaussian_filter1d(maximum_filter1d(bad,15),2)*(.18+.14*trial),0.,1.)
        lean*=1.-amount
        x[:,wc]+=amount[:,None]*(s.parent[:,wc]-x[:,wc])
    lean_about_hips(x,s.parent,lean,hcols,pivot)
    # The serialized poses interpolate the pelvis linearly between samples.
    # Compensate a possible tiny subframe deviation at the mat edge.
    lift=np.zeros(s.N)
    for t,dep,a,b in s.scan(x,8):
        if any(g in s.support_geoms for g in (a,b)) and any('ankle' in s.body(g) for g in (a,b)):
            lift=np.maximum(lift,(dep+.000018)*np.exp(-.5*((np.arange(s.N)-t)/2.5)**2))
    if lift.max()<=.00075:
        x[:,2]+=lift
    else:
        raise ValueError('Excessive subframe sole sweep')
    s.lean_report.update(angle_rad=lean.tolist(),sole_lift_m=lift.tolist(),
                         peak_m=float(np.max(np.linalg.norm(x[:,:3]-s.parent[:,:3],axis=1))))


def optimize(s,grips):
    """Banded temporal Gauss-Newton with overlapping contact windows."""
    from locality_ik import temporal_cost,increment
    from scipy.ndimage import gaussian_filter1d
    m,d=s.m,s.d
    x=s.parent.copy()
    a,b=grips[0].start,grips[0].end
    idx=np.arange(s.N)
    margin=np.maximum(a-idx,idx-b if b<s.N-1 else -s.N)
    reach=ramp(1.-(margin-10)/38.)
    engage=ramp(1.-margin/18.)
    ref=x.copy()
    s.pull=engage
    for g in grips:
        # Open the opposing digits before the hand moves across the rim.
        opened=g.f.copy()
        opened[1:3]*=.32
        opened[1]+=.18*g.sign
        opened[[3,5]]*=.42
        opened[[4,6]]*=.25
        f=opened+(g.f-opened)*engage[:,None]
        ref[:,g.fc]+=reach[:,None]*(f-x[:,g.fc])
        x[:,g.fc]=ref[:,g.fc]
        g.goal=g.path+g.offset
        g.goal_rot=np.zeros((s.N,3,3))
        for i,row in enumerate(s.parent):
            s.set_pose(row,i)
            p,R=frame(m,d,g.wrist)
            rel=Rot.from_matrix(g.U@R.T).as_rotvec()
            g.goal_rot[i]=Rot.from_rotvec(reach[i]*rel).as_matrix()@R
            g.goal[i]=p+reach[i]*(g.goal[i]-p)
            retreat=g.B[:,2] if g.crate else unit(-g.U[:,1]-.25*g.U[:,0])
            g.goal[i]+=(.067 if g.crate else .082)*reach[i]*(1.-engage[i])*retreat
            if s.centered and not g.crate and g.rel@g.axis<.44:
                g.goal[i]+=.10*reach[i]*(1.-engage[i])*s.R[2]
        if s.retry and not g.crate and g.rel@g.axis<.44:
            # The near side of the bottle can admit two elbow branches.
            # Warm start the continuous fit from the reachability search.
            seed=x[:,g.ac].copy()
            for i in np.flatnonzero(reach>.05):
                row,err=g.seek(x[i],i,g.goal[i],g.goal_rot[i],16)
                seed[i]+=reach[i]*(row[g.ac]-seed[i])
            x[:,g.ac]=gaussian_filter1d(seed,2.,axis=0,mode='nearest')
    arms=[j for g in grips for j in g.arm]
    waist=[j for j,n in enumerate(s.names) if 'waist' in n]
    fingers=[j for g in grips for j in g.fid]
    hips=[m.joint(side+'_hip_pitch_joint').id for side in ('left','right')]
    hcols=m.jnt_qposadr[hips]
    pivot=m.body('left_hip_pitch_link').pos.copy()
    pivot[1]=0.
    for j in hips:
        np.testing.assert_allclose(m.jnt_axis[j],[0,1,0])
        np.testing.assert_allclose(m.body(m.jnt_bodyid[j]).pos[[0,2]],pivot[[0,2]])
    lean=np.zeros(s.N)
    spans=list(s.h.spans(max(0,a-64),min(s.N,b+64)))
    history=[]
    for stage,(ids,iterations,strength,contact) in enumerate([
            (arms,9,1.,0.),(waist+arms,10,3.,1.),(waist+arms,14,8.,6.),
            (waist+arms,9,30.,120.),(waist+arms,7,220.,550.)]):
        use_lean=stage>=2 and history[1]['peak_m']>.002
        if use_lean:
            ids=[hips[0]]+ids
        s.dofs=m.jnt_dofadr[ids]
        cols=m.jnt_qposadr[ids]
        k=len(ids)
        lower,upper=m.jnt_range[ids].T
        weights=np.array([.00045 if j in waist else .000025 if j in fingers else
                          .00013 if 'shoulder' in s.names[j] else .000055 for j in ids])
        state=x[:,cols].copy()
        target=ref[:,cols].copy()
        lo=np.broadcast_to(lower,state.shape).copy()
        hi=np.broadcast_to(upper,state.shape).copy()
        if use_lean:
            weights[0]=.0018
            state[:,0]=lean
            target[:,0]=0.
            lo[:,0]=np.maximum(-.17,np.max(ref[:,hcols]-m.jnt_range[hips,1],axis=1))
            hi[:,0]=np.minimum(.50,np.min(ref[:,hcols]-m.jnt_range[hips,0],axis=1))
        if stage>=3:
            state[:]=gaussian_filter1d(state,2.3 if stage==3 else 1.5,axis=0,mode='nearest')
            state[:]=np.clip(state,lo,hi)
        def apply():
            x[:,cols]=state
            if use_lean:
                lean[:]=state[:,0]
                lean_about_hips(x,ref,lean,hcols,pivot)
        apply()
        for left,right,_ in (spans if stage%2==0 else reversed(spans)):
            n=right-left
            c,e=max(left-3,0),min(s.N,right+3)
            D,J=temporal_cost(e-c)
            sl=slice(left-c,right-c)
            for it in range(iterations):
                reg=(.00042 if stage==0 else .00012)*.79**it
                H=np.tile(np.eye(k)*reg,(n,1,1))
                q=state[c:e]
                rhs=-((D@(q-target[c:e])+J@q)*weights)[sl]
                for row,i in enumerate(range(left,right)):
                    s.pose(x,i,0)
                    if use_lean:
                        axis=d.xaxis[hips[0]]
                        origin=d.xanchor[hips[0]]
                    for g in grips:
                        Jw=g.wrist_jac(s.dofs)
                        if use_lean:
                            Jw[:,0]=np.r_[np.cross(axis,d.xpos[g.wrist]-origin),.105*axis]
                        delta=g.pose_error(g.goal[i],g.goal_rot[i])
                        w=.012+engage[i]**8*strength
                        H[row]+=w*Jw.T@Jw
                        rhs[row]+=w*Jw.T@delta
                    if contact:
                        for (u,v),(dep,p,normal) in s.contacts().items():
                            grad=normal@(s.jac(int(m.geom_bodyid[v]),p)-s.jac(int(m.geom_bodyid[u]),p))
                            if use_lean:
                                def upper_body(geom):
                                    return s.kinds[geom]=='robot' and not any(
                                        name in s.body(geom) for name in ('hip','ankle','knee'))
                                grad[0]=(int(upper_body(v))-int(upper_body(u)))*(normal@np.cross(axis,p-origin))
                            if np.linalg.norm(grad)<1e-7:continue
                            H[row]+=contact*np.outer(grad,grad)
                            rhs[row]+=contact*grad*(dep+.00017)
                pose=state[left:right]
                step=increment(H,rhs,D[sl,sl]+J[sl,sl],
                               weights,lo[left:right]-pose,hi[left:right]-pose)
                # Damping is common across the window so contact corrections
                # cannot introduce an isolated step at the trust boundary.
                scale=min(.9,.32/max(1e-9,np.abs(step).max()))
                state[left:right]=np.clip(pose+scale*step,lo[left:right],hi[left:right])
                apply()
                if abs(step).max()<1.e-5:break
        err=[]
        for i in range(a,b+1):
            s.pose(x,i,0)
            err.append(max(np.linalg.norm(g.pose_error(g.goal[i],g.U)) for g in grips))
        history.append(dict(arm_only=stage==0,with_hip_pivot=use_lean,peak_m=float(max(err))))
        print('SOLVE',stage,'mm',np.round(1000*np.percentile(err,[50,95,100]),2),s.stats(s.scan(x,1))['peak_m'],flush=True)
    s.lean_report=dict(history=history)
    # Preserve the seated-foot invariant. Smooth the entry and release before
    # checking the remaining gaps at the original 240 Hz collision resolution.
    transition=ramp((margin+4)/12.)[:,None]
    unlocked=m.jnt_qposadr[waist+arms+fingers]
    preserve_rail=s.retry and len(grips)==2
    smoothed=gaussian_filter1d(x[:,unlocked],2.4 if preserve_rail else 2.6,axis=0,mode='nearest')
    x[:,unlocked]+=(transition if preserve_rail else .75+.25*transition)*(smoothed-x[:,unlocked])
    if not preserve_rail:
        lean=gaussian_filter1d(lean,2.4,mode='nearest')
    secure_stance(s,x,hips,pivot,lean,waist)
    if not preserve_rail:
        project_pads(s,grips,x)
    D,J=temporal_cost(s.N)
    s.kernel=np.linalg.inv(D+J)
    for stride,count in ((1,20),(2,9),(8,14)):
        for iteration in range(count):
            if not s.separate(x,stride,iteration+10):break
    hits=s.scan(x,8)
    for radius in (10,7,5,12,6):
        if not hits:break
        s.displace(x,hits,max(hits,key=lambda v:v[1]),8,radius)
        hits=s.scan(x,8)
    return x if hits else tighten(s,grips,x)


def wrench(s,grips):
    """Optimistic static test. Project nearby pads to contact, never count a wrist."""
    from scipy.optimize import linprog
    m,d=s.m,s.d
    oid=grips[0].oid
    columns=[];which=[];records=[]
    for j,g in enumerate(grips):
        for a in sum(g.groups[:3],[]):
            for b in s.obj:
                witness=np.zeros(6)
                gap=s.mj.mj_geomDistance(m,d,a,b,.001,witness)
                if gap<1e-8 or gap>=.001:continue
                normal=witness[3:]-witness[:3]
                if abs(np.linalg.norm(normal)-gap)>1e-6:continue
                normal=unit(normal)
                if normal@(d.geom_xpos[b]-d.geom_xpos[a])<0:normal=-normal
                point=(witness[:3]+witness[3:])/2
                mu=min(.5,m.geom_friction[a,0],m.geom_friction[b,0])
                t=unit(np.cross(normal,[0,0,1] if abs(normal[2])<.9 else [1,0,0]))
                u=np.cross(normal,t)
                for tangent in (t,-t,u,-u):
                    force=normal+mu*tangent
                    columns.append(np.r_[force,np.cross(point-d.xipos[oid],force)])
                    which.append(j)
                records.append([s.body(a),m.geom(b).name,float(gap),normal.tolist()])
    if set(which)!=set(range(len(grips))):return False,records
    cap=np.array([[float(z==j) for z in which] for j in range(len(grips))])
    sol=linprog(np.ones(len(columns)),A_ub=cap,b_ub=np.full(len(grips),50.),
                A_eq=np.array(columns).T,b_eq=np.r_[m.body_mass[oid]*9.81*s.R[2],np.zeros(3)],
                method='highs',options={'threads':1})
    return bool(sol.success),records


def digit_pair(gaps):
    return abs(gaps['thumb'])<=.002 and min(abs(gaps[d]) for d in ('index','middle'))<=.002


def audit(s,grips,x,moving):
    rows=[];slips=[];ref={}
    for i in np.flatnonzero(moving):
        s.pose(x,i,0)
        near=True;pair=True;slip=0.;details={}
        for g in grips:
            gaps=g.distances()
            by_group={name:float(min(gaps[g.hand.index(j)] for j in group))
                      for name,group in zip((*g.digits,'other'),g.groups)}
            relative=(s.d.geom_xpos[g.tip]-g.path[i])@g.B
            ref.setdefault(g.side,relative)
            slip=max(slip,float(np.linalg.norm(relative-ref[g.side],axis=1).max()))
            near &= abs(min(by_group.values()))<=.01
            pair &= digit_pair(by_group)
            details[g.side]=by_group
        ok,contacts=wrench(s,grips)
        slips.append(slip)
        rows.append(dict(frame=int(i),near=near,pair=pair,static=ok,digits=details,contacts=contacts,drift=slip))
    return dict(frames=rows,summary=dict(moving=len(rows),near=sum(r['near'] for r in rows),
                pair=sum(r['pair'] for r in rows),static=sum(r['static'] for r in rows),
                p95_drift_mm=round(float(np.percentile(slips,95)*1000),2)))


def trajectory(inputs,grips,s,dest,meta,save,review,camera,track,moving):
    from .source_view import compare
    from locality_ik import __file__ as solver_path
    for f in [Path(__file__),Path(solver_path),inputs['parent']/'refined.npz',
              inputs['parent']/'report.json',inputs['parent']/'repair.json']:
        meta['input_sha256'][str(f)]=digest(f)
    meta.update(parent=str(inputs['parent']),complete=False,executable=False,
                contact_interval=[grips[0].start,grips[0].end],hands={g.side:g.info for g in grips},
                source='Frozen calibrated track. Selected hierarchical G1 as motion prior.',
                static_test='Optimistic friction pyramid on gaps under 1 mm. 50 N per hand, mu capped at 0.5.',
                mass_kg=float(s.m.body_mass[grips[0].oid]))
    save()
    x=optimize(s,grips)
    meta['pelvis_pivot']=s.lean_report
    initial=s.parent[0,:7].copy()
    initial[2]+=s.lean_report['sole_lift_m'][0]
    np.testing.assert_allclose(x[0,:7],initial,atol=1e-7)
    np.testing.assert_allclose(x[:,[8,9,10,11,12,14,15,16,17,18]],s.parent[:,[8,9,10,11,12,14,15,16,17,18]],atol=1e-8)
    assert np.isfinite(x).all()
    if s.retry:
        undo=x.copy()
        undo[:,:3]-=s.parent[:,:3]-s.original[:,:3]
        foot,rotation=s.foot_error(undo,0,s.N)
        meta['retry'].update(ankle_residual_m=foot,ankle_rotation_rad=rotation)
        assert foot<=.000751 and rotation<1.e-6
        s.parent=s.original
    result=dict(comparison=s.compare(x,camera))
    for key,q in [('parent',s.parent),('refined',x)]:
        item=audit(s,grips,q,moving)
        item['collision_240hz']=s.stats(s.scan(q,8))
        item['support_range_m']=s.frame_support(q)
        result[key]=item
        print('REVIEW',key,item['summary'],'peak',item['collision_240hz']['peak_m'],flush=True)
    (dest/'grasp.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    view=compare(s.m,inputs['human_view'],camera,s.parent,x,1220,960)
    (dest/'source_view.json').write_text(json.dumps(view,allow_nan=False))
    with np.load(inputs['object']) as o:
        np.savez(dest/'object_world.npz',**dict(o))
    if inputs.get('reuse_ik_review'):
        folder=inputs['parent']
        with np.load(folder/'refined.npz') as prior:
            np.testing.assert_array_equal(s.parent,prior['qpos'])
        for ext in ('npz','mp4','jpg'):
            src=folder/('refined.'+ext)
            meta['input_sha256'][str(src)]=digest(src)
            shutil.copyfile(src,dest/('parent.'+ext))
        meta['stages']['parent']=read(folder/'report.json')['stages']['refined']
    else:
        review('parent',s.parent)
    review('refined',x)
    for path,sha in meta['input_sha256'].items():
        if digest(path)!=sha:raise ValueError('Input changed: '+path)
    meta['complete']=True
    save()


if __name__=='__main__':
    driver()
