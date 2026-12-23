"""Hierarchical contact repair from unedited, floor-registered G1 kinematics."""
import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation
from recover_projected_contacts import ContactRecovery


def increment(blocks, rhs, temporal, weight, lo, hi):
    """Banded normal equations for a chain. Hold saturated variables at their stops."""
    n,k = rhs.shape
    H = np.zeros((3*k+1,n*k))
    for j in range(k):
        ii = (np.arange(n)[:,None]*k+np.arange(k-j)).ravel()
        H[j,ii] = np.diagonal(blocks, j, 1, 2).ravel()
    for j in range(4):
        H[j*k,:(n-j)*k] += (np.diag(temporal,j)[:,None]*weight).ravel()
    b = rhs.ravel().copy()
    lo,hi = lo.ravel(),hi.ravel()
    for _ in range(9):
        y = solveh_banded(H,b,lower=True,check_finite=False)
        bad = np.flatnonzero((y<lo-1e-8)|(y>hi+1e-8))
        if not len(bad):
            break
        fixed=np.clip(y,lo,hi)
        for j in range(1,len(H)):
            ix=bad[bad+j<len(b)]
            b[ix+j]-=H[j,ix]*fixed[ix]
            H[j,ix]=0
            ix=bad[bad>=j]
            b[ix-j]-=H[j,ix-j]*fixed[ix]
            H[j,ix-j]=0
        H[0,bad]=1
        b[bad]=fixed[bad]
    return np.clip(y,lo,hi).reshape(n,k)


def temporal_cost(n):
    I=np.eye(n)
    A,B,C=(np.diff(I,n=j,axis=0) for j in (1,2,3))
    return I+36*A.T@A+480*B.T@B+1600*C.T@C, 240*C.T@C


class LocalityIK(ContactRecovery):
    placement_step=.015
    placement_limit=.36

    def rigid_conflict(self,a,b):
        if self.arm(a) or self.arm(b):
            return False
        if 'object' in (self.kinds[a],self.kinds[b]):
            return True
        if 'room' not in (self.kinds[a],self.kinds[b]):
            return False
        return not any('ankle' in self.body(g) for g in (a,b))

    def body(self,g):
        return self.m.body(self.m.geom_bodyid[g]).name

    def jac(self,body,p):
        j=np.zeros((3,self.m.nv))
        self.mj.mj_jac(self.m,self.d,j,None,p,body)
        return j[:,self.dofs]

    def record(self,x):
        gaps={s:[] for s in self.hand}
        for i in range(len(x)):
            self.pose(x,i,0)
            for s in gaps:
                gaps[s].append(float(self.distance(s)[0]))
        return gaps

    def reach_targets(self,x,active,onset):
        self.active=active
        moving=np.linalg.norm(np.gradient(self.world_object,axis=0)*30,axis=1)>.05
        start=max(0,onset-4)
        end=self.N if len(active)==1 else min(self.N,int(np.flatnonzero(moving)[-1])+6)
        self.carry=(np.arange(self.N)>=start)&(np.arange(self.N)<end)
        self.pull=gaussian_filter1d(self.carry.astype(float),3.,mode='nearest')
        self.goals={}
        self.pose(x,onset,0)
        pts=[]
        for j in self.obj:
            idx=self.m.geom_dataid[j]
            if idx>=0:
                a=self.m.mesh_vertadr[idx]
                v=self.m.mesh_vert[a:a+self.m.mesh_vertnum[idx]]
            elif self.m.geom_type[j]==self.mj.mjtGeom.mjGEOM_CYLINDER:
                rad,h=self.m.geom_size[j,:2]
                v=np.array([[rad*np.cos(t),rad*np.sin(t),z] for z in (-h,h)
                            for t in np.arange(32)*np.pi/16])
            else:
                from itertools import product
                assert self.m.geom_type[j]==self.mj.mjtGeom.mjGEOM_BOX
                v=np.array(list(product([-1.,1.],repeat=3)))*self.m.geom_size[j]
            pts.append(v@self.d.geom_xmat[j].reshape(3,3).T+self.d.geom_xpos[j])
        pts=(np.vstack(pts)-self.track[onset,:3])@self.R.T
        lo,hi=pts.min(0),pts.max(0)
        center=(lo+hi)/2
        # Orient targets using the original shoulder line. For a crate choose
        # opposite outside faces near the rim. For a bottle use its side.
        across=Rotation.from_quat(x[onset,[4,5,6,3]]).as_matrix()[:,1]
        across[2]=0
        across/=np.linalg.norm(across)
        if len(active)==2:
            axes=Rotation.from_quat(self.d.mocap_quat[0,[1,2,3,0]]).as_matrix()
            axes=self.R@axes
            vec=axes[:,np.argmax(abs(across@axes))]
            across=vec*np.sign(vec@across)
            across[2]=0
            across/=np.linalg.norm(across)
            center[2]=hi[2]-.023
        for s in active:
            direction=across*(1 if s=='left' else -1)
            extent=np.max((pts-center)@direction)
            offset=center+direction*(extent+.020)
            self.goals[s]=self.track[:,:3]+offset@self.R
        self.landmarks={}
        for s in self.hand:
            ids=[self.m.body(s+'_'+name+'_link').id for name in ('elbow','wrist_yaw','hand_middle_1')]
            arr=[]
            for i,row in enumerate(x):
                self.set_pose(row,i)
                arr.append(self.d.xpos[ids].copy())
            self.landmarks[s]=(ids,np.array(arr))

    def optimize(self,x,start,end,ids,side,stage):
        """Windowed Gauss-Newton with adjacent poses included in all derivatives."""
        ids=np.array(ids,dtype=int)
        self.dofs=self.m.jnt_dofadr[ids]
        cols=self.m.jnt_qposadr[ids]
        n,k=end-start,len(cols)
        a,b=max(0,start-4),min(self.N,end+4)
        sl=slice(start-a,end-a)
        D,J=temporal_cost(b-a)
        names=[self.names[i] for i in ids]
        weight=np.array([1 if 'hand' in j else 2 if 'wrist' in j else 5 if 'elbow' in j
                         else 10 if 'shoulder' in j else 30 if 'waist' in j else 100 for j in names])*.004
        lower,upper=self.m.jnt_range[ids].T
        ref=self.target[a:b,cols]
        early=stage=='reach'
        leg=stage=='stance'
        iterations=9 if early else 13
        for it in range(iterations):
            pose=x[a:b,cols]
            H=np.tile(np.diag(.12*weight+.001),(n,1,1))
            rhs=-((D@(pose-ref)+J@pose)*weight)[sl]
            worst=0.
            cweight=(300. if early else (2600. if it<4 else 36000.))
            for r in range(n):
                i=start+r
                self.pose(x,i,0)
                def add(A,res,w):
                    H[r]+=w*(A.T@A)
                    rhs[r]+=w*(A.T@np.atleast_1d(res))
                if leg:
                    for j,body in enumerate(self.feet):
                        jp,jr=np.zeros((2,3,self.m.nv))
                        self.mj.mj_jacBody(self.m,self.d,jp,jr,body)
                        anchor,R=self.stance[i]
                        add(jp[:,self.dofs],anchor[j]-self.d.xpos[body],9000.)
                        rot=Rotation.from_matrix(R[j]@self.d.xmat[body].reshape(3,3).T).as_rotvec()
                        add(jr[:,self.dofs],rot,4.)
                else:
                    for s,(bodies,reference) in self.landmarks.items():
                        # A locked opposite limb still moves in space if the waist turns.
                        if s!=side and stage!='torso':
                            continue
                        for j,body in enumerate(bodies):
                            p=self.d.xpos[body]
                            A=self.jac(body,p)
                            add(A,reference[i,j]-p,1.5 if s!=side else (.26 if j==0 else .055))
                            if j!=2 or s!=side or s not in self.active or self.pull[i]<.001:
                                continue
                            add(A,self.goals[s][i]-p,(28 if early else 6)*self.pull[i])
                            if not early and self.carry[i]:
                                gap,choice=self.distance(s)
                                if choice and gap>.002:
                                    geom,pt,ob=choice
                                    normal=(pt-ob)/max(np.linalg.norm(pt-ob),1e-9)
                                    grad=normal@self.jac(int(self.m.geom_bodyid[geom]),pt)
                                    add(grad[None,:],.0015-gap,130)
                directions={}
                for (u,v),(dep,p,normal) in sorted(self.contacts().items(),key=lambda z:-z[1][0]):
                    arms={self.arm(u),self.arm(v)}
                    if leg:
                        if arms!={None} or self.kinds[u]!='robot' or self.kinds[v]!='robot':
                            continue
                    elif side not in arms and stage!='torso':
                        continue
                    a1,b1=int(self.m.geom_bodyid[u]),int(self.m.geom_bodyid[v])
                    seen=directions.setdefault((a1,b1),[])
                    if any(normal@prior>.945 for prior in seen):
                        continue
                    seen.append(normal)
                    grad=normal@(self.jac(b1,p)-self.jac(a1,p))
                    if np.linalg.norm(grad)<1e-6:
                        continue
                    worst=max(worst,dep)
                    add(grad[None,:],min(.042,dep+(.00025 if leg else .002)),cweight)
            # Bound joint positions using the same coupled solve.
            step=increment(H,rhs,(D+J)[sl,sl],weight,lower-pose[sl],upper-pose[sl])
            rate=min(.83,.14/max(np.max(abs(step)),1.e-8))
            if not early and it>5 and worst<1.e-6:
                break
            x[start:end,cols]+=rate*step
            if np.max(abs(step))<1.e-6:
                break
        return float(worst)

    def sweep_local(self,x,side,stage,ids,mask):
        # Use overlapped windows and smooth warm starts. Both ends of every
        # patch see fixed neighboring poses in the temporal cost.
        from window_contact_ik import intervals
        ranges=intervals(np.flatnonzero(mask),self.N,18)
        for first,stop in ranges:
            if first==1:first=0
            for start,end,cut in self.h.spans(first,stop):
                if end-start<4:continue
                old=x[start:end].copy()
                peak=self.optimize(x,start,end,ids,side,stage)
                if cut<end:
                    u=np.linspace(0.,1.,end-cut)[:,None]
                    x[cut:end]+=(u**3*(10-15*u+6*u*u))*(old[cut-start:]-x[cut:end])
                self.logs.append(dict(stage=stage,side=side,range=[start,end],peak=peak,
                                      joints=[self.names[j] for j in ids]))

    def run_local(self,support,world_object,active,onset):
        self.geometry()
        self.support=support
        self.world_object=world_object
        raw=self.parent
        before=self.scan(raw,4)
        # Hip, knee and torso intersections cannot be resolved by any arm Jacobian.
        x=self.prepare(raw.copy(),before)
        print('PLACED',self.placement_log.get('offset_xy_m'),flush=True)
        self.target=x.copy()
        self.reach_targets(x,active,onset)
        self.stance=[]
        for i,row in enumerate(x):
            self.set_pose(row,i)
            self.stance.append((self.d.xpos[self.feet].copy(),self.d.xmat[self.feet].copy().reshape(2,3,3)))
        mask=np.zeros(self.N,bool)
        for t,_,u,v in before:
            if not (self.arm(u) or self.arm(v)) and self.kinds[u]==self.kinds[v]=='robot':
                mask[int(t)]=True
        if mask.any():
            legs=[i for i,s in enumerate(self.names) if any(w in s for w in ('hip','knee','ankle'))]
            self.sweep_local(x,None,'stance',legs,mask)
            for i in range(self.N):
                self.pose(x,i,0)
                x[i,2]+=.00006-self.support()
        masks={}
        for s in self.hand:
            masks[s]=np.zeros(self.N,bool)
            for t,_,a,b in before:
                if s in (self.arm(a),self.arm(b)):
                    masks[s][int(t)]=True
            # Start outside the hip instead of pushing a deeply embedded hand
            # through the torso along an ambiguous closest triangle normal.
            amount=gaussian_filter1d(maximum_filter1d(masks[s].astype(float),13),4.)
            col=int(self.m.joint(s+'_shoulder_roll_joint').qposadr[0])
            j=self.m.joint(s+'_shoulder_roll_joint').id
            x[:,col]=np.clip(x[:,col]+(.235 if s=='left' else -.235)*amount,*self.m.jnt_range[j])
            if s in active:
                masks[s]|=self.pull>.001
                self.sweep_local(x,s,'reach',self.arm_ids(s),masks[s])
        for s in self.hand:
            ids=[j for j,n in enumerate(self.names) if n.startswith(s+'_') and any(
                word in n for word in ('shoulder','elbow','wrist','hand'))]
            self.sweep_local(x,s,'chain',ids,masks[s])
        hits=self.scan(x,1)
        print('CHAIN',len(hits),self.stats(hits)['peak_m'],flush=True)
        gaps=self.record(x)
        for s in active:
            mask=self.carry & (np.asarray(gaps[s])>.022)
            if mask.any():
                ids=list(self.arm_ids(s))+[j for j,n in enumerate(self.names) if 'waist' in n]
                self.sweep_local(x,s,'torso',ids,mask)
        hits=self.scan(x,8)
        print('FINAL',len(hits),self.stats(hits)['peak_m'],flush=True)
        ref=self.record(raw)
        gaps=self.record(x)
        log=dict(original=self.stats(before),residual=self.stats(self.scan(x,4)),final_240hz=self.stats(hits),
                 windows=self.logs,placement=self.placement_log,initial_translation_m=(x[0,:3]-raw[0,:3]).tolist(),
                 contact_recovery={s:dict(reference_gap_m=ref[s],candidate_gap_m=gaps[s],task_hand=s in active) for s in self.hand},
                 contact_range=np.flatnonzero(self.carry)[[0,-1]].tolist(),support_range_m=self.frame_support(x))
        return x,log
