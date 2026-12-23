"""Hierarchical contact repair from unedited, floor-registered G1 kinematics."""
import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize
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
    allow_translation=True

    def arm_trial(self, support, world_object, active, onset):
        """Test arms with the base, waist and lower body locked before any XY change."""
        self.geometry()
        self.support=support
        self.world_object=world_object
        x=self.parent.copy()
        self.target=self.parent
        self.reach_targets(x,active,onset)
        original=self.scan(x,4)
        for side in self.hand:
            mask=self.pull>.001 if side in active else np.zeros(self.N,bool)
            for t,_,a,b in original:
                if side in (self.arm(a),self.arm(b)):
                    mask[int(t)]=True
            self.sweep_local(x,side,'chain',self.arm_ids(side),mask)
        remaining=self.scan(x,8)
        rigid=[e for e in remaining if self.rigid_conflict(*e[2:])]
        self.allow_translation=bool(rigid)
        return dict(original=self.stats(original),after_arms=self.stats(remaining),
                    unresolved_rigid=self.stats(rigid),allow_translation=self.allow_translation,
                    windows=list(self.logs))

    def rigid_offset(self,x,events):
        if self.allow_translation:
            return super().rigid_offset(x,events)
        self.placement_log=dict(offset_xy_m=[0.,0.])
        return np.zeros(2)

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

    def close_gap(self,x,side):
        """Track the moving object with the task hand, with a small positive gap.

        Use a sequence of smooth increments on the arm only. The final exact
        separation pass has priority over the requested proximity.
        """
        ids=self.arm_ids(side)
        cols=self.m.jnt_qposadr[ids]
        self.dofs=self.m.jnt_dofadr[ids]
        low,high=self.m.jnt_range[ids].T
        W=np.sqrt([10.,10.,10.,5.,2.,2.,2.])
        frames=np.flatnonzero(self.carry)
        for _ in range(8):
            grad=[];res=[];ts=[]
            for i in frames:
                self.pose(x,i,0)
                gap,pair=self.distance(side)
                if pair is None or gap<.0001 or gap>.22:continue
                g,p,q=pair
                grad.append(((p-q)/gap)@self.jac(int(self.m.geom_bodyid[g]),p))
                res.append(.003-gap)
                ts.append(i)
            if not ts:break
            A=np.stack(grad)/W
            G=self.kernel[np.ix_(ts,ts)]*(A@A.T)
            z=np.linalg.solve(G+np.eye(len(G))*.00018,res)
            delta=self.kernel[:,ts]@(z[:,None]*A)/W
            if np.max(abs(delta))<.0003:break
            delta*=min(.78,.095/np.max(abs(delta)))
            x[:,cols]=np.clip(x[:,cols]+delta,low,high)

    def separate(self,x,stride,iteration):
        """Minimum smooth correction for simultaneously active separating planes.

        The temporal metric has the same banded structure as the windows.
        Eliminate the primal increments before the inequality solve. Each row
        touches at most two consecutive frames, even for a subframe contact.
        """
        events=self.scan(x,stride)
        if not events:
            return False
        print('PLANES',stride,iteration,len(events),max(d for _,d,*_ in events),flush=True)
        moved=False
        for side in ('legs','left','right'):
            leg=side=='legs'
            if leg:
                ids=[i for i,s in enumerate(self.names) if any(w in s for w in ('hip','knee','ankle'))]
            else:
                ids=[j for j,n in enumerate(self.names) if n.startswith(side+'_') and any(
                    w in n for w in ('shoulder','elbow','wrist','hand'))]
            self.dofs=self.m.jnt_dofadr[ids]
            cols=self.m.jnt_qposadr[ids]
            weight=np.array([1 if 'hand' in self.names[j] else 2 if 'wrist' in self.names[j]
                             else 5 if 'elbow' in self.names[j] else 10 for j in ids])
            chosen={}
            for t,dep,u,v in events:
                if leg:
                    if self.arm(u) or self.arm(v) or self.kinds[u]!=self.kinds[v] or self.kinds[u]!='robot':
                        continue
                elif side not in (self.arm(u),self.arm(v)):
                    continue
                key=(int(t),self.kinds[u],self.kinds[v])
                if key not in chosen or chosen[key][1]<dep:chosen[key]=(t,dep,u,v)
            if not chosen:continue
            rows=[];frames=[];loss=[]
            for t,_,u,v in chosen.values():
                i=int(t)
                self.pose(x,i,t-i)
                hit=self.contacts().get((u,v))
                if not hit:continue
                dep,p,normal=hit
                A,B=map(int,self.m.geom_bodyid[[u,v]])
                if stride==1 and iteration<8 and 'room' in (self.kinds[u],self.kinds[v]) and not leg:
                    # Approach the table from the near side while the hand is
                    # low, then over the lip. Never push through its underside.
                    up=self.R[2]
                    away=self.d.xpos[self.m.body('pelvis').id]-p
                    away-=up*(away@up)
                    away/=np.linalg.norm(away)+1.e-9
                    direction=up if self.pull[i]>.05 else away
                    normal=direction if self.arm(v) else -direction
                if stride==1 and iteration<7 and len(self.active)==2 and 'object' in (self.kinds[u],self.kinds[v]):
                    # Escape through the open top rather than across a bar.
                    toward=self.R[2].copy()
                    if 'elbow' in self.body(u)+self.body(v) or 'shoulder' in self.body(u)+self.body(v):
                        toward=self.d.xpos[self.m.body('pelvis').id]-self.d.mocap_pos[0]
                        toward[2]=0.
                        toward/=np.linalg.norm(toward)+1.e-9
                    normal=toward if self.arm(v) else -toward
                g=normal@(self.jac(B,p)-self.jac(A,p))
                if leg:
                    # Local minimum-displacement change, protecting both ankles.
                    H=np.eye(len(ids))
                    for ankle in self.feet:
                        J=self.jac(ankle,self.d.xpos[ankle])
                        H+=2000*J.T@J
                    vec=np.linalg.solve(H,g)
                    g=vec*((vec@g)/max(vec@vec,1e-18))
                if np.linalg.norm(g)<1e-7:continue
                rows.append(g)
                frames.append(t)
                loss.append(min(.035,dep+(.00015 if leg else .001)))
            if not rows:continue
            times=np.asarray(frames)
            f=times.astype(int)
            u=times-f
            E=np.zeros((len(times),self.N))
            E[np.arange(len(f)),f]=1-u
            E[np.arange(len(f)),np.minimum(f+1,self.N-1)]+=u
            K=self.kernel
            A=np.stack(rows)/np.sqrt(weight)
            AB=K@E.T
            gram=(E@AB)*(A@A.T)
            norm=np.sqrt(np.diag(gram)+1e-11)
            gram=gram/norm[:,None]/norm[None,:]+np.eye(len(norm))*.002
            b=np.asarray(loss)/norm
            def objective(z):
                y=gram@z
                return .5*(z@y)-b@z,y-b
            sol=minimize(objective,np.zeros(len(b)),jac=True,method='L-BFGS-B',
                         bounds=[(0,None)]*len(b),options=dict(maxiter=90,gtol=1e-9,ftol=1e-13))
            step=AB@((sol.x/norm)[:,None]*A)/np.sqrt(weight)
            step*=min(1.,(.018 if leg else .145)/max(abs(step).max(),1e-10))
            lower,upper=self.m.jnt_range[ids].T
            x[:,cols]=np.clip(x[:,cols]+step,lower,upper)
            moved=True
        return moved

    def reconcile(self,x,support,world_object,active,onset,seed):
        self.support=support
        self.geometry()
        raw=self.parent
        self.world_object=world_object
        self.target=raw.copy()
        if self.allow_translation and len(active)==2:
            # A sideways retreat can put a forearm inside the crate. Prefer
            # stepping straight back, and verify every non-arm obstruction.
            direction=Rotation.from_quat(raw[onset,[4,5,6,3]]).as_matrix()[:2,0].copy()
            direction/=np.linalg.norm(direction)
            y=x.copy()
            right=np.array([direction[1],-direction[0]])
            # Centre a bimanual load between the shoulders during transport.
            moving=np.linalg.norm(np.gradient(world_object,axis=0)*30,axis=1)>.05
            center=np.median((world_object[moving]-raw[moving,:3])[:,:2]@right)
            choices=sorted((dist+1.7*abs(lateral-center),dist,lateral)
                           for dist in np.arange(.19,.441,.015)
                           for lateral in np.arange(-.21,.176,.035))
            for _,dist,lateral in choices:
                offset=-direction*dist+right*lateral
                y[:,:2]=raw[:,:2]+offset
                for i in list(range(onset,self.N))+list(range(onset)):
                    self.pose(y,i,0)
                    if any(self.rigid_conflict(u,v) for u,v in self.contacts()):break
                else:
                    if not any(self.rigid_conflict(u,v) for _,_,u,v in self.scan(y,4)):
                        x[:,:2]=y[:,:2]
                        seed['placement']['offset_xy_m']=offset.tolist()
                        break
        elif self.allow_translation and not self.carry_floor(onset) and any('room' in (self.kinds[a],self.kinds[b])
                and not (self.arm(a) or self.arm(b)) and self.rigid_conflict(a,b)
                for t,_,a,b in self.scan(raw,1)):
            # A hip intersecting the table also leaves the hanging hand
            # below the edge. Test clearance at a slightly larger retreat.
            direction=Rotation.from_quat(raw[onset,[4,5,6,3]]).as_matrix()[:2,0].copy()
            candidate=x.copy()
            candidate[:,:2]-=.052*direction/np.linalg.norm(direction)
            if not any(self.rigid_conflict(a,b) for _,_,a,b in self.scan(candidate,4)):
                x=candidate
                seed['placement']['offset_xy_m']=(x[0,:2]-raw[0,:2]).tolist()
        x[:,19:]=raw[:,19:]
        self.reach_targets(x,active,onset)
        # Warm-start the two arms independently, only including the waist if
        # a task target still cannot be reached. Avoid the old window edits.
        for s in self.hand:
            if s in active:
                self.sweep_local(x,s,'aim',self.arm_ids(s),self.pull>.001)
                ids=self.landmarks[s][0]
                unlock=np.zeros(self.N,bool)
                for i in np.flatnonzero(self.carry):
                    self.set_pose(x[i],i)
                    unlock[i]=np.linalg.norm(self.d.xpos[ids[-1]]-self.goals[s][i])>.035
                if unlock.any():
                    extended=list(self.arm_ids(s))+[j for j,n in enumerate(self.names) if 'waist' in n]
                    self.sweep_local(x,s,'aim_torso',extended,unlock)
        # If a hand is inside the hip, move it to the anatomically outward
        # side first. Restrict this seed to the affected time interval.
        for side in self.hand:
            mask=np.zeros(self.N)
            for t,dep,u,v in self.scan(x,1):
                if side in (self.arm(u),self.arm(v)) and self.kinds[u]==self.kinds[v]=='robot':
                    mask[int(t)]=max(mask[int(t)],min(.22,dep*4))
            j=self.m.joint(side+'_shoulder_roll_joint').id
            col=self.m.jnt_qposadr[j]
            roll=gaussian_filter1d(maximum_filter1d(mask,13),5.)
            x[:,col]=np.clip(x[:,col]+(1 if side=='left' else -1)*roll,*self.m.jnt_range[j])
        # Suppress high-frequency edits, retaining low-frequency task motion.
        cols=np.flatnonzero(np.max(abs(x-raw),axis=0)>1.e-9)
        cols=cols[cols>=7]
        x[:,cols]=raw[:,cols]+gaussian_filter1d(x[:,cols]-raw[:,cols],3.3,axis=0,mode='nearest')
        x[:,cols]=gaussian_filter1d(x[:,cols],1.05,axis=0,mode='nearest')
        x[:,7:]=np.clip(x[:,7:],*self.m.jnt_range[1:].T)
        # Give a non-task arm an outward initialization when the object
        # intersects its elbow or hand. Do not change the task arm.
        mask=np.zeros(self.N)
        for t,dep,u,v in self.scan(x,1):
            if ('left' not in active and 'left' in (self.arm(u),self.arm(v))
                    and 'object' in (self.kinds[u],self.kinds[v])):
                mask[int(t)]=1
        j=self.m.joint('left_shoulder_roll_joint').id
        col=self.m.jnt_qposadr[j]
        x[:,col]=np.clip(x[:,col]+.48*gaussian_filter1d(maximum_filter1d(mask,29),7.),*self.m.jnt_range[j])
        smooth,jerk=temporal_cost(self.N)
        self.kernel=np.linalg.inv(smooth+jerk)
        for stride,count in [(1,16),(1,12),(2,7),(8,6)]:
            if count==12:
                for s in active:self.close_gap(x,s)
            for i in range(count):
                if not self.separate(x,stride,i):break
            for i in range(self.N):
                self.pose(x,i,0)
                x[i,2]+=.0001-self.support()
        errors=np.zeros(self.N)
        for t,d,a,b in self.scan(x,8):
            if 'object' not in (self.kinds[a],self.kinds[b]) and any('ankle' in self.body(g) for g in (a,b)) and any(g in self.support_geoms for g in (a,b)):
                errors=np.maximum(errors,(d+.00005)*np.exp(-.5*((np.arange(self.N)-t)/3.)**2))
        if max(errors)<.001:x[:,2]+=errors
        hits=self.scan(x,8)
        print('SEPARATION',len(hits),self.stats(hits)['peak_m'],flush=True)
        seed.update(residual=self.stats(self.scan(x,4)),final_240hz=self.stats(hits),
                    initial_translation_m=(x[0,:3]-raw[0,:3]).tolist(),support_range_m=self.frame_support(x))
        for s,values in self.record(x).items():
            seed['contact_recovery'][s]['candidate_gap_m']=values
        return x,seed

    def carry_floor(self,onset):
        return self.world_object[onset,2]<.35

    def finish(self,x,support,world_object,active,onset,seed):
        """Repair local residuals, then approach only with checked feasible steps."""
        self.support=support
        self.geometry()
        raw=self.parent
        self.world_object=world_object
        self.reach_targets(x,active,onset)
        def floor_clear(y):
            errors=np.zeros(self.N)
            for t,d,a,b in self.scan(y,8):
                if (a in self.support_geoms or b in self.support_geoms) and any('ankle' in self.body(g) for g in (a,b)):
                    errors=np.maximum(errors,(d+.000025)*np.exp(-.5*((np.arange(self.N)-t)/2.)**2))
            return errors
        errs=floor_clear(x)
        if self.allow_translation and errs.max()>.0008:
            # A subframe sole sweep can catch the edge of the mat. Try a few
            # millimetres of rigid XY before allowing any vertical correction.
            for delta in (.003,.007,.015):
                for direction in ((1,0),(-1,0),(0,1),(0,-1)):
                    y=x.copy()
                    y[:,:2]+=delta*np.array(direction)
                    for i in range(self.N):
                        self.pose(y,i,0)
                        y[i,2]+=.00008-self.support()
                    if any(self.rigid_conflict(a,b) for _,_,a,b in self.scan(y,2)):
                        continue
                    dy=floor_clear(y)
                    if dy.max()<.0008:
                        x,errs=y,dy
                        break
                if errs.max()<.0008:break
        if errs.max()<.0008:x[:,2]+=errs
        hits=self.scan(x,8)
        for radius in (12,18,8,14,10,6,12,18,8,5,14,9):
            if not hits:break
            event=max(hits,key=lambda h:h[1])
            if not (self.arm(event[2]) or self.arm(event[3])):break
            self.displace(x,hits,event,8,radius)
            hits=self.scan(x,8)
        print('CLEARANCE',len(hits),self.stats(hits)['peak_m'],flush=True)
        gains={}
        if not hits:
            # A small secondary attraction toward the true parent prevents
            # swing of untouched joints while refining the arm surface gap.
            self.parent=.94*x+.06*raw
            for s in active:
                ids=self.arm_ids(s)
                cols=self.m.jnt_qposadr[ids]
                accepted=0
                start,end=np.flatnonzero(self.carry)[[0,-1]]
                for offset in (0,12,4):
                    for i in range(start-12+offset,end+1,24):
                        a,b=max(0,i),min(i+36,self.N)
                        if b-a<5 or not self.carry[a:b].any():continue
                        if self.patch(x,s,self.carry,a,b):accepted+=1
                gains[s]=accepted
            self.parent=raw
        final=self.scan(x,8)
        if not hits:assert not final
        seed.update(residual=self.stats(self.scan(x,4)),final_240hz=self.stats(final),
                    initial_translation_m=(x[0,:3]-raw[0,:3]).tolist(),support_range_m=self.frame_support(x),
                    accepted_surface_steps=gains)
        seed['placement']['offset_xy_m']=(x[0,:2]-raw[0,:2]).tolist()
        seed['placement']['support_adjustment_m']=(x[:,2]-raw[:,2]).tolist()
        seed['placement']['support_range_m']=seed['support_range_m']
        for s,values in self.record(x).items():
            seed['contact_recovery'][s]['candidate_gap_m']=values
        print('VERIFIED',len(final),gains,flush=True)
        return x,seed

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
            center[2]=hi[2]+.032
        for s in active:
            direction=across*(1 if s=='left' else -1)
            extent=np.max((pts-center)@direction)
            offset=center+direction*(extent+(.002 if len(active)==2 else .022))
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
        early=stage in ('reach','aim','aim_torso')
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
                        if s!=side and stage not in ('torso','aim_torso'):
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
                if stage.startswith('aim'):continue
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
