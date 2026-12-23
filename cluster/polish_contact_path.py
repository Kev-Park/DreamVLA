"""Local contact repairs on a previously reviewed, supported IK seed.

The constrained windows can leave an isolated intersection where the surface
normal flips between adjacent convex parts. Search smooth displacements of the
affected arm, checking the entire edited interval for every accepted update.
"""
from math import ceil
import numpy as np
from scipy.ndimage import gaussian_filter1d
from project_contact_path import PlacedRepair


def bell(t,center,radius):
    u=np.clip(1.-np.abs(t-center)/radius,0.,1.)
    return u**3*(10.-15.*u+6.*u**2)


def rays(normal):
    yield normal
    yield -normal
    for i in range(40):
        z=(2*i+1)/40-1.
        a=2.399963229728653*i
        r=(1.-z*z)**.5
        yield np.array([r*np.cos(a),r*np.sin(a),z])


class ArmPolish(PlacedRepair):
    def arm_ids(self,side):
        return np.array([i for i,n in enumerate(self.names) if n.startswith(side+'_') and
                         any(k in n for k in ('shoulder','elbow','wrist'))])

    def depths(self,x,steps,stride,stop):
        cost=0.
        for step in steps:
            self.pose(x,step//stride,(step%stride)/stride)
            worst=max((d for d,_,_ in self.contacts().values()),default=0.)
            cost+=worst**2
            if cost>=stop and cost>0.:
                break
        return cost

    def displace(self,x,hits,event,stride,radius):
        t,dep,a,b=event
        side=self.arm(a) or self.arm(b)
        if not side:
            return False
        first=max(1,int(t-radius))
        end=min(self.N,ceil(t+radius)+1)
        steps=range((first-1)*stride,min(end*stride,(self.N-1)*stride+1))
        selected={int(round(tt*stride)) for tt,_,_,_ in hits if int(round(tt*stride)) in steps}
        order=sorted(steps,key=lambda k:(k not in selected,abs(k-t*stride)))
        base=self.depths(x,order,stride,np.inf)
        if not base:
            return False
        step=int(round(t*stride))
        self.pose(x,step//stride,(step%stride)/stride)
        _,p,normal=self.contacts()[a,b]
        ids=self.arm_ids(side)
        cols=self.m.jnt_qposadr[ids]
        body=int(self.m.geom_bodyid[a if self.arm(a) else b])
        if self.arm(a):
            normal=-normal
        J=np.zeros((3,self.m.nv))
        self.mj.mj_jac(self.m,self.d,J,None,p,body)
        J=J[:,self.m.jnt_dofadr[ids]]
        inverse=J.T@np.linalg.inv(J@J.T+.006*np.eye(3))
        lo,hi=self.m.jnt_range[ids].T
        blend=bell(np.arange(first,end),t,radius)[:,None]
        if first==1:
            if t<radius:
                blend*=bell(np.minimum(np.arange(first,end),t),t,max(t,1.))[:,None]
        orig=x[first:end,cols].copy()
        best=orig
        cost=base
        movement=1e9
        for amount in np.geomspace(max(.0003,dep),max(.055,dep*5.),8):
            for direction in rays(normal):
                change=inverse@(direction*amount)
                if np.max(np.abs(change))>.32:
                    continue
                y=np.clip(orig+blend*change,lo,hi)
                size=np.linalg.norm(y-orig)
                if not cost and size>=movement:
                    continue
                x[first:end,cols]=y
                test=self.depths(x,order,stride,cost)
                if test<cost-1e-15 or (not test and size<movement):
                    best,cost,movement=y,test,size
            if not cost:
                break
        x[first:end,cols]=best
        if cost<base:
            print('DISPLACE',side,t,radius,base,cost,flush=True)
            return True
        return False

    def sweep(self,x,stride):
        # Reduce the offset to the original trajectory wherever the whole
        # interval remains collision-free. Every update tapers through two
        # continuous derivatives. Never touch an arm with no prior correction.
        count=0
        for side in ('left','right'):
            ids=self.arm_ids(side)
            cols=self.m.jnt_qposadr[ids]
            for radius,gain in ((16,.7),(9,.38),(7,.17)):
                delta=x[:,cols]-self.parent[:,cols]
                smoothed=gaussian_filter1d(delta,2.,axis=0,mode='nearest')
                goal=self.parent[:,cols]+(1.-gain)*smoothed
                lo,hi=self.m.jnt_range[ids].T
                peak=np.max(abs(delta),axis=1)
                for center in range(radius,self.N+radius,radius):
                    c=min(center,self.N-1)
                    first=max(1,c-radius)
                    end=min(self.N,c+radius+1)
                    if peak[first:end].max()<.004:
                        continue
                    weights=bell(np.arange(first,end),c,radius)[:,None]
                    old=x[first:end,cols].copy()
                    steps=range((first-1)*stride,min(end*stride,(self.N-1)*stride+1))
                    times=sorted(steps,key=lambda k:abs(k/stride-c))
                    for alpha in (1.,.45,.16):
                        proposed=np.clip(old+alpha*weights*(goal[first:end]-old),lo,hi)
                        proposed[peak[first:end]<1e-8]=old[peak[first:end]<1e-8]
                        delta0=old-self.parent[first:end,cols]
                        delta1=proposed-self.parent[first:end,cols]
                        def objective(z):
                            return sum(w*np.sum(np.diff(z,n=k,axis=0)**2)
                                       for k,w in enumerate((1.,18.,160.,520.)))
                        if objective(delta1)>=objective(delta0):
                            continue
                        x[first:end,cols]=proposed
                        if self.depths(x,times,stride,0.)==0.:
                            count+=1
                            break
                        x[first:end,cols]=old
        return count

    def polish(self,seed,log):
        x=seed.copy()
        stride=8
        start=self.scan(x,stride)
        hits=start
        for radius in (14,10,18,7,21):
            for _ in range(9):
                if not hits:
                    break
                event=max(hits,key=lambda e:e[1])
                if not self.displace(x,hits,event,stride,radius):
                    break
                hits=self.scan(x,stride)
            if not hits:
                break
        count=self.sweep(x,stride)
        assert np.array_equal(x[:,:22],seed[:,:22]) and np.array_equal(x[0],seed[0])
        final=self.scan(x,stride)
        check=self.scan(x,4)
        log.update(residual=self.stats(check),residual_frames=sorted({h[0] for h in check}),
                   seed_240hz=self.stats(start),final_240hz=self.stats(final),
                   smoothed_patches=count,remaining_240hz_frames=sorted({h[0] for h in final}))
        print('POLISHED',len(start),len(final),count,flush=True)
        return x,log
