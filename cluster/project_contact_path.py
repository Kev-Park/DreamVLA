"""Fallback placement and smooth arm initialization for unresolved geometric contacts."""
import numpy as np
from window_contact_ik import WindowRepair

ARM = ('shoulder','elbow','wrist','hand')

class PlacedRepair(WindowRepair):
    placement_step = .005
    placement_limit = .15
    def arm(self,g):
        if self.kinds[g]!='robot':
            return None
        label=self.m.body(self.m.geom_bodyid[g]).name
        return label.split('_')[0] if any(k in label for k in ARM) else None

    def rigid_conflict(self,a,b):
        return 'object' in (self.kinds[a],self.kinds[b]) and not (self.arm(a) or self.arm(b))

    def rigid_offset(self,x,events):
        """Find a small horizontal placement with the original gait and supported soles."""
        conflicts=[e for e in events if self.rigid_conflict(*e[2:])]
        self.placement_log={'input_lower_hits':len(conflicts)}
        if not conflicts:
            return np.zeros(2)
        instants=list(dict.fromkeys(int(round(t*4)) for t,_,_,_ in sorted(conflicts,key=lambda e:-e[1])))
        center=instants[0]//4
        away=(x[center,:3]-self.world_object[center])[:2]
        phase=np.arctan2(away[1],away[0])
        directions=phase+(np.pi/12)*np.array([0]+[s*i for i in range(1,12) for s in (1,-1)]+[12])
        y=x.copy()
        tested=0
        def ok(offset,full):
            nonlocal tested
            y[:,:2]=x[:,:2]+offset
            tested+=1
            # Test the most restrictive times first, then all tracked intervals.
            seq=range((self.N-1)*4+1) if full else instants
            for k in seq:
                self.pose(y,k//4,(k%4)/4)
                for a,b in self.contacts():
                    if self.rigid_conflict(a,b):
                        if k not in instants:
                            instants.insert(0,k)
                        return False
                if full and k%4==0 and abs(self.support())>.0035:
                    return False
            return True
        for length in np.arange(self.placement_step,self.placement_limit+.0001,self.placement_step):
            for phi in directions:
                unit=np.array([np.cos(phi),np.sin(phi)])
                shift=length*unit
                if not ok(shift,False) or not ok(shift,True):
                    continue
                lo,hi=length-self.placement_step,length
                for _ in range(3):
                    mid=(lo+hi)/2
                    if ok(mid*unit,False):
                        hi=mid
                    else:
                        lo=mid
                # Keep a submillimetre clearance instead of selecting a tangency.
                if hi+.0005<length and ok((hi+.0005)*unit,True):
                    shift=(hi+.0005)*unit
                self.placement_log.update(search_queries=tested,offset_xy_m=shift.tolist())
                return shift
        self.placement_log.update(search_queries=tested,unresolved=True)
        return np.zeros(2)

    def frame_support(self,x):
        gaps=[]
        for i in range(len(x)):
            self.pose(x,i,0)
            gaps.append(self.support())
        return [float(min(gaps)),float(max(gaps))]

    def prepare(self,x,events):
        # Keep the accepted geometry and camera fixed. Translate the entire
        # robot path once if the pelvis intersects the manipulated object.
        x[:,:2]+=self.rigid_offset(x,events)
        # A shifted step can cross the 2.4 mm mat edge. Re-seat the planted
        # sole against the fixed surfaces before checking between-frame gaps.
        dz = np.zeros(len(x))
        for i in range(len(x)):
            self.pose(x,i,0)
            gap = self.support()
            if abs(gap-.00005)>.00018:
                dz[i] = .00005-gap
        if np.max(abs(dz))>.0036:
            raise RuntimeError('Unsupported change of floor level')
        x[:,2]+=dz
        self.placement_log['support_adjustment_m']=dz.tolist()
        hits=self.scan(x,4)
        floor=[]
        for t,d,a,b in hits:
            if 'object' not in (self.kinds[a],self.kinds[b]) and any(
                'ankle' in self.m.body(self.m.geom_bodyid[g]).name for g in (a,b)):
                floor.append((t,d))
        if floor:
            # Interpolating the first ankle poses can nick a support surface.
            # Limit vertical adaptation to sub-mm clearance near these samples.
            z=np.zeros(len(x))
            for t,d in floor:
                z=np.maximum(z,(d+.000025)*np.exp(-.5*((np.arange(len(x))-t)/3.)**2))
            if z.max()<.00065:
                x[:,2]+=z
                if max(map(abs,self.frame_support(x)))>.00095:
                    x[:,2]-=z
        self.placement_log['support_range_m']=self.frame_support(x)
        return x

    def run_placed(self, support, object_world):
        self.support=support
        self.world_object=object_world
        raw=self.parent
        before=self.scan(raw,4)
        placed=self.prepare(raw.copy(),before)
        print('RIGID',self.placement_log,flush=True)
        # Keep the lower body rigid during subsequent arm-only passes.
        self.parent=placed
        for i,row in enumerate(placed):
            self.set_pose(row,i)
            self.ankles[i]=(self.d.xpos[self.feet].copy(),self.d.xmat[self.feet].copy().reshape(2,3,3))
        x,log=self.run()
        self.parent=raw
        log.update(original=self.stats(before),placement=self.placement_log,
                   initial_translation_m=(x[0,:3]-raw[0,:3]).tolist(),
                   first_frame_fixed=bool(np.array_equal(x[0],raw[0])))
        return x,log
