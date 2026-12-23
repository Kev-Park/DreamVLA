"""Contact-normal IK with short overlapping, jerk-regularized G1 windows.

The iterate is a correction to a fixed, registered trajectory. Joint increments
are radians, free translations are world metres. MuJoCo contacts and Jacobians
are both evaluated in scene coordinates. No object or scene motion is optimized.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix, diags, kron
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class Horizon:
    length: int = 64
    lookahead: int = 20
    history: int = 3
    padding: int = 18

    def spans(self, start, stop):
        """Optimization interval, then first uncommitted index after solve."""
        while start < stop:
            end = min(start + self.length, stop)
            cut = end if end == stop else end - self.lookahead
            yield start, end, cut
            start = cut


def intervals(frames, n, padding):
    """Group overlapping edit regions. Preserve the original first pose."""
    groups = []
    for t in sorted(frames):
        a, b = max(1, int(np.floor(t)) - padding), min(n, int(np.ceil(t)) + padding + 1)
        if groups and a <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], b)
        else:
            groups.append([a, b])
    return groups


def metric(length, scale):
    """Temporal metric for correction size, velocity, acceleration and jerk."""
    H = diags(np.ones(length))
    for coeff, w in (([-1., 1.], 18.), ([1., -2., 1.], 160.),
                     ([-1., 3., -3., 1.], 520.)):
        k = len(coeff)
        if k <= length:
            D = diags(coeff, range(k), shape=(length-k+1, length))
            H += w * D.T @ D
    return kron(H, diags(np.square(scale)), format='csr')


def blend_row(a, b, alpha):
    """Linear joints and translation, normalized shortest-arc quaternion."""
    x = (1-alpha)*a + alpha*b
    if a[3:7] @ b[3:7] < 0:
        x[3:7] -= 2*alpha*b[3:7]
    x[3:7] /= np.linalg.norm(x[3:7])
    return x


def constrained_increment(lhs, rhs, lo, hi):
    """Re-solve the coupled system when a joint reaches a stop.

    Simply clipping a saturated ankle after IK invalidates the foot Jacobian.
    Eliminate newly saturated variables and redistribute their motion.
    """
    free = np.ones(len(rhs),bool)
    inc = np.zeros(len(rhs))
    for _ in range(8):
        if not free.any():
            break
        if free.all():
            inc[:] = spsolve(lhs,rhs)
        else:
            ix = np.flatnonzero(free)
            inc[free] = 0.
            inc[free] = spsolve(lhs[ix][:,ix],(rhs-lhs@inc)[ix])
        blocked = free & ((inc < lo-1e-9) | (inc > hi+1e-9))
        if not blocked.any():
            break
        free[blocked] = False
        np.clip(inc,lo,hi,out=inc)
    return np.clip(inc,lo,hi)


class WindowRepair:
    def __init__(self, model, data, set_pose, kinds, world_R, object_local, parent, names):
        import mujoco
        self.mj = mujoco
        self.m, self.d = model, data
        self.set_pose, self.kinds, self.R = set_pose, kinds, world_R
        self.parent, self.track = parent, object_local
        self.names = names
        self.N = len(parent)
        self.h = Horizon()
        self.feet = [model.body(s+'_ankle_roll_link').id for s in ('left','right')]
        self.ankles = []
        for i, row in enumerate(parent):
            set_pose(row, i)
            self.ankles.append((data.xpos[self.feet].copy(),data.xmat[self.feet].copy().reshape(2,3,3)))
        self.logs = []

    def pose(self, x, i, u):
        if u:
            self.set_pose(blend_row(x[i], x[i+1], u), i)
            obj = blend_row(self.track[i], self.track[i+1], u)
            self.d.mocap_pos[0] = obj[:3]
            self.d.mocap_quat[0] = obj[3:7]
        else:
            self.set_pose(x[i], i)
        self.mj.mj_fwdPosition(self.m,self.d)

    def contacts(self):
        """Deepest contact per geom pair. Normal points from geom 1 to 2."""
        pairs = {}
        for ct in self.d.contact:
            if ct.dist >= -1e-6:
                continue
            a,b = map(int,ct.geom)
            if 'robot' not in (self.kinds[a],self.kinds[b]):
                continue
            if (a,b) not in pairs or pairs[a,b][0] < -ct.dist:
                pairs[a,b] = (-float(ct.dist),ct.pos.copy(),ct.frame[:3].copy())
        return pairs

    def scan(self, x, stride, begin=0, end=None):
        end = self.N if end is None else end
        hits = []
        for step in range(begin*stride,min(end*stride,(self.N-1)*stride+1)):
            i,j = divmod(step,stride)
            self.pose(x,i,j/stride)
            for (a,b),(depth,_,_) in self.contacts().items():
                hits.append((step/stride,depth,a,b))
        return hits

    def stats(self, hits):
        affected = {}
        for t,depth,a,b in hits:
            key = ' / '.join(self.m.geom(g).name or str(g) for g in (a,b))
            cur = affected.setdefault(key,dict(peak_m=0.,time_frame=t,count=0))
            cur['count'] += 1
            if cur['peak_m'] < depth:
                cur.update(peak_m=depth,time_frame=t)
        return dict(samples_over_1mm=len({t for t,d,_,_ in hits if d>.001}),
                    samples_over_1um=len({t for t,*_ in hits}),
                    peak_m=max((h[1] for h in hits),default=0.),pairs=affected)

    def channels(self, hits):
        # A waist rotation cannot move the hips. Permit local pelvis translation
        # and both leg chains only if an actual lower-body pair calls for it.
        sides, lower = set(), False
        for _,_,a,b in hits:
            limb_pair = any(self.kinds[g]=='robot' and any(w in self.m.body(self.m.geom_bodyid[g]).name
                            for w in ('hand','wrist','elbow','shoulder')) for g in (a,b))
            for g in (a,b):
                if self.kinds[g] != 'robot':
                    continue
                body = self.m.body(self.m.geom_bodyid[g]).name
                if not limb_pair and any(w in body for w in ('hip','pelvis','knee','ankle')):
                    lower = True
                for side in ('left','right'):
                    if body.startswith(side+'_') and any(w in body for w in ('hand','wrist','elbow','shoulder')):
                        sides.add(side)
        if not sides:
            sides = {'left','right'}
        ids = [j for j,n in enumerate(self.names) if j and (
            any(n.startswith(s+'_') and any(w in n for w in ('wrist','shoulder','elbow','hand')) for s in sides)
            or (lower and any(w in n for w in ('ankle','knee','hip'))))]
        self.lower = lower
        self.cols = np.array(([0,1,2] if lower else []) + list(self.m.jnt_qposadr[ids]),int)
        self.dofs = np.array(([0,1,2] if lower else []) + list(self.m.jnt_dofadr[ids]),int)
        self.lo,self.hi = self.m.jnt_range[ids].T
        self.scale = np.array(([1.,1.,1.5] if lower else []) + [
            .12 if 'hand' in self.names[j] else .105 if 'wrist' in self.names[j]
            else .18 if 'shoulder' in self.names[j] else .15 for j in ids])
        self.k = len(self.cols)
        self.labels = (['root_x','root_y','root_z'] if lower else []) + [self.names[j] for j in ids]

    def foot_error(self, x, a, b):
        largest = 0.
        angular = 0.
        for i in range(a,b):
            self.set_pose(x[i],i)
            target,rot = self.ankles[i]
            largest = max(largest,float(np.linalg.norm(self.d.xpos[self.feet]-target,axis=1).max()))
            rv = Rotation.from_matrix(rot @ self.d.xmat[self.feet].reshape(2,3,3).transpose(0,2,1))
            angular = max(angular,float(rv.magnitude().max()))
        return largest,angular

    def reduced(self, J):
        J = J[:,self.dofs].copy()
        if self.lower:
            J[:,:3] = J[:,:3] @ self.R.T
        return J

    def point_jac(self, body, point):
        J = np.zeros((3,self.m.nv))
        if body:
            self.mj.mj_jac(self.m,self.d,J,None,point,body)
        return self.reduced(J)

    def system(self, x, start, end, subdiv, escape):
        """Project contact points to local separating planes and linearize FK."""
        width = (end-start)*self.k
        rr,cc,vals,rhs = [],[],[],[]
        def add(i,u,J,target,weight):
            idx = len(rhs)
            for frame,factor in ((i,1-u),(i+1,u)):
                if not factor or frame<start or frame>=end:
                    continue
                row,col = np.nonzero(J)
                rr.extend(row+idx)
                cc.extend(col+(frame-start)*self.k)
                vals.extend((weight*factor)*J[row,col])
            rhs.extend(weight*np.atleast_1d(target))

        active = []
        foot_err = 0.
        for step in range(max(0,(start-1)*subdiv+1),min(end*subdiv,(self.N-1)*subdiv+1)):
            i,j = divmod(step,subdiv)
            u = j/subdiv
            self.pose(x,i,u)
            if self.lower and not j:
                refpos,refrot = self.ankles[i]
                for h,body in enumerate(self.feet):
                    jp,jr = np.zeros((2,3,self.m.nv))
                    self.mj.mj_jacBody(self.m,self.d,jp,jr,body)
                    diff = refpos[h]-self.d.xpos[body]
                    angle = Rotation.from_matrix(refrot[h]@self.d.xmat[body].reshape(3,3).T).as_rotvec()
                    foot_err = max(foot_err,np.linalg.norm(diff),.125*np.linalg.norm(angle))
                    add(i,0,self.reduced(jp),diff,400.)
                    add(i,0,self.reduced(jr),angle,70.)
            # A single robot link can hit many small convex parts of one object.
            # Limit duplicate targets with nearly parallel separating normals.
            directions = {}
            pairs = sorted(self.contacts().items(),key=lambda e:-e[1][0])
            for (a,b),(depth,point,n) in pairs:
                ba,bb = int(self.m.geom_bodyid[a]),int(self.m.geom_bodyid[b])
                active.append((i+u,depth,a,b))
                # If individual bars trap a finger, use the wrist-to-object
                # escape direction as a second IK initialization, then recheck
                # exact geometry. No simplified solid replaces the final test.
                forced = False
                if escape and 'object' in (self.kinds[a],self.kinds[b]):
                    body = ba if self.kinds[a]=='robot' else bb
                    name = self.m.body(body).name
                    if any(w in name for w in ('hand','wrist','hip','pelvis')):
                        if 'hip' in name or 'pelvis' in name:
                            anchor = self.m.body('pelvis').id
                        else:
                            anchor = self.m.body(name.split('_')[0]+'_wrist_yaw_link').id
                        direct = self.d.xpos[anchor]-self.d.mocap_pos[0]
                        if 'hip' in name or 'pelvis' in name:
                            direct -= self.R[2]*(direct@self.R[2])
                        if np.linalg.norm(direct) > 1e-6:
                            n = direct/np.linalg.norm(direct)*(1 if body==bb else -1)
                            forced = True
                past = directions.setdefault((ba,bb),[])
                if any(n@p>.965 for p in past):
                    continue
                past.append(n)
                grad = n @ (self.point_jac(bb,point)-self.point_jac(ba,point))
                if np.linalg.norm(grad) < 1e-8:
                    continue
                # Orthogonal projection along the contact normal. Both bodies
                # contribute to the relative Jacobian for self-intersections.
                amount = min(.032, depth + (.005 if forced else .0012))
                add(i,u,grad[None,:],np.array([amount]),12. if not j else 8.)
        A = coo_matrix((vals,(rr,cc)),shape=(len(rhs),width)).tocsr()
        return A,np.asarray(rhs),active,foot_err

    def window(self, x, start, end, stop, subdiv, escape):
        # Only free rows are decision variables. Preceding poses remain fixed.
        # On the last window also pin any clean future frames for a smooth exit.
        a = max(0,start-self.h.history)
        b = min(self.N,end+self.h.history) if end==stop else end
        cols = self.cols
        H = metric(b-a,self.scale)
        sl = slice((start-a)*self.k,(end-a)*self.k)
        Hfree = H[sl,sl].tocsr()
        root = 3 if self.lower else 0
        joint = cols[root:]
        cap = np.array(([.018,.018,.008] if self.lower else [])+[.105]*len(joint))
        orig = self.parent[start:end]
        best = None
        for it in range(26):
            A,rhs,hits,foot = self.system(x,start,end,subdiv,escape and it<4)
            depths = {}
            for t,dep,*_ in hits:
                depths[t] = max(depths.get(t,0),dep)
            peak = max(depths.values(),default=0.)
            delta = (x[a:b,cols]-self.parent[a:b,cols]).ravel()
            score = (max(0.,foot-.00008)+peak, sum(depths.values()),float(delta@(H@delta)))
            if best is None or score<best[0]:
                best = (score,x[start:end,cols].copy(),it,len(depths),float(foot))
            if peak<1e-6 and foot<.000035:
                break
            # Minimize displacement/derivatives and the residual to the
            # projected surface, with a proximal term on the correction update.
            damping = .016 if hits else .0001
            lhs = Hfree + A.T@A
            v = A.T@rhs - damping*(H@delta)[sl]
            l = self.lo - x[start:end,joint]
            h = self.hi - x[start:end,joint]
            if root:
                offset = orig[:,:3]-x[start:end,:3]
                l = np.c_[offset+[-.15,-.15,-.08],l]
                h = np.c_[offset+[.15,.15,.025],h]
            step = constrained_increment(lhs,v,l.ravel(),h.ravel()).reshape(end-start,self.k)
            if not np.isfinite(step).all():
                raise FloatingPointError('Nonfinite window IK update')
            step /= max(1.,float(np.max(abs(step)/cap)))
            if np.max(abs(step))<1e-9:
                break
            rows = x[start:end]
            rows[:,cols] += step
            rows[:,joint] = np.clip(rows[:,joint],self.lo,self.hi)
            if root:
                # Local translation only. Keep root orientation unchanged.
                rows[:,:3] = orig[:,:3] + np.clip(rows[:,:3]-orig[:,:3],
                                                  [-.15,-.15,-.08],[.15,.15,.025])
        x[start:end,cols] = best[1]
        return dict(start=start,stop_exclusive=end,best_iteration=best[2],iterations=it+1,
                    residual_samples=best[3],support_error_m=best[4],score=best[0][0])

    def run(self):
        x = self.parent.copy()
        initial = self.scan(x,4)
        hits = initial
        # Increase temporal resolution after the initial coarse repair.
        # Re-open only residual collision regions. Keep the best verified pass.
        for attempt,(subdiv,escape) in enumerate(((2,False),(4,False),(4,True),(4,False))):
            if not hits:
                break
            groups = intervals([h[0] for h in hits],self.N,self.h.padding)
            for first,stop in groups:
                current = [h for h in hits if first-1<=h[0]<stop]
                if not current:
                    continue
                self.channels(current)
                saved = x[first:stop].copy()
                windows = []
                for start,end,cut in self.h.spans(first,stop):
                    result = self.window(x,start,end,stop,subdiv,escape)
                    result['commit_until_exclusive'] = cut
                    windows.append(result)
                    # A hard cut at the lookahead end would splice a solved
                    # offset directly to zero. Fade the warm start back to the
                    # parent before the next solve. It rechecks the entire fade.
                    if cut<end:
                        u = np.linspace(0.,1.,end-cut)[:,None]
                        alpha = u**3*(10.-15.*u+6.*u**2)
                        x[cut:end] += alpha*(saved[cut-first:end-first]-x[cut:end])
                after = self.scan(x,4,first-1,stop)
                def score(events):
                    largest = {}
                    for t,dep,*_ in events:
                        largest[t] = max(largest.get(t,0.),dep)
                    depths = np.asarray(list(largest.values()))
                    return (int(sum(depths>.001)),float(depths@depths),len(depths))
                # Compare the same parent/candidate interval, including seams.
                drift,rotation = self.foot_error(x,first,stop)
                accepted = score(after)<score(current) and drift<.00035 and rotation<.002
                if not accepted:
                    x[first:stop] = saved
                log=dict(pass_index=attempt,range_half_open=[first,stop],channels=self.labels,
                         escape_seed=escape,subdivisions=subdiv,windows=windows,
                         foot_drift_m=drift,foot_angle_rad=rotation,
                         before=score(current),after=score(after),kept=accepted)
                self.logs.append(log)
                print('WINDOW',attempt,first,stop,log['before'],log['after'],accepted,flush=True)
            hits = self.scan(x,4)
        assert np.array_equal(x[0],self.parent[0])
        assert np.array_equal(x[:,3:7],self.parent[:,3:7])
        return x,dict(horizon=self.h.__dict__,windows=self.logs,
                      original=self.stats(initial),residual=self.stats(hits),
                      sample_hz=120,reference_hz=30,first_frame_fixed=True,
                      residual_frames=sorted({h[0] for h in hits}),
                      scope='Native MuJoCo convex contacts, four samples per interval. Local normal projection, no global closest-pose guarantee.')

    def compare(self,x,camera):
        """Paired support, continuous-time proxies and landmark drift at 30 Hz."""
        K=np.asarray(camera['intrinsics'],float).copy()
        K[:2]*=np.array([305/K[0,2],240/K[1,2]])[:,None]
        C=np.asarray(camera['position'])
        V=np.asarray(camera['camera_to_world_rotation'])
        # When the root has world translation p and local translation q,
        # p - Rq is the constant offset of the scene transform.
        self.set_pose(x[0],0)
        origin=x[0,:3]-self.R@self.d.qpos[:3]
        ids = [self.m.body(s+'_'+name+'_link').id for s in ('left','right')
               for name in ('ankle_roll','elbow','wrist_yaw','hand_middle_1')]
        def positions(y):
            pts=[]
            for i,row in enumerate(y):
                self.set_pose(row,i)
                pts.append(self.d.xpos[ids]@self.R.T+origin)
            return np.asarray(pts)
        def project(points):
            uv=((points-C)@V)@K.T
            assert uv[...,2].min()>0.
            return uv[...,:2]/uv[...,2:]
        before,after=positions(self.parent),positions(x)
        move=np.linalg.norm(after-before,axis=-1)
        pixels=np.linalg.norm(project(after)-project(before),axis=-1)
        metrics={}
        for j,label in enumerate(('ankle','elbow','wrist','middle_finger')):
            dist=move[:,j::4]
            im=pixels[:,j::4]
            metrics[label]=dict(max_m=float(dist.max()),median_m=float(np.median(dist)),
                                mean_px=float(im.mean()),max_px=float(im.max()))
        def motion(y,pts):
            root,joint=y[:,:3],y[:,7:]
            def derivatives(a):
                return [float(np.max(np.abs(np.diff(a,n=k,axis=0))))*30**k for k in (1,2,3)]
            ankles=pts[:,[0,4],:2]
            wrists=pts[:,[2,6]]
            Q=Rotation.from_quat(self.track[:,[4,5,6,3]]).as_matrix()
            obj=self.track[:,:3]@self.R.T+origin
            relative=(wrists-obj[:,None,:])@(self.R@Q)
            changing=np.linalg.norm(np.diff(obj,axis=0),axis=1)*30>.05
            speeds=np.linalg.norm(np.diff(relative,axis=0),axis=-1)*30
            return dict(root_derivatives=derivatives(root),joint_derivatives=derivatives(joint),
                        max_ankle_xy_step_m=float(np.linalg.norm(np.diff(ankles,axis=0),axis=-1).max()),
                        mean_relative_wrist_speed_m_s=speeds[changing].mean(0).tolist() if changing.any() else None,
                        joint_jerk_rms_rad_s3=float(np.sqrt(np.mean((np.diff(joint,n=3,axis=0)*30**3)**2))))
        dq=x-self.parent
        return dict(landmarks=metrics,foot_error_m_rad=self.foot_error(x,0,len(x)),
                    parent=motion(self.parent,before),candidate=motion(x,after),
                    max_root_delta_m=float(np.linalg.norm(dq[:,:3],axis=1).max()),
                    max_joint_delta_rad=float(abs(dq[:,7:]).max()),
                    delta_by_joint_rad={n:float(abs(dq[:,6+j]).max()) for j,n in enumerate(self.names) if j},
                    changed_frames=int(np.sum(abs(dq).max(axis=1)>1e-8)),
                    root_delta_m=dq[:,:3].tolist(),
                    derivative_order='Max component speed, acceleration and jerk. Root in metres, joints in radians, time in seconds.',
                    source='Parent and repaired G1, matching source camera at 610 x 480. Pixel error relative to registered parent, no human ground truth.')
