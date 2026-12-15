"""Positive convex-polytope distance with an independent support-plane bound.

Zero means overlap/touching, never penetration depth. Original box/compiled
convex-mesh geometry is preserved. Unsupported primitives fail explicitly.
"""
import itertools
import mujoco
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull


class ConvexDistances:
    def __init__(self, model):
        self.model = model
        self.cache = {}
        self.refined_queries = []

    def polytope(self, g):
        if g not in self.cache:
            m = self.model
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                v = np.array(list(itertools.product((-1., 1.), repeat=3))) * m.geom_size[g]
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = int(m.geom_dataid[g]); start = int(m.mesh_vertadr[mesh]); count = int(m.mesh_vertnum[mesh])
                v = np.array(m.mesh_vert[start:start+count], dtype=float)
            else:
                raise ValueError(f'Unsupported convex query geometry: {m.geom(g).name}')
            hull = ConvexHull(v*1000)
            self.cache[g] = (v[hull.vertices]*1000, hull.equations.copy())
        return self.cache[g]

    def distance(self, data, g, h, limit=.02):
        va, pa = self.polytope(g); vb, pb = self.polytope(h)
        ra = data.geom_xmat[g].reshape(3,3); rb = data.geom_xmat[h].reshape(3,3)
        transform = rb.T @ ra
        translation = rb.T @ (data.geom_xpos[g]-data.geom_xpos[h])*1000
        va = va @ transform.T + translation
        aabb = np.maximum(np.maximum(va.min(0)-vb.max(0), vb.min(0)-va.max(0)), 0)
        if np.linalg.norm(aabb) >= limit*1000:
            return limit
        aa = pa[:,:3] @ transform.T
        ba = -pa[:,3] + aa @ translation
        ab, bb = pb[:,:3], -pb[:,3]
        matrix = np.block([[aa, np.zeros_like(aa)], [np.zeros_like(ab), ab]])
        bounds = np.r_[ba, bb]
        def objective(x):
            delta = x[:3]-x[3:]
            return .5*float(delta@delta), np.r_[delta,-delta]
        seed = np.r_[va.mean(0),vb.mean(0)]
        attempts = []
        # Retry the same convex QP at larger objective scales when numerical
        # convergence fails its independent primal/support-plane certificate.
        # Geometry, feasible set and certificate tolerance stay unchanged.
        for scale in (1., 1000., 1000000.):
            def scaled(x):
                value, gradient = objective(x)
                return scale*value, scale*gradient
            result = minimize(scaled, seed, jac=True, method='SLSQP',
                              constraints=[dict(type='ineq',fun=lambda x:bounds-matrix@x,jac=lambda x:-matrix)],
                              options=dict(ftol=1e-14,maxiter=250))
            x = result.x; violation = float(np.max(matrix@x-bounds))
            delta = x[3:]-x[:3]; upper = float(np.linalg.norm(delta))
            normal = delta/max(upper,1e-30)
            lower = max(0., float(np.min(vb@normal)-np.max(va@normal)))
            attempts.append(dict(scale=scale,violation_mm=violation,lower_mm=lower,upper_mm=upper,message=str(result.message)))
            if violation <= 1e-5 and (upper < 1e-6 or upper-lower <= 1e-4):
                if scale != 1.:
                    self.refined_queries.append(dict(geoms=[int(g),int(h)],attempts=attempts))
                return 0. if upper < 1e-6 else min(limit,upper/1000)
            if violation <= 1e-5: seed=x
        raise ValueError(f'Convex distance remains uncertified after rescaling: {attempts}')



def controls():
    rows = []
    for displacement in (.08, .1, .100000005, .10000005, .1000005, .100005, .1005, .11, .2):
        xml = f'<mujoco><worldbody><geom type="box" size=".05 .05 .05"/><geom type="box" size=".05 .05 .05" pos="{displacement} 0 0"/></worldbody></mujoco>'
        model=mujoco.MjModel.from_xml_string(xml); data=mujoco.MjData(model); mujoco.mj_forward(model,data)
        gap=ConvexDistances(model).distance(data,0,1)
        expected=min(.02,max(0.,displacement-.1))
        assert abs(gap-expected)<1e-7,(gap,expected)
        rows.append(dict(displacement_m=displacement,distance_m=gap,expected_m=expected))
    return rows
