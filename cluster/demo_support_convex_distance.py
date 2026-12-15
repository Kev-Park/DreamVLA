"""Certified nonnegative sphere/polytope support gaps; preserve foot geometry."""
import mujoco
import numpy as np
from scipy.optimize import minimize
from demo_refined_convex_distance import ConvexDistances as PolytopeDistances, controls as polytope_controls


class ConvexDistances(PolytopeDistances):
    def distance(self, data, g, h, limit=.1):
        sphere = mujoco.mjtGeom.mjGEOM_SPHERE
        if self.model.geom_type[g] != sphere:
            # A supporting face supplies an exact certificate when the nearest
            # vertex projects inside that face. This avoids ill-conditioned
            # QPs for nearly parallel foot/floor surfaces without relaxing any
            # gap tolerance or changing geometry.
            va, _ = self.polytope(g)
            _, planes = self.polytope(h)
            ra = data.geom_xmat[g].reshape(3, 3)
            rb = data.geom_xmat[h].reshape(3, 3)
            points = va @ (rb.T@ra).T + (rb.T@(data.geom_xpos[g]-data.geom_xpos[h]))*1000
            for plane in planes:
                normal, offset = plane[:3], plane[3]
                signed = points@normal+offset
                index = int(np.argmin(signed)); gap = float(signed[index])
                if gap < 0:
                    continue
                projected = points[index]-gap*normal
                if np.max(planes[:, :3]@projected+planes[:, 3]) <= 1e-7:
                    return min(limit, gap/1000)
            return super().distance(data, g, h, limit)
        vertices, planes = self.polytope(h)
        rotation = data.geom_xmat[h].reshape(3, 3)
        center = rotation.T @ (data.geom_xpos[g]-data.geom_xpos[h])*1000
        radius = float(self.model.geom_size[g, 0])*1000
        matrix, bounds = planes[:, :3], -planes[:, 3]
        if np.max(matrix@center-bounds) <= 0:
            return 0.
        seed = vertices.mean(axis=0)
        for scale in (1., 1000., 1000000.):
            def objective(x):
                delta = x-center
                return scale*.5*float(delta@delta), scale*delta
            fit = minimize(objective, seed, jac=True, method='SLSQP',
                           constraints=[dict(type='ineq', fun=lambda x: bounds-matrix@x, jac=lambda x: -matrix)],
                           options=dict(ftol=1e-14, maxiter=250))
            delta = fit.x-center; upper = float(np.linalg.norm(delta))
            normal = delta/max(upper, 1e-30)
            lower = max(0., float(np.min((vertices-center)@normal)))
            violation = float(np.max(matrix@fit.x-bounds))
            if violation <= 1e-5 and upper-lower <= 1e-4:
                return min(limit, max(0., (upper-radius)/1000))
            if violation <= 1e-5:
                seed = fit.x
        raise ValueError('Sphere/polytope distance failed primal/support-plane certificate')


def controls():
    rows = polytope_controls()
    for gap in (-.001, 0., .000000005, .0001, .00623, .02):
        model = mujoco.MjModel.from_xml_string(f'<mujoco><worldbody><geom type="sphere" size=".005" pos="0 0 {.055+gap}"/><geom type="box" size=".1 .1 .05"/></worldbody></mujoco>')
        data = mujoco.MjData(model); mujoco.mj_forward(model, data)
        actual = ConvexDistances(model).distance(data, 0, 1)
        expected = max(0., gap)
        assert abs(actual-expected) < 1e-7, (actual, expected)
        rows.append(dict(sphere_box_gap_m=gap, distance_m=actual, expected_m=expected))
    return rows
