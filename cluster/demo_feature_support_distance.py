"""Feature-distance fallback with the same primal/support-plane certificate."""
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from demo_support_convex_distance import ConvexDistances as BaseDistances, controls


class ConvexDistances(BaseDistances):
    def distance(self, data, g, h, limit=.1):
        try:
            return super().distance(data, g, h, limit)
        except ValueError as original_error:
            va, _ = self.polytope(g); vb, _ = self.polytope(h)
            ra, rb = data.geom_xmat[g].reshape(3, 3), data.geom_xmat[h].reshape(3, 3)
            va = va@(rb.T@ra).T + (rb.T@(data.geom_xpos[g]-data.geom_xpos[h]))*1000
            ha, hb = ConvexHull(va), ConvexHull(vb)
            witnesses = []
            for points, vertices, hull, reverse in ((va, vb, hb, False), (vb, va, ha, True)):
                triangles = vertices[hull.simplices]
                for point in points:
                    projected = trimesh.triangles.closest_point(triangles, np.repeat(point[None, :], len(triangles), axis=0))
                    i = np.argmin(np.linalg.norm(projected-point, axis=1))
                    witnesses.append((projected[i], point) if reverse else (point, projected[i]))
            def edges(hull):
                return np.unique(np.sort(np.concatenate([hull.simplices[:, [0, 1]], hull.simplices[:, [1, 2]],
                                                         hull.simplices[:, [0, 2]]]), axis=1), axis=0)
            ea, eb = edges(ha), edges(hb)
            p = np.repeat(va[ea[:, 0]], len(eb), axis=0)
            u = np.repeat(va[ea[:, 1]]-va[ea[:, 0]], len(eb), axis=0)
            q = np.tile(vb[eb[:, 0]], (len(ea), 1)); v = np.tile(vb[eb[:, 1]]-vb[eb[:, 0]], (len(ea), 1))
            w = p-q
            dot = lambda x, y: np.einsum('ij,ij->i', x, y)
            aa, bb, cc, dd, ee = dot(u, u), dot(u, v), dot(v, v), dot(u, w), dot(v, w)
            den = aa*cc-bb*bb; safe = den > 1e-12*aa*cc
            ss = np.divide(bb*ee-cc*dd, den, out=np.zeros_like(den), where=safe)
            tt = np.divide(aa*ee-bb*dd, den, out=np.zeros_like(den), where=safe)
            valid = safe & (ss >= 0) & (ss <= 1) & (tt >= 0) & (tt <= 1)
            candidates = [(np.zeros_like(dd), np.clip(ee/cc, 0, 1)),
                          (np.ones_like(dd), np.clip((ee+bb)/cc, 0, 1)),
                          (np.clip(-dd/aa, 0, 1), np.zeros_like(dd)),
                          (np.clip((bb-dd)/aa, 0, 1), np.ones_like(dd)), (ss, tt)]
            for index, (s, t) in enumerate(candidates):
                pa, pb = p+s[:, None]*u, q+t[:, None]*v
                norms = np.linalg.norm(pb-pa, axis=1)
                if index == 4: norms[~valid] = np.inf
                i = np.argmin(norms)
                if np.isfinite(norms[i]): witnesses.append((pa[i], pb[i]))
            pa, pb = min(witnesses, key=lambda pair: np.linalg.norm(pair[1]-pair[0]))
            upper = float(np.linalg.norm(pb-pa)); normal = (pb-pa)/max(upper, 1e-30)
            lower = max(0., float(np.min(vb@normal)-np.max(va@normal)))
            violation = max(float(np.max(ha.equations[:, :3]@pa+ha.equations[:, 3])),
                            float(np.max(hb.equations[:, :3]@pb+hb.equations[:, 3])))
            if violation > 1e-5 or (upper >= 1e-6 and upper-lower > 1e-4):
                raise ValueError(f'Feature certificate failed: upper={upper}, lower={lower}, violation={violation}') from original_error
            self.refined_queries.append(dict(geoms=[int(g), int(h)], method='vertex-face and edge-edge',
                lower_mm=lower, upper_mm=upper, violation_mm=violation, original_error=str(original_error)))
            return 0. if upper < 1e-6 else min(limit, upper/1000)
