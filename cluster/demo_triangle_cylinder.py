"""Triangle interiors against a finite local-Z cylinder, with metric tolerance.

Intersect each triangle with the cylinder's open axial slab, then minimize
radial distance over that convex polygon. This catches crossings with no
interior triangle vertex; it does not approximate the cylinder by a mesh.
"""
import numpy as np


def triangle_cylinder_overlap(triangles, radius, half_height, tolerance=1e-8):
    triangles = np.asarray(triangles, dtype=np.float64)
    result = np.zeros(len(triangles), dtype=bool)
    r, h = radius-tolerance, half_height-tolerance
    if r <= 0 or h <= 0:
        return result
    low, high = triangles.min(1), triangles.max(1)
    candidates = np.flatnonzero((low[:, 2] < h) & (high[:, 2] > -h)
        & (low[:, 0] < r) & (high[:, 0] > -r)
        & (low[:, 1] < r) & (high[:, 1] > -r))
    for index in candidates:
        polygon = triangles[index]
        for sign in [1., -1.]:
            clipped = []
            for i, end in enumerate(polygon):
                start = polygon[i-1]
                ds, de = sign*start[2]-h, sign*end[2]-h
                if (ds <= 0) != (de <= 0):
                    clipped.append(start + ds/(ds-de)*(end-start))
                if de <= 0:
                    clipped.append(end)
            polygon = np.asarray(clipped)
            if len(polygon) == 0:
                break
        if len(polygon) == 0:
            continue
        points = polygon[:, :2]
        following = np.roll(points, -1, axis=0)
        edges = following-points
        cross = points[:, 0]*following[:, 1]-points[:, 1]*following[:, 0]
        # Degenerate projected polygons use segment distances, not an inside
        # test (all cross products can be zero for a line away from the axis).
        area = cross.sum()
        contains_axis = abs(area) > 1e-20 and (np.all(cross >= 0) or np.all(cross <= 0))
        lengths = (edges*edges).sum(1)
        fractions = np.clip(-(points*edges).sum(1)/np.maximum(lengths, 1e-30), 0, 1)
        nearest = points+fractions[:, None]*edges
        result[index] = contains_axis or (nearest*nearest).sum(1).min() < r*r
    return result
