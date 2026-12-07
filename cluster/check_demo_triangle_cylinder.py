"""Analytic cases for triangle-only bottle crossings and boundary tolerance."""
import numpy as np
from demo_triangle_cylinder import triangle_cylinder_overlap

triangles = np.array([
    [[-2,-2,0],[2,-2,0],[0,2,0]],  # cylinder axis inside, vertices outside
    [[1.1,-2,0],[1.1,2,0],[2,0,0]],  # separated side
    [[1,-2,0],[1,2,0],[2,0,0]],  # tangent side
    [[-2,-2,1],[2,-2,1],[0,2,1]],  # tangent cap
    [[-2,-2,1.1],[2,-2,1.1],[0,2,1.1]],  # separated cap
    [[-2,0,0],[2,0,0],[0,0,2]],  # degenerate XY projection crossing axis
    [[2,0,0],[3,0,0],[2,0,2]],  # degenerate XY away from cylinder
    [[-2,-2,-2],[2,-2,2],[0,2,0]],  # crosses slab and cylinder
])
expected = [True,False,False,False,False,True,False,True]
np.testing.assert_array_equal(triangle_cylinder_overlap(triangles,1,1),expected)
for permutation in [[2,1,0],[1,2,0]]:
    np.testing.assert_array_equal(triangle_cylinder_overlap(triangles[:,permutation],1,1),expected)
print('PASS: cylinder interior, edge, slab, tangency and winding cases')
