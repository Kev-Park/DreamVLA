"""Depth-tested software rendering of the same registered collision hulls."""
import cv2
import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull


class ContactView:
    def __init__(self, draw, kinds, room, model, data, rotation, translation, intrinsics):
        from mujoco.osmesa import GLContext
        from OpenGL import GL
        self.gl = GL
        self.context = GLContext(1220, 960)
        self.context.make_current()
        GL.glViewport(0, 0, 1220, 960)
        GL.glClearColor(.105, .125, .15, 1.)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnableClientState(GL.GL_COLOR_ARRAY)
        # Positive optical Z. Read the bottom row first to retain image Y-down.
        n, f = .025, 20.
        K = intrinsics
        P = np.array([[K[0,0]/305, 0, K[0,2]/305-1, 0],
                      [0, K[1,1]/240, K[1,2]/240-1, 0],
                      [0, 0, (f+n)/(f-n), -2*f*n/(f-n)], [0, 0, 1, 0]])
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadMatrixd(np.ascontiguousarray(P.T))
        GL.glMatrixMode(GL.GL_MODELVIEW)
        self.m, self.d, self.R, self.t = model, data, rotation, translation
        self.table, = [j for j in draw if room.get(j)=='tabletop']
        self.objects = [j for j in draw if kinds[j]=='object']
        assert self.objects
        self.parts = {}
        colors = {'robot':(.62,.82,.88), 'object':(1.,.65,.11), 'room':(.24,.43,.68)}
        for j, vertices in draw.items():
            hull = ConvexHull(vertices)
            self.parts[j] = (vertices, hull.simplices, hull.equations[:,:3], np.array(colors[kinds[j]]))
        self.stats = []
        self.light = np.array([.25,-.44,.86])

    def update(self):
        # Only compute once for the two views. Normals are outward in local coordinates.
        d = self.d
        X = d.geom_xmat.reshape(-1,3,3)
        positions = d.geom_xpos @ self.R.T + self.t
        rotations = self.R @ X
        points, rgb, hulls = [], [], {}
        for j,(v,faces,n,color) in self.parts.items():
            p = v @ rotations[j].T + positions[j]
            hulls[j] = p
            shade = .54 + .46 * np.maximum(0, n @ (rotations[j].T @ self.light))
            points.append(p[faces].reshape(-1,3))
            rgb.append(shade[:,None] * color)
        self.vertices = np.ascontiguousarray(np.vstack(points), dtype='f')
        self.colors = np.ascontiguousarray(np.repeat(np.vstack(rgb), 3, axis=0), dtype='f')
        table = hulls[self.table]
        obj = np.vstack([hulls[j] for j in self.objects])
        if not self.stats:
            self.top = table[:,2].max()
            self.edges = ConvexHull(table[table[:,2] > self.top-.0001, :2]).equations
        # A positive margin puts the entire footprint inside the table edge.
        margin = -(obj[:,:2] @ self.edges[:,:2].T + self.edges[:,2]).max()
        gap = min(mj.mj_geomDistance(self.m,d,j,self.table,5.,None) for j in self.objects)
        self.stats.append([float(gap), float(obj[:,2].min()-self.top), float(margin)])

    def panel(self, camera):
        gl = self.gl
        pos, axes = camera
        M = np.eye(4)
        M[:3,:3] = axes.T
        M[:3,3] = -axes.T @ pos
        gl.glLoadMatrixd(np.ascontiguousarray(M.T))
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        gl.glVertexPointer(3,gl.GL_FLOAT,0,self.vertices)
        gl.glColorPointer(3,gl.GL_FLOAT,0,self.colors)
        gl.glDrawArrays(gl.GL_TRIANGLES,0,len(self.vertices))
        pixels = gl.glReadPixels(0,0,1220,960,gl.GL_BGR,gl.GL_UNSIGNED_BYTE)
        return cv2.resize(np.frombuffer(pixels,np.uint8).reshape(960,1220,3),
                          (610,480),interpolation=cv2.INTER_AREA)

    def close(self):
        self.context.free()
