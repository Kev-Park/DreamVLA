"""Recover a wrist approach from the registered observation without imposing human morphology.

Project the measured camera joints through their per-frame calibration. Retain
the smoothed depth variation along each observed ray. Allocate the start and
arrival offsets by observed path length, not wall time. Endpoints, clock and
the entire loaded segment come from the paired physical parent. This module
only proposes free-space waypoints to the existing constrained window fit.
"""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .reference_diagnostics import digest


class VideoPath:
    def __init__(self, clip, points, t, j):
        def verified(name):
            p, = [Path(k) for k in clip["capture_inputs"] if Path(k).name == name]
            assert digest(p) == clip["capture_inputs"][str(p)]
            return p

        camera = json.loads(verified("audit.json").read_text())["camera"]
        self.C = np.array(camera["position"])
        self.R = np.array(camera["camera_to_world_rotation"])
        self.K = np.array(camera["intrinsics"])
        self.j = j
        with np.load(verified("view_inputs.npz"), allow_pickle=False) as z:
            K = z["K"].astype(float)
            observed = z["camera_joints"].astype(float)
        indices = [{"left":20, "right":21}[s] for s in clip["active_hands"]]
        assert observed.ndim == 3 and observed.shape[1:] == (22, 3)
        assert j < len(K) and np.allclose(t[:j+1], np.arange(j+1)/30)
        x = observed[:j+1, indices]
        assert (x[:,:,2]>.1).all() and np.isfinite(x).all()
        homogeneous = x @ K[:j+1].transpose(0,2,1)
        self.source_uv = homogeneous[:,:,:2]/homogeneous[:,:,2:]
        world = self.C + (homogeneous @ np.linalg.inv(self.K).T) @ self.R.T
        clean = gaussian_filter1d(world, 2.5, axis=0, mode="nearest")
        arc = np.cumsum(np.linalg.norm(np.diff(clean,axis=0),axis=2),axis=0)
        if np.min(arc[-1]) < .05:
            raise ValueError("Insufficient wrist displacement to determine the approach")
        u = np.concatenate([np.zeros_like(arc[:1]),arc/arc[-1]],axis=0)[:,:,None]
        offsets = points[[0,j]] - clean[[0,-1]]
        goal = clean + (1-u)*offsets[0] + u*offsets[1]
        np.testing.assert_allclose(goal[[0,-1]],points[[0,j]],atol=1.e-8)
        self.guide = points.copy()
        self.guide[:j] = goal[:j]
        self.source_length = arc[-1]
        self.target_uv = self.project(goal)

    def project(self, xyz):
        p = (xyz-self.C) @ self.R @ self.K.T
        assert (p[:,:,2]>.1).all()
        return p[:,:,:2]/p[:,:,2:]

    def diagnostics(self, xyz):
        j = self.j
        uv = self.project(xyz[:j+1])
        ref = self.guide[:j+1]
        def stats(dist):
            return dict(mean=float(dist.mean()), p95=float(np.percentile(dist,95)),
                        maximum=float(dist.max()), worst_frame=int(np.unravel_index(dist.argmax(),dist.shape)[0]))
        norm = lambda x: np.linalg.norm(x,axis=2)
        return dict(guide="Camera-calibrated wrist with endpoint transport by observed arc length",
                    observed_arc_m=self.source_length.tolist(), arrival_frame=j,
                    raw_human_pixels=stats(norm(uv-self.source_uv)),
                    transported_pixels=stats(norm(uv-self.target_uv)),
                    transported_m=stats(norm(xyz[:j+1]-ref)),
                    vertical_deficit_m=stats(np.maximum(0.,ref[:,:,2]-xyz[:j+1,:,2])),
                    approach_arc_m=norm(np.diff(xyz[:j+1],axis=0)).sum(0).tolist())
