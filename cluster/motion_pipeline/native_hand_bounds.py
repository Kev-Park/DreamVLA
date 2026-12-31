"""Bind reconstruction planning bounds to the unchanged native hand interface."""
import json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def physical_bounds(model,names):
    """Physical pose ranges, distinct from soft-clamped motor target ranges."""
    joints=np.array([model.m.joint(n).id for n in names])
    bounds=model.m.jnt_range[joints].copy()
    assert (bounds[:,0]<bounds[:,1]).all()
    return bounds


def planning_bounds(model,names):
    """Motor-target proposal ranges; do not apply these to measured joint poses."""
    joints=np.array([model.m.joint(n).id for n in names]);bounds=model.m.jnt_range[joints].copy()
    spec=model.clip.get('native_hand_target_limits')
    if spec:
        path=Path(spec['path']);assert digest(path)==spec['sha256']
        report=json.loads(path.read_text());assert report['complete']
        native=report['finger_target_limits_rad'];assert len(set(native['names']))==14
        for j,name in enumerate(names):
            if name not in native['names']:continue
            k=native['names'].index(name);bounds[j,0]=max(bounds[j,0],native['lower'][k]);bounds[j,1]=min(bounds[j,1],native['upper'][k])
    assert (bounds[:,0]<bounds[:,1]).all()
    return bounds
