"""Read an explicitly unqualified geometric grasp initialization.

This exchanges a pose and motor proposal, never a native retention certificate.
The ordinary complete-motion physics gate must independently validate it.
"""
import json
from pathlib import Path
import numpy as np
from .reference_diagnostics import digest


def read(path, names, clip):
    path=Path(path);doc=json.loads(path.read_text())
    assert doc['schema']=='geometric_grip_initialization_v1' and doc['clip']==clip
    assert doc['qualified'] is False
    file=Path(doc['state_file']);assert file.is_absolute() and digest(file)==doc['state_sha256']
    with np.load(file,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['joint_names'],names)
        q=z['qpos'].copy();obj=z['object_pose_wxyz'].copy();command=z['finger_target'].copy()
    assert q.shape==(1,7+len(names)) and obj.shape==(1,7) and command.shape==(14,)
    assert all(np.isfinite(v).all() for v in [q,obj,command])
    np.testing.assert_allclose(np.linalg.norm(q[:,3:7],axis=1),1.,atol=1.e-5)
    np.testing.assert_allclose(np.linalg.norm(obj[:,3:7],axis=1),1.,atol=1.e-5)
    case=dict(data=str(file),data_sha256=digest(file),source_kind='unqualified_geometric_initialization',
              qualified=False,required_contact_digits=doc['required_contact_digits'])
    return doc,case,q[0],obj[0],q[0,36:].copy(),command
