"""Use demonstrated, sustained digit contact to index grasp diagnostics.

The broad authoring interval is useful for planning. After temporal edits its
first sample can be several seconds before a stable load. This reader changes
only diagnostic sampling, plotting and command identification, not scoring,
the motion, physics, rewards, or any policy observation.
"""
from pathlib import Path
import json
import numpy as np
from .reference_diagnostics import digest


def measured_grip(records, manifest_sha, clip, t, obj):
    path = Path(records)/"report.json"
    doc = json.loads(path.read_text())
    assert doc["complete"] and doc["manifest_sha256"] == manifest_sha
    row, = [x for x in doc["clips"] if x["clip"]==clip["clip"]]
    source = path.parent/row["record"]
    assert digest(source)==row["record_sha256"]
    with np.load(source,allow_pickle=False) as z:
        np.testing.assert_allclose(t,z["time"],atol=1.e-6)
        np.testing.assert_allclose(obj,z["target_object_pose"],atol=1.e-6)
        contact = np.ones(len(t),bool)
        for side in clip["active_hands"]:
            mask = [name.startswith(side+"_") for name in z["body_names"]]
            assert sum(mask)==7
            contact &= z["contact_mask"][:,mask].any(1)
        first = int(np.flatnonzero(z["carry"])[0])
    # First uninterrupted 133 ms of demonstrated contact near load transfer.
    starts = np.flatnonzero(np.convolve(contact.astype(int),np.ones(4,int),mode="valid")==4)
    starts = starts[(starts>=first-45)&(starts<=first+2)]
    if not len(starts):
        raise ValueError((clip["clip"],"no contiguous required-hand contacts near lift"))
    return dict(closure_frame=int(starts[0]),first_lift_frame=first,
                broad_start_frame=int(clip["contact_interval"][0]),
                record_sha256=row["record_sha256"],proof_sha256=row["input_sha256"])
