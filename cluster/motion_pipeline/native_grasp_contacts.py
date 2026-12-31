"""Transfer native grasp contact patches as object-relative geometric evidence."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .reference_diagnostics import digest


def extract(model,names,spec):
    meta_path=Path(spec['metadata']);meta=json.loads(meta_path.read_text());case=meta['native_case'];path=Path(case['data'])
    if not path.is_absolute():raise ValueError('Contact transfer requires an attributed absolute native state path')
    assert digest(path)==case['data_sha256']
    with np.load(path) as z:
        q=z['qpos'][-1];obj=z['object_pose_wxyz'][-1];np.testing.assert_array_equal(z['joint_names'],names)
        torque=np.median(abs(z['finger_torque'][-10:]),axis=0) if 'finger_torque' in z else None
    model.pose(q,obj,names,collisions=False);O=Rotation.from_quat(obj[[4,5,6,3]]).as_matrix();contacts=list(case.get('native_contact_guides',[]))
    for side in model.clip['active_hands']:
        for digit in ['thumb','index','middle','palm']:
            if any(c['side']==side and c['digit']==digit for c in contacts):continue
            if case.get('required_contact_digits') and digit not in case['required_contact_digits'][side]:continue
            g=model.gaps(model.hands[side][digit]);assert g['pair'] is not None
            # Transfer measured near-contact surfaces, including the palm when
            # it carries load. Do not force an unused thumb onto a hooked rail.
            if g['gap_m']>.003:continue
            a,b=[model.m.geom(name).id for name in g['pair']];body=int(model.m.geom_bodyid[a])
            points=np.array(g['witness_world']);normal=points[1]-points[0]
            if abs(g['gap_m'])>1e-8:normal/=g['gap_m']
            else:normal=model.R@(model.d.geom_xpos[b]-model.d.geom_xpos[a])
            normal/=np.linalg.norm(normal)
            if normal@(model.R@(model.d.geom_xpos[b]-model.d.geom_xpos[a]))<0:normal=-normal
            B=model.R@model.d.xmat[body].reshape(3,3);position=model.R@model.d.xpos[body]+model.t
            contacts.append(dict(side=side,digit=digit,body=model.m.body(body).name,hand_point_body=(B.T@(points[0]-position)).tolist(),
                normal_body=(B.T@normal).tolist(),object_point=(O.T@(points[1]-obj[:3])).tolist(),normal_object=(O.T@normal).tolist(),native_gap_m=g['gap_m']))
    minimum=1 if len(model.clip['active_hands'])==2 else 2
    if torque is not None and not case.get('required_contact_digits') and not case.get('native_contact_guides'):
        # A static fixture can put unused digits near a rail. Do not turn every
        # nearby surface into a mandatory contact. Prefer the minimum topology
        # supported by near-contact geometry and measured holding torque; this
        # is only a hypothesis, never a substitute for native contact validation.
        selected=[]
        for side in model.clip['active_hands']:
            options=[c for c in contacts if c['side']==side and c['digit']!='palm']
            def load(c):
                ids=[j for j,n in enumerate(names[29:]) if n.startswith(side+'_hand_'+c['digit']+'_')]
                return float(np.linalg.norm(torque[ids]))
            selected.extend(sorted(options,key=load,reverse=True)[:minimum])
        contacts=selected
    assert all(sum(c['side']==s for c in contacts)>=minimum for s in model.clip['active_hands']), 'Insufficient native contact evidence for a grasp hypothesis'
    return contacts,dict(metadata_path=str(meta_path),metadata_sha256=digest(meta_path),native_data_path=str(path),native_data_sha256=digest(path),evidence_scope=('Unqualified geometry-only initialization, not measured load-bearing contact' if case.get('source_kind')=='unqualified_geometric_initialization' else 'Measured native geometry; full task still unvalidated'),
        contacts=contacts,grasp_frame=meta['grasp_frame'],full_pickup_validated=False)


def skew(v):
    x,y,z=v;return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
