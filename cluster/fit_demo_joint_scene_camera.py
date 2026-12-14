"""Joint camera/shared-curtain diagnostic with independent rail checks in clips5–6."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from fit_demo_scene_anchor_camera import project, line_distance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('assemblies','rooms','table_evidence','rail_evidence','destination'):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    tables = json.loads(a.table_evidence.read_text())
    rails = json.loads(a.rail_evidence.read_text())
    items = []
    for i in range(1,7):
        name = f'clip{i:02d}'
        ap,rp = a.assemblies/name/'parametric_assemblies.json',a.rooms/name/'room_planes.json'
        assembly,room = [json.loads(x.read_text()) for x in (ap,rp)]
        assert assembly['camera']==room['camera']
        camera = assembly['camera']
        row = next(x for x in tables['clips'] if x['clip']==i)
        assert row['source_sha256']==assembly['source_sha256'] and row['border_refinement']['complete']
        poly = np.array(row['border_refinement']['polygon_px'])
        table = np.array(assembly['table']['corners'])
        q = project(table,camera)
        ni,fi = [int(np.argmin(np.linalg.norm(q-x,axis=1))) for x in poly[:2]]
        assert (ni-fi)%4 in (1,3)
        no = next(x for x in ((ni-1)%4,(ni+1)%4) if x!=fi)
        fo = next(x for x in ((fi-1)%4,(fi+1)%4) if x!=ni)
        parts = {x['name']:x for x in assembly['mobile_stand']['parts']}
        stand = np.array([parts[f'base_beam_{j}']['start'] for j in range(4)]+[parts['mast']['start'],parts['mast']['end']])
        valid = np.array(assembly['mobile_stand']['valid_landmarks'],bool)
        assert valid.sum()>=3
        observed = np.array(assembly['mobile_stand']['observed_landmarks_px'])
        detected = np.array(next(x for x in rails['rows'] if x['clip']==i)['detected_line']['endpoints'])*2
        items.append(dict(assembly=assembly,room=room,camera=camera,table=table,poly=poly,indices=(ni,fi,no,fo),
            stand=stand,valid=valid,observed=observed,detected=detected,ap=ap,rp=rp))

    def unpack(item,v,shape):
        c=item['camera']
        camera=dict(intrinsics=c['intrinsics'],position=(np.array(c['position'])+v[3:]).tolist(),
            camera_to_world_rotation=(Rotation.from_rotvec(v[:3]).as_matrix()@np.array(c['camera_to_world_rotation'])).tolist())
        corners=np.array(item['room']['curtains'][0]['corners'])
        center=corners[:,:2].mean(0);yaw=shape[1]
        rot=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        corners[:,:2]=(corners[:,:2]-center)@rot.T+center
        corners[:,2]*=shape[0]
        return camera,corners

    def terms(item,camera,corners):
        q=project(item['table'],camera);ni,fi,no,fo=item['indices'];poly=item['poly']
        tr=np.r_[q[ni]-poly[0],q[fi]-poly[1],line_distance(poly[3],q[[ni,no]]),line_distance(poly[2],q[[fi,fo]])]
        sr=(project(item['stand'],camera)-item['observed'])[item['valid']].ravel()
        rr=line_distance(item['detected'],project(corners[[3,2]],camera))
        return tr,sr,rr

    def residual(x):
        chunks=[]
        for i,item in enumerate(items):
            v=x[i*6:i*6+6];camera,corners=unpack(item,v,x[-2:]);tr,sr,rr=terms(item,camera,corners)
            chunks.extend([tr,sr,v[:3]*20,v[3:]*5])
            if i<4:chunks.append(rr)
        chunks.append((x[-2:]-[1.,0.])*5)
        return np.concatenate(chunks)

    initial=np.r_[np.zeros(36),1.,0.]
    lower=np.r_[np.tile([-.05]*3+[-.15]*3,6),.95,-.05]
    upper=np.r_[np.tile([.05]*3+[.15]*3,6),1.05,.05]
    fit=least_squares(residual,initial,bounds=(lower,upper),loss='soft_l1',f_scale=3.,max_nfev=300)
    assert fit.success
    a.destination.mkdir(parents=True,exist_ok=False)
    rows=[]
    for i,item in enumerate(items):
        camera,corners=unpack(item,fit.x[i*6:i*6+6],fit.x[-2:])
        old=terms(item,item['camera'],np.array(item['room']['curtains'][0]['corners']))
        new=terms(item,camera,corners)
        row=dict(clip=i+1,rail_used_for_fit=i<4,camera=camera,correction=fit.x[i*6:i*6+6].tolist(),
                 metrics={name:dict(before_rmse_px=float(np.sqrt(np.mean(b**2))),after_rmse_px=float(np.sqrt(np.mean(n**2)))) for name,b,n in zip(('table','stand','rail'),old,new)},
                 input_sha256={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in (item['ap'],item['rp'],a.table_evidence,a.rail_evidence)})
        for kind,key,filename in [('assemblies','assembly','parametric_assemblies.json'),('rooms','room','room_planes.json')]:
            value=copy.deepcopy(item[key]);value['camera']=camera
            if kind=='rooms':
                value['curtains'][0]['corners']=corners.tolist()
                value['curtains'][0]['support']['top_z']*=float(fit.x[-2])
            value['joint_camera_curtain_candidate']=dict(accepted=False,candidate_only=True,previous_camera=item['camera'],
                shared_height_multiplier=float(fit.x[-2]),shared_yaw_radians=float(fit.x[-1]),
                rail_fit_clips=[1,2,3,4],rail_check_clips=[5,6],motion_modified=False,
                contact_revalidation_required=True,evidence=row)
            target=a.destination/kind/f'clip{i+1:02d}';target.mkdir(parents=True)
            (target/filename).write_text(json.dumps(value,indent=2))
        rows.append(row)
        print('JOINT_CAMERA',i+1,json.dumps(row['metrics']),flush=True)
    (a.destination/'joint_fit.json').write_text(json.dumps(dict(complete=True,accepted=False,
        shared_height_multiplier=float(fit.x[-2]),shared_yaw_radians=float(fit.x[-1]),
        bound_hit=bool(np.any(np.minimum(abs(fit.x-lower),abs(fit.x-upper))<1e-5)),rows=rows,
        limitations=['Scene anchors remain approximate; fitting errors are not independent success measures.',
                     'Clips5–6 rail observations excluded from fitting; their table/stand observations still fit their cameras.',
                     'Geometry and camera candidates require full-image, support/intersection and motion checks before integration.']),indent=2))


if __name__=='__main__':
    main()
