"""Copy scene parameters with a tested camera candidate; keep motions untouched."""
import argparse,hashlib,json
from pathlib import Path

p=argparse.ArgumentParser()
for name in ['assemblies','rooms','diagnostic','destination']:p.add_argument(name,type=Path)
a=p.parse_args();report=json.loads(a.diagnostic.read_text())
if not report['complete']:raise ValueError('Diagnostic incomplete')
a.destination.mkdir(parents=True,exist_ok=False)
for clip in range(1,7):
    name=f'clip{clip:02d}';row=next(r for r in report['candidates'] if r['clip']==clip and r['mode']=='scene_and_inherited_ground')
    if not row['optimizer_success']:raise ValueError('Camera fit failed')
    provenance=dict(candidate_only=True,diagnostic=str(a.diagnostic.resolve()),diagnostic_sha256=hashlib.sha256(a.diagnostic.read_bytes()).hexdigest(),mode=row['mode'],scene_landmark_rmse_px=row['scene_landmark_rmse_px'],foot_joint_height_change_rms_m=row['foot_joint_height_change_rms_m'],scope='Static camera candidate only; old motion/physics scene untouched; contacts must be realigned and reaudited before integration')
    for root,filename,kind in [(a.assemblies,'parametric_assemblies.json','assemblies'),(a.rooms,'room_planes.json','rooms')]:
        path=root/name/filename;value=json.loads(path.read_text());value['previous_camera']=value['camera'];value['camera']=row['camera'];value['shared_camera_candidate']=dict(provenance,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        target=a.destination/kind/name;target.mkdir(parents=True);(target/filename).write_text(json.dumps(value,indent=2))
print('SHARED_CAMERA_CANDIDATE_WRITTEN',flush=True)
