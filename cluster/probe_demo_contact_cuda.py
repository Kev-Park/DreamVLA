"""Run an explicitly bounded CUDA contact span from closed CPU progress.

Defaults to one new forward frame. Explicit spans can independently continue
either side of the original anchor without changing the fitter or its recipe.
"""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('progress',type=Path);p.add_argument('destination',type=Path);p.add_argument('--gpu',type=int,default=0);p.add_argument('--frame-range',type=int,nargs=2);a=p.parse_args();progress=a.progress.resolve();out=a.destination.resolve();out.mkdir(parents=True,exist_ok=False);snapshot=out/'snapshot';snapshot.mkdir()
paths=[progress/'contact_parameters_progress.npz',progress/'contact_track_progress.json']
before=[(x.stat().st_size,x.stat().st_mtime_ns) for x in paths];blobs=[x.read_bytes() for x in paths];after=[(x.stat().st_size,x.stat().st_mtime_ns) for x in paths]
if before!=after or before[1][1]<before[0][1]:raise RuntimeError('Progress write in flight; no GPU allocation made')
rows=json.loads(blobs[1])['frames'];closed={row['frame']:row for row in rows};last=180
while last in closed:
    row=closed[last]
    if row['maximum_anchor_error_m']>.002 or row['maximum_hand_object_penetration_m']>1e-8 or row.get('maximum_static_scene_penetration_m',1)>1e-8 or max(row['digit_gaps_m'])>.003:break
    last+=1
first,last=a.frame_range if a.frame_range else (180,last)
if not 0<=first<=180<=last<=296:raise ValueError('Invalid contact span')
for path,blob in zip(paths,blobs):(snapshot/path.name).write_bytes(blob)
for name in ['object_motion.npz','retarget_receipt.json']:(snapshot/name).write_bytes((progress/name).read_bytes())
receipt=dict(candidate_only=True,frame=last,frame_range=[first,last],source=str(progress),input_sha256={x.name:hashlib.sha256(blob).hexdigest() for x,blob in zip(paths,blobs)},cpu_baseline_untouched=True,gpu=a.gpu,stage='snapshot',complete=False)
receipt_path=out/'cuda_probe_receipt.json';receipt_path.write_text(json.dumps(receipt,indent=2));scripts=Path(__file__).resolve().parent;root=Path.home()/'kevin/eval_videos/demo_reconstruction_v12_human_transport344';slots=scripts/'gpu_slots.py';owner=os.getpid();selected=[]
try:
    result=subprocess.run([sys.executable,str(slots),'reserve','--owner',str(owner),'--count','1','--mb','6000','--gpu',str(a.gpu)],capture_output=True,text=True,check=True)
    selected=[int(x) for x in result.stdout.split()]
    if selected!=[a.gpu]:raise RuntimeError(f'Reviewed GPU{a.gpu} unavailable; no fitter launched (reservation result {selected})')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',XLA_PYTHON_CLIENT_PREALLOCATE='false')
    command=[sys.executable,'-u',str(scripts/'fit_demo_human_parametric_grasp_track.py'),str(root/'source/clip03'),str(root/'surface_sequence.npz'),str(root/'template/clip03'),str(root/'template/clip03/surface_corrective.npz'),str(out/'candidate'),'--frame-range',str(first),str(last),'--resume-candidate',str(snapshot)]
    start=time.monotonic();receipt.update(stage='fitting',reservation_owner=owner);receipt_path.write_text(json.dumps(receipt,indent=2));print('CUDA_PROBE_FRAME',last,flush=True)
    result=subprocess.run(command,env=env)
    receipt.update(stage='terminal',elapsed_seconds=time.monotonic()-start,returncode=result.returncode,complete=True);receipt_path.write_text(json.dumps(receipt,indent=2))
    if result.returncode:raise RuntimeError('CUDA candidate fit failed; baseline unchanged')
finally:
    for gpu in selected:subprocess.run([sys.executable,str(slots),'release','--owner',str(owner),'--gpu',str(gpu)],check=True)
