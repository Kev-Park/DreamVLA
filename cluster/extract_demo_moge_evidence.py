"""Pinned monocular depth/intrinsics evidence, not metric truth or final assets."""
import argparse
import hashlib
import json
from pathlib import Path
import time

ROOT=Path.home()/'kevin'
MODEL=ROOT/'models/moge_v1'

def sha(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):value.update(chunk)
    return value.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['download','infer'])
    p.add_argument('--destination',type=Path,default=ROOT/'eval_videos/demo_reconstruction_v12_scene_depth363')
    a=p.parse_args()
    receipt=MODEL/'download_receipt.json'
    if a.stage=='download':
        from huggingface_hub import HfApi,hf_hub_download
        MODEL.mkdir(parents=True,exist_ok=True)
        if receipt.exists():
            r=json.loads(receipt.read_text())
            if sha(Path(r['path']))!=r['sha256']:raise RuntimeError('Existing model checksum mismatch')
            print('MOGE_DOWNLOAD_VERIFIED',flush=True);return
        revision=HfApi(token=False).model_info('Ruicheng/moge-vitl').sha
        path=Path(hf_hub_download('Ruicheng/moge-vitl','model.pt',revision=revision,local_dir=MODEL,token=False))
        receipt.write_text(json.dumps(dict(repo='Ruicheng/moge-vitl',revision=revision,path=str(path),bytes=path.stat().st_size,sha256=sha(path)),indent=2))
        print('MOGE_DOWNLOAD_VERIFIED',revision,flush=True);return
    import cv2
    import numpy as np
    import torch
    from moge.model.v1 import MoGeModel
    torch.set_num_threads(1)
    r=json.loads(receipt.read_text())
    if sha(Path(r['path']))!=r['sha256']:raise RuntimeError('Model checksum mismatch')
    dst=a.destination;dst.mkdir(parents=True,exist_ok=False)
    model=MoGeModel.from_pretrained(r['path']).to('cuda').eval()
    rows=[]
    for clip in range(1,7):
        source=ROOT/f'incoming/demo_vid/clip{clip:02d}.mov'
        capture=cv2.VideoCapture(str(source));count=int(capture.get(cv2.CAP_PROP_FRAME_COUNT));frame=int(count*.1)
        capture.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,bgr=capture.read();capture.release()
        if not ok:raise RuntimeError(f'Cannot decode {source} frame {frame}')
        target=dst/f'clip{clip:02d}';target.mkdir();cv2.imwrite(str(target/'source.png'),bgr)
        image=torch.from_numpy(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).permute(2,0,1).float().to('cuda')/255
        start=time.monotonic()
        with torch.inference_mode():output=model.infer(image,force_projection=False)
        arrays={key:value.detach().cpu().numpy() for key,value in output.items()}
        np.savez(target/'depth_evidence.npz',**arrays)
        height,width=bgr.shape[:2];K=arrays['intrinsics'].copy();K[0]*=width;K[1]*=height
        valid=arrays['mask']&np.isfinite(arrays['depth'])&(arrays['depth']>0)
        if valid.mean()<.1:raise RuntimeError('Insufficient valid depth evidence')
        lo,hi=np.percentile(arrays['depth'][valid],[2,98]);preview=np.zeros(valid.shape,dtype=np.uint8)
        preview[valid]=np.clip((arrays['depth'][valid]-lo)/max(hi-lo,1e-6)*255,0,255).astype(np.uint8)
        colored=cv2.applyColorMap(preview,cv2.COLORMAP_TURBO);colored[~valid]=0
        cv2.imwrite(str(target/'depth_preview.png'),colored)
        row=dict(clip=clip,source=str(source),source_sha256=sha(source),frame=frame,
                 intrinsics_normalized=arrays['intrinsics'].tolist(),intrinsics_pixels=K.tolist(),
                 valid_fraction=float(valid.mean()),seconds=time.monotonic()-start,
                 limitation='Learned relative depth and focal estimate, not measured metric geometry; no scene or motion altered')
        rows.append(row);(target/'receipt.json').write_text(json.dumps(row,indent=2));print('MOGE_CLIP',json.dumps(row),flush=True)
    (dst/'evidence_receipt.json').write_text(json.dumps(dict(model=r,clips=rows,complete=True,adopted_into_scene=False),indent=2))

if __name__=='__main__':main()
