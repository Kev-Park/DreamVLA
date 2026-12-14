"""Measure stable-background image error for two six-view scene candidates."""
import argparse, hashlib, json
from pathlib import Path
import cv2
import numpy as np


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('sources','parent','candidate','destination'):p.add_argument(key,type=Path)
    a=p.parse_args();cv2.setNumThreads(1)
    rows=[];a.destination.mkdir(parents=True,exist_ok=False)
    for clip in range(1,7):
        name=f'clip{clip:02d}';receipts=[]
        for folder in (a.parent,a.candidate):
            receipt=json.loads((folder/name/'render_receipt.json').read_text())
            for path,h in receipt['inputs'].items():assert sha(Path(path))==h
            receipts.append(receipt)
        assert receipts[0]['renderer_sha256']==receipts[1]['renderer_sha256']
        assert receipts[0]['source_sha256']==receipts[1]['source_sha256']
        paths=[a.sources/name/'observed_background.png',a.sources/name/'background_valid.png',a.parent/name/'source_view.png',a.candidate/name/'source_view.png']
        source,valid,before,after=[cv2.imread(str(q),cv2.IMREAD_UNCHANGED) for q in paths]
        assert all(x is not None for x in (source,valid,before,after))
        images=[]
        for image in (source,before,after):
            if image.shape[2]==4:
                assert np.all(image[:,:,3]==255)
                image=image[:,:,:3]
            assert image.shape[2]==3
            images.append(image)
        source,before,after=images;h,w=before.shape[:2];assert after.shape==before.shape
        source=cv2.resize(source,(w,h),interpolation=cv2.INTER_AREA)
        valid=cv2.resize((valid>0).astype(float),(w,h),interpolation=cv2.INTER_AREA)>=.99999
        errors=[np.abs(source.astype(float)-x).mean(-1)/255 for x in (before,after)]
        row=dict(clip=clip,held_out=clip>=5,valid_pixels=int(valid.sum()),before_mae=float(errors[0][valid].mean()),after_mae=float(errors[1][valid].mean()),input_sha256={str(q):sha(q) for q in paths})
        rows.append(row);target=a.destination/name;target.mkdir()
        cv2.imwrite(str(target/'source_before_after.png'),np.concatenate([source,before,after],axis=1))
        (target/'metrics.json').write_text(json.dumps(row,indent=2))
        print(json.dumps(row),flush=True)
    (a.destination/'summary.json').write_text(json.dumps(dict(complete=True,clips=rows,candidate_only=True,limitations=['Stable observed pixels only','Image error does not establish physical or semantic validity','Hidden surfaces are not measured']),indent=2))


if __name__=='__main__':main()
