"""Keep all SAM 3 video instance IDs and masks for pixel/depth association."""
import json, sys, subprocess, random
from pathlib import Path
import cv2
import numpy as np
import torch
from pycocotools import mask as rle

ROOT = Path.home() / "kevin"
JOSH = ROOT / "motion_extractors/JOSH"
sys.path.insert(0, str(JOSH / 'third_party/sam3'))
from sam3.model_builder import build_sam3_video_predictor

def collect(predictor, folder, text, dest):
    request = predictor.handle_request
    session = request(request=dict(type="start_session", resource_path=str(folder)))["session_id"]
    n = len(list(folder.glob("*.jpg")))
    frames = [None] * n
    try:
        request(request=dict(type="add_prompt", session_id=session, frame_index=0, text=text))
        for msg in predictor.handle_stream_request(request=dict(type="propagate_in_video", session_id=session)):
            f, out = int(msg['frame_index']), msg['outputs']
            frames[f] = []
            for idx, uid in enumerate(out['out_obj_ids']):
                mask = out["out_binary_masks"][idx].astype(np.uint8)
                assert mask.shape == (960, 1220)
                encoded = rle.encode(np.asfortranarray(mask))
                encoded["counts"] = encoded["counts"].decode("ascii")
                frames[f].append(dict(id=int(uid), score=float(out["out_probs"][idx]), mask=encoded))
            if f % 60 == 0:
                print(folder.parent.name, text, f, len(frames[f]), flush=True)
    finally:
        request(request=dict(type="close_session", session_id=session))
    assert None not in frames
    coverage = sum(bool(f) for f in frames)
    data = dict(prompt=text,frames=frames,coverage=coverage,source=str(folder),seed=42,
                josh=subprocess.check_output(['git','-C',str(JOSH),'rev-parse','HEAD'],text=True).strip())
    dest.write_text(json.dumps(data))
    print('SAVED',dest,coverage,n,flush=True)
    return coverage/n

def main():
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    out = ROOT/'eval_videos'/sys.argv[1]/'masks'
    out.mkdir(exist_ok=True,parents=True)
    model = build_sam3_video_predictor()
    for i in [3,5,4,6,1,2]:
        clip = f'clip{i:02d}'
        folder = ROOT/'eval_videos/motion_extraction_20261217/josh_full'/clip/'rgb'
        prompts = ['water bottle','bottle'] if i<=4 else ['black plastic crate','basket','crate']
        for k,text in enumerate(prompts):
            dest = out/f'{clip}_{k}.json'
            if dest.exists():
                d = json.loads(dest.read_text())
                assert d['prompt']==text
                fraction = d['coverage']/len(d['frames'])
            else:
                fraction = collect(model,folder,text,dest)
            if fraction >= .97:
                break
    print('SEGMENTATION_COMPLETE',flush=True)

if __name__=='__main__':
    main()
