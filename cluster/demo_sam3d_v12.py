"""Download pinned SAM 3D weights or generate traceable object proposals for v12.

No proposal replaces scene collision geometry or a semantic assembly implicitly.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path.home()/'kevin'
OUT=ROOT/'eval_videos/demo_reconstruction_v12'
REVISION='2e73555018d2741ccd486e56c24fac41155a1dc6'
SOURCE='f91db411c50efee93d8db7aeb323885650f6f722'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['download','infer']);a=p.parse_args()
    model=ROOT/'models/sam3d_objects'/REVISION
    if a.stage=='download':
        from huggingface_hub import snapshot_download
        model.mkdir(parents=True,exist_ok=True)
        snapshot_download('facebook/sam-3d-objects',revision=REVISION,allow_patterns='checkpoints/*',local_dir=model,max_workers=1)
        files={}
        for f in (model/'checkpoints').iterdir():
            h=hashlib.sha256()
            with f.open('rb') as stream:
                for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
            files[f.name]={'bytes':f.stat().st_size,'sha256':h.hexdigest()}
        (model/'download_receipt.json').write_text(json.dumps(dict(revision=REVISION,complete=True,files=files),indent=2))
        print('DOWNLOAD_VERIFIED',sum(f['bytes'] for f in files.values()),flush=True)
        return
    # This stage must run in the separately approved upstream SAM 3D environment.
    import subprocess
    repo=ROOT/'sam-3d-objects'
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==SOURCE
    assert (model/'download_receipt.json').exists()
    sys.path.insert(0,str(repo/'notebook'))
    from inference import Inference,load_image
    from PIL import Image
    import numpy as np
    inputs=OUT/'sam3d_inputs';manifest=json.loads((inputs/'manifest.json').read_text());dest=OUT/'sam3d_proposals';dest.mkdir(exist_ok=True)
    # Reuse the checksum-verified depth checkpoint from our isolated public
    # download; do not resolve an unpinned revision or touch another HF cache.
    from omegaconf import OmegaConf
    depth_receipt=json.loads((ROOT/'models/moge_v1/download_receipt.json').read_text())
    if digest(Path(depth_receipt['path']))!=depth_receipt['sha256']:raise RuntimeError('MoGe checksum mismatch')
    runtime=dest/'runtime';runtime.mkdir(exist_ok=True)
    for checkpoint in (model/'checkpoints').iterdir():
        if checkpoint.name=='pipeline.yaml':continue
        link=runtime/checkpoint.name
        if not link.exists():link.symlink_to(checkpoint.resolve())
        elif link.resolve()!=checkpoint.resolve():raise RuntimeError('Runtime checkpoint alias mismatch')
    config=OmegaConf.load(model/'checkpoints/pipeline.yaml')
    config.depth_model.model.pretrained_model_name_or_path=depth_receipt['path']
    config_text=OmegaConf.to_yaml(config)
    config_path=runtime/'pipeline.yaml'
    if config_path.exists() and config_path.read_text()!=config_text:raise RuntimeError('Existing runtime configuration differs')
    if not config_path.exists():config_path.write_text(config_text)
    pipeline=Inference(str(config_path),compile=False)
    for item in manifest['objects']:
        if Path(item['name']).name!=item['name']:raise ValueError('Unsafe object name')
        identity=dict(image_sha256=digest(inputs/manifest['image']),mask_sha256=digest(inputs/(item['name']+'_mask.png')),checkpoint_revision=REVISION,source_commit=SOURCE,depth_checkpoint_sha256=depth_receipt['sha256'],runtime_config_sha256=digest(config_path),seed=12)
        target=dest/item['name']
        if target.exists():
            previous=target/'receipt.json'
            if previous.exists():
                saved=json.loads(previous.read_text())
                artifacts=saved.get('artifacts',{})
                if saved.get('complete') and saved.get('input_identity')==identity and artifacts and all((target/name).is_file() and (target/name).stat().st_size==info['bytes'] and digest(target/name)==info['sha256'] for name,info in artifacts.items()):
                    print('REUSING_VERIFIED_PROPOSAL',item['name'],flush=True);continue
            raise RuntimeError(f'Unverified existing proposal preserved at {target}; inspect before retry')
        target.mkdir(exist_ok=False);start=time.time()
        mask=np.array(Image.open(inputs/(item['name']+'_mask.png')).convert('L'))>0
        result=pipeline(load_image(str(inputs/manifest['image'])),mask,seed=12)
        mesh=result.get('glb')
        if mesh is None:raise RuntimeError(f'No mesh returned for {item["name"]}; proposal incomplete')
        mesh.export(str(target/'proposal.glb'))
        gs=result.get('gs')
        if gs is not None:gs.save_ply(str(target/'proposal_gaussians.ply'))
        layout={}
        for key in ['rotation','translation','scale']:
            value=result.get(key)
            if value is not None:
                if hasattr(value,'detach'):value=value.detach().cpu().numpy()
                layout[key]=np.asarray(value).tolist()
        artifacts={}
        for path in target.iterdir():
            if not path.is_file() or path.stat().st_size==0:raise RuntimeError(f'Empty or invalid proposal output: {path}')
            artifacts[path.name]=dict(bytes=path.stat().st_size,sha256=digest(path))
        receipt=dict(complete=True,name=item['name'],seconds=time.time()-start,checkpoint_revision=REVISION,source_commit=SOURCE,seed=12,input_identity=identity,artifacts=artifacts,layout=layout,output_keys=list(result),mask_provenance=manifest['mask_status'],integrated_into_scene=False,limitations='Learned geometry proposal; uncertain hidden shape, scale, connectivity and physical properties require fitting/review')
        (target/'receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
