"""Run official GVHMR on originals and export editable SMPL-X parameters/joints."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clip', required=True, type=int)
    args = parser.parse_args()
    root = Path.home()/'kevin'
    repo = root/'GVHMR'
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    import numpy as np
    import torch
    import hydra
    from hydra import initialize_config_module, compose
    from hmr4d.configs import register_store_gvhmr
    from hmr4d.utils.net_utils import detach_to_cpu
    from hmr4d.utils.body_model.smplx_lite import SmplxLiteSmplN24
    torch.set_num_threads(2)
    torch.manual_seed(42)
    output = root/'eval_videos/demo_reconstruction'
    name = f'clip{args.clip:02d}'
    spec = importlib.util.spec_from_file_location('official_demo', repo/'tools/demo/demo.py')
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    register_store_gvhmr()
    with initialize_config_module(version_base='1.3', config_module='hmr4d.configs'):
        cfg = compose(config_name='demo', overrides=[f'video_name={name}',f'output_root={output}', 'static_cam=True'])
    folder = Path(cfg.output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    Path(cfg.preprocess_dir).mkdir(exist_ok=True)
    original = root/f'incoming/demo_vid/{name}.mov'
    video = Path(cfg.video_path)
    if not video.exists():
        video.symlink_to(original)
    assert video.resolve() == original.resolve()
    result = Path(cfg.paths.hmr4d_results)
    if not result.exists():
        demo.run_preprocess(cfg)
        data = demo.load_data_dict(cfg)
        model = hydra.utils.instantiate(cfg.model, _recursive_=False)
        model.load_pretrained_model(cfg.ckpt_path)
        model = model.eval().cuda()
        with torch.no_grad():
            pred = detach_to_cpu(model.predict(data, static_cam=True))
        torch.save(pred, result)
        del model
        torch.cuda.empty_cache()
    pred = torch.load(result, map_location='cpu')
    export = {'K_fullimg': pred['K_fullimg'].numpy(), 'fps': np.array(30.)}
    body = SmplxLiteSmplN24().eval().cuda()
    with torch.no_grad():
        for frame in ['global','incam']:
            params = pred[f'smpl_params_{frame}']
            for key, value in params.items():
                export[f'{frame}_{key}'] = value.numpy()
            joints = []
            count = len(params['body_pose'])
            for start in range(0, count, 32):
                chunk = {k: (v[start:start+32] if len(v)>1 else v).cuda() for k,v in params.items()}
                joints.append(body(**chunk).cpu().numpy())
            export[f'{frame}_joints_smpl24'] = np.concatenate(joints)
    assert all(np.isfinite(v).all() for v in export.values())
    np.savez(folder/'human_parameters.npz', **export)
    (folder/'human_receipt.json').write_text(json.dumps(dict(
        complete=True, frames=count, fps=30, source=str(original),
        camera_assumption='stationary camera; GVHMR image-diagonal focal-length heuristic, not measured calibration',
        camera_intrinsics_provenance='Default estimate_K: f=sqrt(width**2+height**2), principal point at image center; no f_mm override supplied',
        global_axes='GVHMR Y-up', source_revision='ee960bb6e2ea2d381aa97f08e9b71ef320b624b1',
        hand_pose='not recovered; GVHMR body-only prediction',
        metric_scale='model-estimated; no measured calibration supplied'),indent=2))
    print('COMPLETE', name, count, flush=True)


if __name__ == '__main__':
    main()
