"""Refine video pose against detected COCO joints; preserve first-pass outputs."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clip', type=int, required=True)
    args = parser.parse_args()
    root = Path.home() / 'kevin'
    os.chdir(root / 'GVHMR')
    sys.path.insert(0, str(root / 'GVHMR'))
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from hmr4d.utils.body_model.smplx_lite import SmplxLiteCoco17, SmplxLiteSmplN24
    torch.set_num_threads(2)
    torch.manual_seed(42)
    source = root / f'eval_videos/demo_reconstruction/clip{args.clip:02d}'
    version=os.environ.get('DEMO_RECONSTRUCTION_VERSION','2')
    dest = root / f'eval_videos/demo_reconstruction_v{version}/clip{args.clip:02d}'
    dest.mkdir(parents=True, exist_ok=True)
    old = np.load(source / 'human_parameters.npz')
    detector = torch.load(source / 'preprocess/vitpose.pt', map_location='cpu').cuda()
    assert detector.ndim == 3 and detector.shape[1:] == (17, 3)
    params = {k: torch.tensor(old[f'incam_{k}'], device='cuda') for k in
              ['body_pose', 'global_orient', 'transl', 'betas']}
    original = {k: v.clone() for k, v in params.items()}
    for key in ('body_pose', 'global_orient', 'transl'):
        params[key].requires_grad_(True)
    body = SmplxLiteCoco17().cuda().eval()
    with torch.no_grad():
        initial_joints=body(**params)
    stationary=[]
    for joint in [15,16]:
        valid=detector[:,joint,2]>.6
        pixels=detector[valid,joint,:2]
        if len(pixels)>len(detector)*.8:
            spread=torch.quantile(torch.linalg.norm(pixels-pixels.median(0).values,dim=-1),.9)
            if float(spread)<12: stationary.append(joint)
    anchors=initial_joints[:15,stationary].median(0).values if stationary else None
    K = torch.tensor(old['K_fullimg'], device='cuda')
    weight = detector[..., 2].clamp(0, 1).square() * (detector[..., 2] >= .5)
    assert weight.sum() > 0
    def project():
        joints = body(**params)
        pixels = torch.einsum('fij,fkj->fki', K, joints)
        return pixels[..., :2] / pixels[..., 2:].clamp(min=.1)
    def error():
        return (project() - detector[..., :2]).square().sum(-1).sqrt()
    with torch.no_grad():
        before = error().cpu().numpy()
    optimizer = torch.optim.Adam([v for v in params.values() if v.requires_grad], lr=.008)
    for iteration in range(240):
        optimizer.zero_grad()
        difference = (project() - detector[..., :2]) / 100.
        reprojection = ((difference.square().sum(-1) + .01).sqrt() * weight).sum() / weight.sum()
        prior = .025 * (params['body_pose'] - original['body_pose']).square().mean()
        prior += .1 * (params['transl'] - original['transl']).square().mean()
        prior += .025 * (params['global_orient'] - original['global_orient']).square().mean()
        smooth = 0
        for key in ('body_pose', 'global_orient', 'transl'):
            value = params[key]
            smooth += (value[2:] - 2 * value[1:-1] + value[:-2]).square().mean()
        contact=0
        if stationary:
            current_joints=body(**params)
            contact=.3*((current_joints[:,stationary]-anchors)/.05).square().mean()
        loss = reprojection + prior + .15 * smooth + contact
        loss.backward()
        optimizer.step()
        if iteration % 60 == 0:
            print(iteration, 'objective', float(loss), flush=True)
    with torch.no_grad():
        after = error().cpu().numpy()
        model24 = SmplxLiteSmplN24().cuda().eval()
        incam = model24(**params).cpu().numpy()
        skeleton_root = model24.get_skeleton(params['betas'])[:, 0].cpu().numpy()
    # A single stationary camera transform, rather than independent drifting world poses.
    c = old['incam_joints_smpl24'][0]
    w = old['global_joints_smpl24'][0]
    u, _, vt = np.linalg.svd((c - c.mean(0)).T @ (w - w.mean(0)))
    R = vt.T @ u.T
    if np.linalg.det(R) < 0:
        vt[-1] *= -1
        R = vt.T @ u.T
    t = w.mean(0) - R @ c.mean(0)
    export = {'fps': old['fps'], 'K_fullimg': old['K_fullimg'], 'incam_joints_smpl24': incam}
    for key, value in params.items():
        export[f'incam_{key}'] = value.detach().cpu().numpy()
    export['global_body_pose'] = export['incam_body_pose'].copy()
    export['global_betas'] = export['incam_betas'].copy()
    export['global_global_orient'] = Rotation.from_matrix(R @ Rotation.from_rotvec(export['incam_global_orient']).as_matrix()).as_rotvec().astype(np.float32)
    export['global_transl'] = ((export['incam_transl'] + skeleton_root) @ R.T + t - skeleton_root).astype(np.float32)
    with torch.no_grad():
        export['global_joints_smpl24'] = model24(**{k: torch.tensor(export[f'global_{k}'], device='cuda') for k in params}).cpu().numpy()
    assert all(np.isfinite(v).all() for v in export.values())
    np.savez(dest / 'human_parameters.npz', **export)
    np.savez(dest / 'reprojection_diagnostics.npz', detector=detector.cpu().numpy(), before_px=before, after_px=after)
    valid = weight.cpu().numpy() > 0
    receipt = dict(complete=True, source=str(source), frames=len(incam),
        method='confidence-weighted image reprojection refinement, pose prior, temporal acceleration regularization, fixed camera transform',
        median_detector_error_before_px=float(np.median(before[valid])),
        median_detector_error_after_px=float(np.median(after[valid])),
        p95_detector_error_before_px=float(np.percentile(before[valid], 95)),
        p95_detector_error_after_px=float(np.percentile(after[valid], 95)),
        stationary_coco_ankles=stationary,
        contact_method='3D anchor when >80% confident frames and 90th-percentile image displacement <12 px',
        limitations=['detector agreement is not ground-truth accuracy', 'occluded joints and depth remain ambiguous',
                     'intrinsics and metric scale are still estimated', 'hands not recovered'])
    (dest / 'human_receipt.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
