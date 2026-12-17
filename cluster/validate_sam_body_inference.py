"""Run official ViTDet/MoGe2/SAM Body inference, retaining parametric outputs."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch

root = Path.home() / 'kevin'
sys.path.insert(0, str(root / 'motion_extractors/sam-3d-body'))
from sam_3d_body import load_sam_3d_body, SAM3DBodyEstimator
from tools.build_detector import HumanDetector
from tools.build_fov_estimator import FOVEstimator
from sam_3d_body.visualization.skeleton_visualizer import SkeletonVisualizer
from sam_3d_body.metadata.mhr70 import pose_info

out = root / 'eval_videos/motion_extraction_20261217/sam3d_smoke'
out.mkdir(parents=True, exist_ok=True)
assets = root / 'models/motion_sam3d_body'
model, config = load_sam_3d_body(str(assets / 'model.ckpt'), device='cuda',
                               mhr_path=str(assets / 'assets/mhr_model.pt'))
estimator = SAM3DBodyEstimator(model, config,
    human_detector=HumanDetector('vitdet', device='cuda'),
    fov_estimator=FOVEstimator('moge2', device='cuda', path=str(root / 'models/motion_moge2/model.pt')))
visualizer = SkeletonVisualizer(line_width=2, radius=4)
visualizer.set_pose_meta(pose_info)
video = cv2.VideoCapture(str(root / 'incoming/demo_vid/clip01.mov'))
fps = video.get(cv2.CAP_PROP_FPS)
records = []
for index in [0, 30, 59]:
    video.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = video.read()
    assert ok, index
    path = out / f'frame_{index:06d}.png'
    assert cv2.imwrite(str(path), frame)
    outputs = estimator.process_one_image(str(path), bbox_thr=0.8, use_mask=False)
    assert outputs, f'No person detected at frame {index}'
    for person, result in enumerate(outputs):
        arrays = {}
        for name, value in result.items():
            if isinstance(value, torch.Tensor): value = value.detach().cpu().numpy()
            if isinstance(value, np.ndarray):
                assert np.isfinite(value).all(), (index, person, name)
                arrays[name] = value
        for key in ['pred_keypoints_3d', 'pred_pose_raw', 'mhr_model_params']:
            assert key in arrays, key
        np.savez(out / f'frame_{index:06d}_person{person}.npz', **arrays)
        kp = arrays['pred_keypoints_2d']
        overlay = visualizer.draw_skeleton(frame.copy(), np.column_stack([kp, np.ones(len(kp))]))
        assert cv2.imwrite(str(out / f'frame_{index:06d}_person{person}_overlay.png'), overlay)
        records.append({'frame': index, 'timestamp_seconds': index / fps, 'person': person,
                        'arrays': {k: list(v.shape) for k,v in arrays.items()}})
    print('SAM3D_FRAME_VALIDATED', index, len(outputs), flush=True)
video.release()
(out / 'numeric_validation.json').write_text(json.dumps({
    'frames_requested': [0, 30, 59], 'source_fps': fps, 'records': records,
    'numeric_validation_passed': True, 'accuracy_evaluated': False,
    'temporal_smoothing_applied': False}, indent=2))
