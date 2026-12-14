"""Bounded parametric bottle proposal from an approximate source-frame outline.

Keeps camera, tabletop, material, and normalized profile shape fixed. Adjusts
grounded XY placement and global height/radius scales only. Never promotes the
proposal or changes a moving-object trajectory/collision model.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import differential_evolution


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('assembly', 'mask_manifest', 'outline_audit', 'destination'):
        p.add_argument(name, type=Path)
    a = p.parse_args(); cv2.setNumThreads(1)
    parent = json.loads(a.assembly.read_text())
    manifest = json.loads(a.mask_manifest.read_text())
    diagnostic = json.loads(a.outline_audit.read_text())
    image_path = a.mask_manifest.parent / manifest['image']
    inputs = [a.assembly, a.mask_manifest, a.outline_audit, image_path]
    hashes = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    for path in (a.assembly, a.mask_manifest, image_path):
        if diagnostic['input_sha256'][str(path.resolve())] != hashes[str(path.resolve())]:
            raise ValueError('Source evidence changed since outline diagnostic')
    if not diagnostic['source_frame_identity_exact'] or diagnostic['source_video_frame'] != 0:
        raise ValueError('Expected verified source timestamp')
    image = cv2.imread(str(image_path)); target = np.zeros(image.shape[:2], np.uint8)
    annotation = next(x for x in manifest['objects'] if x['name'] == 'bottle')
    cv2.fillPoly(target, [np.asarray(poly, np.int32) for poly in annotation['polygons']], 1)
    spec = parent['reference_frame_task_object']
    if spec['type'] != 'bottle' or spec['support'] != 'tabletop':
        raise ValueError('This bounded fit requires the grounded bottle')
    camera = parent['camera']; rotation = np.asarray(camera['camera_to_world_rotation'])
    center = np.asarray(camera['position']); intrinsics = np.asarray(camera['intrinsics'])
    baseline = np.array([0., 0., 1., 1.])
    bounds = [(-.04, .04), (-.04, .04), (.90, 1.05), (.75, 1.05)]
    widths = np.array([hi - lo for lo, hi in bounds])
    def dimensions(parameters):
        value = copy.deepcopy(spec)
        value['base_position'] = (np.asarray(spec['base_position']) + [parameters[0], parameters[1], 0]).tolist()
        value['height'] = spec['height'] * parameters[2]
        for row in value['profile']:
            row['radius_fraction'] *= parameters[3] / parameters[2]
        return value
    def mask(parameters, segments):
        value = dimensions(parameters)
        theta = np.arange(segments) * (2 * np.pi / segments)
        points = []
        for row in value['profile']:
            points.append(np.column_stack([row['radius_fraction'] * np.cos(theta),
                                           row['radius_fraction'] * np.sin(theta),
                                           np.full(segments, row['height_fraction'])]))
        points = np.asarray(points) * value['height'] + value['base_position']
        xyz = (points - center) @ rotation
        if np.any(xyz[..., 2] <= .01): raise ValueError('Bottle crosses camera plane')
        pixels = xyz @ intrinsics.T; pixels = np.rint(pixels[..., :2] / pixels[..., 2:]).astype(np.int32)
        result = np.zeros_like(target)
        for i in range(len(pixels) - 1):
            for j in range(segments):
                n = (j + 1) % segments
                cv2.fillConvexPoly(result, np.array([pixels[i, j], pixels[i, n], pixels[i + 1, n], pixels[i + 1, j]]), 1)
        cv2.fillPoly(result, [pixels[0]], 1); cv2.fillPoly(result, [pixels[-1]], 1)
        return result
    def iou(prediction):
        return float(np.logical_and(target, prediction).sum() / np.logical_or(target, prediction).sum())
    evaluations = 0
    def objective(parameters):
        nonlocal evaluations
        evaluations += 1
        return 1 - iou(mask(parameters, 64)) + .002 * float(np.square((parameters - baseline) / widths).sum())
    trace = []
    def checkpoint(parameters, convergence):
        row = dict(iteration=len(trace) + 1, parameters=parameters.tolist(), objective=objective(parameters))
        trace.append(row)
        if len(trace) % 5 == 0: print('OUTLINE_FIT', json.dumps(row), flush=True)
    fit = differential_evolution(objective, bounds, seed=12, popsize=8, maxiter=40,
                                 tol=1e-6, polish=False, workers=1, callback=checkpoint, x0=baseline)
    before = mask(baseline, 128); after = mask(fit.x, 128)
    before_iou, after_iou = iou(before), iou(after)
    if abs(before_iou - diagnostic['comparisons']['parametric_visual_bottle']['mask_iou']) > .002:
        raise ValueError('Baseline rasterization does not reproduce prior outline audit')
    candidate = copy.deepcopy(parent)
    candidate['reference_frame_task_object'] = dimensions(fit.x)
    candidate['reference_frame_task_object']['source_frame_fraction'] = 0.0
    candidate['reference_frame_task_object']['source_video_frame'] = 0
    candidate['reference_frame_task_object']['outline_fit_candidate'] = dict(
        accepted=False, mask_status=manifest['mask_status'],
        camera_and_table_fixed=True, support_z_fixed=True, motion_track_unchanged=True)
    for path in inputs:
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[str(path.resolve())]:
            raise ValueError('Input changed while fitting')
    a.destination.mkdir(parents=True, exist_ok=False)
    output = a.destination / 'assemblies' / a.assembly.parent.name
    output.mkdir(parents=True)
    (output / 'parametric_assemblies.json').write_text(json.dumps(candidate, indent=2))
    edge = lambda m: (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8)) == 0)
    panels = []
    for title, prediction in [('Approximate manual seed', target), ('Parent parametric outline', before), ('Proposed parametric outline', after)]:
        overlay = image.copy(); overlay[edge(target)] = [255, 0, 255]; overlay[edge(prediction)] = [0, 255, 0]
        cv2.putText(overlay, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
        panels.append(cv2.resize(overlay, (610, 480)))
    cv2.imwrite(str(a.destination / 'outline_comparison.png'), np.concatenate(panels, axis=1))
    cv2.imwrite(str(a.destination / 'proposed_mask.png'), after * 255)
    report = dict(candidate_only=True, accepted=False, input_sha256=hashes,
                  parameter_order=['base_dx_m', 'base_dy_m', 'height_scale', 'radius_scale'],
                  bounds=bounds, parameters=fit.x.tolist(), seed=12, evaluations=evaluations,
                  optimizer_success=bool(fit.success), optimizer_message=str(fit.message),
                  objective='1-IoU + 0.002*sum(((parameters-baseline)/bound_width)^2)',
                  before_iou=before_iou, after_iou=after_iou, mask_fit_improves=after_iou > before_iou,
                  height_before_m=spec['height'], height_after_m=candidate['reference_frame_task_object']['height'],
                  radius_scale=float(fit.x[3]), support_z_unchanged=True,
                  camera_table_and_materials_unchanged=True, normalized_profile_shape_preserved=True,
                  object_motion_and_collision_model_unchanged=True, trace=trace,
                  validation_pending=['Independent source-mask review', 'Source and alternate 3D views',
                                      'Moving visual/collision geometry consistency', 'Complete before/after video and contact checks'],
                  limitations=['Manual single-frame mask can be biased; this is not recovered metric ground truth.',
                               'Hidden geometry and cap asymmetry remain inferred.',
                               'Inherited world scale is estimated; dimensions are not calibrated measurements.'])
    (a.destination / 'fit_receipt.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({key: report[key] for key in ('before_iou', 'after_iou', 'parameters', 'optimizer_success', 'accepted')}), flush=True)


if __name__ == '__main__':
    main()
