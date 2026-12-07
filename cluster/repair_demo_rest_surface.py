"""Candidate rest-surface untangling; preserves topology, skinning and skeleton.

Produces a template displacement, never a replacement animated mesh. This is a
local geometry pilot, not a claim that arbitrary poses are intersection-free.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from audit_demo_human_self import crossing


def reference_intersections(vertices, faces):
    tri = vertices[faces]
    center = tri.mean(1)
    radius = np.linalg.norm(tri-center[:, None], axis=2).max(1)
    pairs = cKDTree(center).query_pairs(2*radius.max(), output_type='ndarray')
    i, j = pairs.T
    keep = np.linalg.norm(center[i]-center[j], axis=1) <= radius[i]+radius[j]
    keep &= ~(faces[i, :, None] == faces[j, None, :]).any((1, 2))
    i, j = i[keep], j[keep]
    lo, hi = tri.min(1), tri.max(1)
    keep = ((hi[i] >= lo[j]) & (hi[j] >= lo[i])).all(1)
    i, j = i[keep], j[keep]
    hit = crossing(tri[i], tri[j])
    return np.column_stack((i[hit], j[hit]))


def sweep_intersections(vertices, faces):
    """Exact same narrow-phase test with a bounded-memory AABB sweep."""
    tri=vertices[faces];lo=tri.min(1);hi=tri.max(1)
    axis=int(np.ptp(vertices,axis=0).argmax())
    order=np.argsort(lo[:,axis]);starts=lo[order,axis];rows=[]
    for position,i in enumerate(order):
        end=np.searchsorted(starts,hi[i,axis],side='right')
        j=order[position+1:end]
        keep=((hi[i]>=lo[j])&(hi[j]>=lo[i])).all(1)
        j=j[keep]
        j=j[~(faces[i,:,None]==faces[j,None,:]).any((1,2))]
        if len(j):rows.append(np.column_stack((np.full(len(j),i),j)))
    if not rows:return np.empty((0,2),dtype=int)
    pairs=np.concatenate(rows);hit=crossing(tri[pairs[:,0]],tri[pairs[:,1]])
    return np.sort(pairs[hit],axis=1)


def intersections(vertices,faces):
    """Same exact triangle test with bounded batches of 3D sphere candidates."""
    tri=vertices[faces];lo=tri.min(1);hi=tri.max(1);center=tri.mean(1)
    radius=np.linalg.norm(tri-center[:,None],axis=2).max(1)
    tree=cKDTree(center);largest=radius.max();rows=[]
    for start in range(0,len(tri),256):
        neighbors=tree.query_ball_point(center[start:start+256],radius[start:start+256]+largest+1e-12,workers=1)
        for offset,candidates in enumerate(neighbors):
            i=start+offset;j=np.asarray(candidates,dtype=int);j=j[j>i]
            keep=((hi[i]>=lo[j])&(hi[j]>=lo[i])).all(1);j=j[keep]
            j=j[~(faces[i,:,None]==faces[j,None,:]).any((1,2))]
            if len(j):rows.append(np.column_stack((np.full(len(j),i),j)))
    if not rows:return np.empty((0,2),dtype=int)
    pairs=np.concatenate(rows);hit=crossing(tri[pairs[:,0]],tri[pairs[:,1]])
    return np.sort(pairs[hit],axis=1)


def separation(a, b):
    """Minimum triangle SAT translation, with an explicit positive gap."""
    ea, eb = np.roll(a, -1, axis=0)-a, np.roll(b, -1, axis=0)-b
    axes = np.vstack((np.cross(ea[0], ea[1]), np.cross(eb[0], eb[1]),
                      np.cross(ea[:, None], eb[None, :]).reshape(-1, 3)))
    lengths = np.linalg.norm(axes, axis=1)
    axes = axes[lengths > 1e-12]/lengths[lengths > 1e-12, None]
    pa, pb = a@axes.T, b@axes.T
    forward = pb.max(0)-pa.min(0)+2e-5
    backward = pa.max(0)-pb.min(0)+2e-5
    candidates = np.r_[forward, backward]
    index = int(candidates.argmin())
    return axes[index % len(axes)]*candidates[index]*(1 if index < len(axes) else -1)


def run(folder, destination):
    import torch
    torch.set_num_threads(1)
    root = Path.home()/'kevin/GVHMR'
    os.chdir(root)
    sys.path.insert(0, str(root))
    from hmr4d.utils.body_model.smplx_lite import SmplxLite
    model = SmplxLite().eval()
    h = np.load(folder/'human_parameters.npz')
    betas = torch.tensor(h['incam_betas'][:1])
    # Zero all rotations: the correction is in canonical template coordinates.
    model.other_default_pose.zero_()
    with torch.no_grad():
        vertices = model(body_pose=torch.zeros((1, 63)), betas=betas,
                         global_orient=torch.zeros((1, 3))).numpy()[0].astype(float)
    original = vertices.copy()
    faces = np.asarray(model.faces)
    destination.mkdir(parents=True, exist_ok=False)
    history = []
    # Eyeballs are separate connected shells. Resolve their overlap as coherent
    # components first: per-triangle pushing crumples them and creates crossings.
    edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    count,labels=connected_components(coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(vertices),len(vertices))))
    component_repairs=[]
    for component in range(count):
        ids=np.flatnonzero(labels==component)
        if len(ids)>1000:continue
        center=original[ids].mean(0)
        for scale in np.linspace(1.,.70,31):
            vertices[ids]=center+(original[ids]-center)*scale
            pairs=intersections(vertices,faces)
            relevant=any(np.any(labels[faces[pair]]==component) for pair in pairs)
            if not relevant:break
        component_repairs.append(dict(component=component,scale=float(scale),remaining_crossings=bool(relevant)))
    np.savez(destination/'component_only_correction.npz',template_offset=vertices-original,betas=betas.numpy(),faces=faces)
    component_pairs=intersections(vertices,faces)
    print('COMPONENT_REPAIR',json.dumps(dict(repairs=component_repairs,crossings=len(component_pairs))),flush=True)
    # Keep the best complete surface; reject updates that increase intersections.
    best=vertices.copy();best_count=len(component_pairs)
    for iteration in range(60):
        pairs = intersections(vertices, faces)
        row = dict(iteration=iteration, crossings=len(pairs),
                   max_displacement_m=float(np.linalg.norm(vertices-original, axis=1).max()))
        history.append(row)
        if iteration % 10 == 0 or not len(pairs):
            print(json.dumps(row), flush=True)
        if not len(pairs):
            break
        # Recompute each local pair after prior updates, avoiding incompatible
        # averaged translations. No faces are removed or boolean-unioned.
        for i, j in pairs:
            a, b = vertices[faces[i]], vertices[faces[j]]
            if not crossing(a[None], b[None])[0]:
                continue
            shift = separation(a, b)*.51
            vertices[faces[i]] += shift
            vertices[faces[j]] -= shift
        remaining=intersections(vertices,faces)
        if len(remaining)<best_count:
            best=vertices.copy();best_count=len(remaining)
        if np.linalg.norm(vertices-original, axis=1).max() > .02:
            break  # reject large deformations rather than mutilating anatomy
    vertices=best
    remaining = intersections(vertices, faces)
    np.savez(destination/'template_correction.npz',
             template_offset=vertices-original, betas=betas.numpy(), faces=faces)
    receipt = dict(candidate_only=True, remaining_crossings=len(remaining),
                   max_displacement_m=float(np.linalg.norm(vertices-original, axis=1).max()),
                   topology_preserved=True, skeleton_preserved=True,
                   posed_motion_checked=False, history=history)
    receipt['component_repairs']=component_repairs
    (destination/'audit.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps({k: v for k, v in receipt.items() if k != 'history'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    run(args.folder.resolve(), args.destination.resolve())
