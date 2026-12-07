"""Differentiable right-arm versus static-box clearance, including triangle SAT."""
import torch

def scene_violation(vertices, offset, R, scale, origin, arm_ids, arm_faces, scene_boxes):
 device=vertices.device
 world=(vertices+offset)@R.T*scale+origin
 triangles=world[arm_faces]
 samples=[world[arm_ids],triangles.mean(1)]
 # Vertex/centroid clearance alone misses a triangle crossing a box corner.
 # Sample each edge too; the independent exact triangle-box audit remains
 # authoritative rather than treating these optimization samples as proof.
 for first,second in [(0,1),(1,2),(2,0)]:
  for fraction in [.25,.5,.75]:samples.append(triangles[:,first]*(1-fraction)+triangles[:,second]*fraction)
 samples=torch.cat(samples,0)
 distances=[]
 triangle_violations=[]
 for center,rotation,size in scene_boxes:
  tri=(triangles-center)@rotation
  # All samples lie inside these triangle bounds. A separating box-local
  # axis beyond the clearance margin guarantees zero violation for both
  # sampled SDF and triangle SAT. Retain zero entries so reduction weights
  # are unchanged, but avoid constructing 13 SAT axes for distant furniture.
  with torch.no_grad():
   low=tri.amin(dim=(0,1));high=tri.amax(dim=(0,1))
   separated=bool(((low-size>.000201)|(-size-high>.000201)).any())
  if separated:
   distances.append(torch.ones(len(samples),device=device,dtype=vertices.dtype))
   triangle_violations.append(torch.zeros(len(tri),device=device,dtype=vertices.dtype))
   continue
  q=((samples-center)@rotation).abs()-size
  distances.append(q.clamp_min(0).norm(dim=-1)+q.amax(-1).clamp_max(0))
  # Complete triangle/box separating axes catch interior crossings that
  # finite edge samples miss. Degenerate axes cannot establish separation.
  edges=torch.stack([tri[:,1]-tri[:,0],tri[:,2]-tri[:,1],tri[:,0]-tri[:,2]],1)
  basis=torch.eye(3,device=device)
  normal=torch.linalg.cross(edges[:,0],edges[:,1],dim=-1)[:,None]
  cross=torch.linalg.cross(edges[:,:,None,:].expand(-1,-1,3,-1),basis[None,None].expand(len(tri),3,-1,-1),dim=-1).reshape(-1,9,3)
  axes=torch.cat([basis[None].expand(len(tri),-1,-1),normal,cross],1)
  norms=axes.norm(dim=-1);axes=axes/norms.clamp_min(1e-12)[:,:,None]
  projected=torch.einsum('nvc,nac->nav',tri,axes)
  radius=(axes.abs()*size).sum(-1)
  gap=torch.maximum(projected.amin(-1)-radius,-radius-projected.amax(-1))
  gap=gap.masked_fill(norms<1e-10,-torch.inf).amax(-1)
  triangle_violations.append((.0002-gap).clamp_min(0))
 sdf=torch.stack(distances).amin(0)
 depth=torch.cat([(-sdf).clamp_min(0),*[(v-.0002).clamp_min(0) for v in triangle_violations]]).max()
 return torch.cat([(.0002-sdf).clamp_min(0),*triangle_violations]),depth
