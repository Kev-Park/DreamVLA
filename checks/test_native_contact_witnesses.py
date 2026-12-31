"""Sparse/unordered SDK pair chunks must keep the matching witness and normal."""
import torch
from cluster.motion_pipeline.native_grasp_search import deepest_contact_witnesses


def test_deepest_points_follow_pair_starts_instead_of_global_array_order():
    sep=torch.tensor([-.07,-.02,.01,-.04,-.08]);points=torch.arange(15).reshape(5,3).float();normals=-points
    distance,point,normal,valid=deepest_contact_witnesses(sep,points,normals,torch.tensor([2,0,3]),torch.tensor([3,0,0]))
    torch.testing.assert_close(distance,torch.tensor([-.08,1.,-.07]))
    torch.testing.assert_close(point,torch.stack([points[4],torch.zeros(3),points[0]]))
    torch.testing.assert_close(normal,-point);torch.testing.assert_close(valid,torch.tensor([True,False,True]))


def test_no_contacts_does_not_expose_uninitialized_buffer_values():
    result=deepest_contact_witnesses(torch.full((4,),float('nan')),torch.full((4,3),float('nan')),torch.full((4,3),float('nan')),torch.zeros(2,dtype=torch.long),torch.zeros(2,dtype=torch.long))
    torch.testing.assert_close(result[0],torch.ones(2));torch.testing.assert_close(result[1],torch.zeros((2,3)));assert not result[3].any()
