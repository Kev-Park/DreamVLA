"""Reorient a loaded hand around its measured contact instead of sliding it."""
from .retarget_grasp_patch import main


if __name__=='__main__':main(mode='contact_pivot')
