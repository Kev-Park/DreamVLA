"""Exercise the actual bounded projection primitive without starting Isaac."""
import ast
from pathlib import Path
import numpy as np
from scipy.optimize import minimize


def solver():
 p=Path(__file__).resolve().parents[1]/'cluster/motion_pipeline/pickup_collision_feedback.py'
 t=ast.parse(p.read_text());f=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='project_step')
 scope=dict(np=np,minimize=minimize);exec(compile(ast.Module(body=[f],type_ignores=[]),str(p),'exec'),scope);return scope['project_step']


def test_minimum_pose_change_resolves_contact_within_bounds():
 out,ok=solver()(np.zeros(2),np.full(2,-.18),np.full(2,.18),np.array([[1.,0.]]),np.array([.05]))
 assert ok and abs(out[0]-.05)<1.e-6 and abs(out[1])<1.e-8


def test_infeasible_contact_is_reported_without_widening_joint_bounds():
 out,ok=solver()(np.zeros(1),np.array([-.01]),np.array([.01]),np.ones((1,1)),np.array([.05]))
 assert not ok and abs(out[0])<=.01000001
