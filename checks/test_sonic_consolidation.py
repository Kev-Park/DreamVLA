"""Compare extracted execution against frozen pre-refactor methods.

NumPy-backed tensors exercise ordering and arithmetic without local Isaac/Torch.
This is a code parity check, not a simulator or task-success evaluation.
"""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "contrib/drawer_button/dreamvla_drawer_button/isaac"
BEFORE = json.loads((ROOT / "checks/fixtures/sonic_before_consolidation.json").read_text())


class Tensor(np.ndarray):
    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def to(self, device):
        return self


def tensor(value):
    return np.asarray(value, dtype=np.float32).view(Tensor)


def method(filename, classname, name):
    tree = ast.parse((SOURCE / filename).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == classname)
    return ast.unparse(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name))


def compile_method(source):
    namespace = {
        "torch": SimpleNamespace(Tensor=Tensor, from_numpy=tensor),
        "RepairSpec": SimpleNamespace,
        "compose_latent": lambda reference, actions, cfg: reference + actions * cfg.residual_scale,
        "compose_dreamvla_token": lambda reference, actions, scale: reference + actions * scale,
        "compose": lambda reference, actions, spec: reference + actions * spec.scale,
    }
    exec(compile(source, "<sonic-parity-check>", "exec"), namespace)
    return next(value for key, value in namespace.items() if key in (
        "process_actions", "_decode_and_scale_actions"))


def actor(gpu):
    trace = []
    value = SimpleNamespace(
        _raw_actions=tensor(np.zeros((2, 4))),
        _full_latent=tensor(np.zeros((2, 4))),
        _decoded_actions=tensor(np.zeros((2, 4))),
        _joint_targets=tensor(np.zeros((2, 4))),
        _asset=SimpleNamespace(data=SimpleNamespace(
            default_joint_pos=tensor(np.arange(8).reshape(2, 4) / 10))),
        _joint_ids=[0, 1, 2, 3], _action_scale=0.37,
        cfg=SimpleNamespace(residual_scale=0.1, residual_transform="multiplicative_free",
                            token_postprocess="fsq32_lattice_round"),
        _use_cuda_ort=gpu, _decoder_output_name="out", _decoder_input_name="in",
        _io_binding=object(), device="cpu",
    )
    def reference():
        trace.append("encode")
        return tensor(np.arange(8).reshape(2, 4) / 20)
    value._encode_reference_motion = reference
    value._append_history = lambda: trace.append("history")
    def assemble():
        trace.append("assemble")
        value._decoder_input = value._full_latent + 0.25
    value._assemble_decoder_input = assemble
    def cpu_decode(outputs, inputs):
        trace.append("cpu_decode")
        assert outputs == ["out"]
        return [inputs["in"] * 1.5]
    value._decoder_session = SimpleNamespace(run=cpu_decode)
    def gpu_decode(session, binding):
        assert session is value._decoder_session and binding is value._io_binding
        trace.append("gpu_decode")
        value._decoded_actions[:] = value._decoder_input * 1.5
    value._ort_execution = SimpleNamespace(run=gpu_decode)
    return value, trace


@pytest.mark.parametrize("gpu", [False, True])
@pytest.mark.parametrize("filename,classname", [
    ("sonic_action.py", "SonicLatentAction"),
    ("sonic_dreamvla_experiment.py", "DreamVlaSonicLatentAction"),
    ("sonic_teacher_repair.py", "TeacherRepairAction"),
])
def test_execution_matches_pre_refactor(filename, classname, gpu):
    before, before_trace = actor(gpu)
    after, after_trace = actor(gpu)
    old = compile_method(BEFORE["methods"][filename])
    new_source = method(filename, classname, "process_actions")
    old_body = ast.parse(BEFORE["methods"][filename]).body[0].body
    new_body = ast.parse(new_source).body[0].body
    first_shared = next(i for i, node in enumerate(old_body)
                        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                        and isinstance(node.value.func, ast.Attribute)
                        and node.value.func.attr == "_append_history")
    assert [ast.dump(node) for node in old_body[:first_shared]] == [
        ast.dump(node) for node in new_body[:-1]]
    new = compile_method(new_source)
    shared = compile_method(method("sonic_action.py", "SonicLatentAction",
                                   "_decode_and_scale_actions"))
    after._decode_and_scale_actions = lambda: shared(after)
    for offset in (0.0, 0.2):  # Repeated calls also exercise overwriting buffers.
        actions = tensor(np.linspace(-0.8, 0.8, 8).reshape(2, 4) + offset)
        old(before, actions)
        new(after, actions)
        for name in ("_raw_actions", "_full_latent", "_decoded_actions", "_joint_targets"):
            np.testing.assert_array_equal(getattr(before, name), getattr(after, name))
    assert before_trace == after_trace


def test_shared_reset_is_an_exact_move_and_old_export_remains():
    tree = ast.parse((SOURCE / "sonic_common.py").read_text())
    reset = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name == "reset_sonic_joints_for_motion")
    assert ast.dump(reset, include_attributes=False) == ast.dump(
        ast.parse(BEFORE["reset"]).body[0], include_attributes=False)
    for name in ("motion_tracking_open_drawer_sonic_env.py",
                 "motion_tracking_button_press_sonic_env.py"):
        tree = ast.parse((SOURCE / name).read_text())
        assert any(isinstance(n, ast.ImportFrom) and n.module == "sonic_common"
                   and any(alias.name == "reset_sonic_joints_for_motion" for alias in n.names)
                   for n in tree.body)
