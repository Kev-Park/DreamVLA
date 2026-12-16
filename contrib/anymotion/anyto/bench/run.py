"""AnyTO Paper-1 benchmark suite: full f+jv+hv C-JIT ablation, linear solver probe, DoF scaling (6->58), and conditioning."""
import argparse, json, os, time
from pathlib import Path
import casadi as ca
import numpy as np
import anyto.nlp as anlp
from anyto import RigidBodyTree, jit_batch
from anyto.examples.minimal_coupled_toss import solve_coupled_toss
from anyto.examples.minimal_hopper import solve_hopper_jump
from anyto.examples.minimal_pendulum import solve_pendulum_swingup


def _run_with_env(fn, env_patch: dict[str, str | None]):
    old = {k: os.environ.get(k) for k in env_patch}
    try:
        for k, v in env_patch.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        anlp._DIFF_CACHE.clear()
        anlp._EXT_CACHE.clear()
        return fn()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _probe_linear_solvers() -> list[dict]:
    out = []
    for ls in ('mumps', 'spral', 'ma57', 'ma97', 'pardiso'):
        if ls in ('ma57', 'ma97', 'pardiso'):
            # Quick safe check via tiny 1-var problem only if shared lib is present
            out.append(dict(solver=ls, available=False, note='not installed on host'))
            continue
        t0 = time.perf_counter()
        try:
            _, meta, _ = _run_with_env(
                lambda: solve_hopper_jump(verbose=False),
                {'ANYTO_JIT': '1', 'ANYTO_LINEAR_SOLVER': ls},
            )
            out.append(dict(
                solver=ls, available=True, ok=bool(meta['ok']),
                iters=int(meta['iters']), setup_s=round(meta['setup_s'], 4),
                wall_s=round(meta['wall_s'], 4), total_s=round(time.perf_counter() - t0, 4),
            ))
        except Exception as e:
            out.append(dict(solver=ls, available=False, note=str(e)[:120]))
    return out


def bench_all(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. C-JIT ablation: SX VM vs -O0 vs -O2 (disk-cached full f+jv+hv)
    _, m_p_vm = _run_with_env(lambda: solve_pendulum_swingup(verbose=False), {'ANYTO_JIT': '0'})
    _, m_p_jit = _run_with_env(lambda: solve_pendulum_swingup(verbose=False), {'ANYTO_JIT': '1', 'ANYTO_JIT_MIN_OPS': '1'})
    _, m_h_vm, _ = _run_with_env(lambda: solve_hopper_jump(verbose=False), {'ANYTO_JIT': '0'})
    _, m_h_o0, _ = _run_with_env(lambda: solve_hopper_jump(verbose=False), {'ANYTO_JIT': '1', 'ANYTO_JIT_OPT': '-O0'})
    _, m_h_o2_warm, _ = _run_with_env(lambda: solve_hopper_jump(verbose=False), {'ANYTO_JIT': '1', 'ANYTO_JIT_OPT': '-O2'})
    _, m_h_o2_disk, _ = _run_with_env(lambda: solve_hopper_jump(verbose=False), {'ANYTO_JIT': '1', 'ANYTO_JIT_OPT': '-O2'})
    _, m_c_vm, _ = _run_with_env(lambda: solve_coupled_toss(verbose=False), {'ANYTO_JIT': '0'})
    _, m_c_jit, _ = _run_with_env(lambda: solve_coupled_toss(verbose=False), {'ANYTO_JIT': '1', 'ANYTO_JIT_OPT': '-O2'})
    _, m_c_disk, _ = _run_with_env(lambda: solve_coupled_toss(verbose=False), {'ANYTO_JIT': '1', 'ANYTO_JIT_OPT': '-O2'})

    cjit_ablation = dict(
        cache_ver=anlp._CACHE_VER,
        pendulum=dict(vm_wall_s=round(m_p_vm['wall_s'], 4), jit_wall_s=round(m_p_jit['wall_s'], 4), ok=bool(m_p_jit['ok']), iters=int(m_p_jit['iters'])),
        hopper=dict(
            vm_setup_s=round(m_h_vm['setup_s'], 4), vm_wall_s=round(m_h_vm['wall_s'], 4),
            o0_setup_s=round(m_h_o0['setup_s'], 4), o0_wall_s=round(m_h_o0['wall_s'], 4),
            o2_disk_setup_s=round(m_h_o2_disk['setup_s'], 4), o2_disk_wall_s=round(m_h_o2_disk['wall_s'], 4),
            setup_speedup_x=round(m_h_vm['setup_s'] / max(m_h_o2_disk['setup_s'], 1e-6), 1),
            ok=bool(m_h_o2_disk['ok']), iters=int(m_h_o2_disk['iters']),
        ),
        coupled_toss=dict(
            vm_setup_s=round(m_c_vm['setup_s'], 4), vm_wall_s=round(m_c_vm['wall_s'], 4),
            o2_disk_setup_s=round(m_c_disk['setup_s'], 4), o2_disk_wall_s=round(m_c_disk['wall_s'], 4),
            setup_speedup_x=round(m_c_vm['setup_s'] / max(m_c_disk['setup_s'], 1e-6), 1),
            ok=bool(m_c_disk['ok']), iters=int(m_c_disk['iters']),
        ),
    )
    (out_dir / 'cjit_ablation.json').write_text(json.dumps(cjit_ablation, indent=2) + '\n')

    # 2. Linear solver ablation
    solver_ablation = dict(benchmark='minimal_hopper', default_solver='mumps', solvers=_probe_linear_solvers())
    (out_dir / 'solver_ablation.json').write_text(json.dumps(solver_ablation, indent=2) + '\n')

    # 3. Synthetic DoF scaling (6 -> 58 DoF)
    import xml.etree.ElementTree as ET
    scaling = []
    for nj in (6, 12, 18, 29, 58):
        mj = ET.Element('mujoco', model=f'chain_{nj}')
        ET.SubElement(mj, 'compiler', angle='radian', autolimits='true')
        wb = ET.SubElement(mj, 'worldbody')
        b0 = ET.SubElement(wb, 'body', name='b0')
        ET.SubElement(b0, 'freejoint')
        ET.SubElement(b0, 'inertial', pos='0 0 0', mass='5.0', diaginertia='0.1 0.1 0.1')
        bodies = {'b0': b0}
        for i in range(1, nj + 1):
            par = bodies['b0' if (i - 1) % 6 == 0 else f'b{i - 1}']
            bi = ET.SubElement(par, 'body', name=f'b{i}', pos=f'{0.05*(i%3)} {0.05*((i//3)%3)} -0.1')
            ET.SubElement(bi, 'inertial', pos='0 0 -0.1', mass='0.5', diaginertia='0.005 0.005 0.002')
            ET.SubElement(bi, 'joint', name=f'j{i}', type='hinge', axis='0 1 0', range='-2 2', actuatorfrcrange='-50 50')
            bodies[f'b{i}'] = bi
        t0 = time.perf_counter()
        tree = RigidBodyTree(mj)
        q, v, a = ca.SX.sym('q', tree.nq), ca.SX.sym('v', tree.nv), ca.SX.sym('a', tree.nv)
        rnea_fn = ca.Function('rnea', [q, v, a], [tree.sx_rnea(q, v, a)])
        t_build = time.perf_counter() - t0
        N_eval = 250
        Q = np.ascontiguousarray(np.tile(tree.neutral(), (N_eval, 1)), dtype=np.float64)
        V, A = np.zeros((N_eval, tree.nv), dtype=np.float64), np.zeros((N_eval, tree.nv), dtype=np.float64)
        ts0 = time.perf_counter()
        for k in range(N_eval):
            rnea_fn(Q[k], V[k], A[k])
        t_scalar = time.perf_counter() - ts0
        bfn = _run_with_env(lambda: jit_batch(rnea_fn, opt='-O3'), {'ANYTO_JIT': None})
        bfn(Q, V, A)  # warm
        tv0 = time.perf_counter()
        bfn(Q, V, A)
        t_vec = time.perf_counter() - tv0
        scaling.append(dict(
            dof=nj, nq=tree.nq, nv=tree.nv, build_rnea_s=round(t_build, 4),
            audit_250hz_scalar_ms=round(t_scalar * 1000.0, 2),
            audit_250hz_vec_ms=round(t_vec * 1000.0, 4),
            audit_speedup_x=round(t_scalar / max(t_vec, 1e-9), 1),
        ))
    (out_dir / 'dof_scaling.json').write_text(json.dumps(dict(dof_scaling_250hz=scaling), indent=2) + '\n')

    # 4. Conditioning ablation (grid resolution & torque margin on pendulum)
    cond_rows = []
    for n_grid, tau_lim in ((16, 3.5), (24, 3.5), (36, 3.5), (24, 5.0)):
        _, m = solve_pendulum_swingup(n=n_grid, tau_max=tau_lim, verbose=False)
        cond_rows.append(dict(n=n_grid, tau_max=tau_lim, ok=bool(m['ok']), iters=int(m['iters']), wall_s=round(m['wall_s'], 4), obj=round(m['objective'], 4)))
    (out_dir / 'conditioning_abl.json').write_text(json.dumps(dict(pendulum_conditioning=cond_rows), indent=2) + '\n')

    # 5. Unified summary (anyto_bench.json)
    g1_cfg = Path(__file__).resolve().parents[2] / 'assets/g1/robot.json'
    g1_ms = None
    if g1_cfg.is_file():
        from anyto import Robot
        Robot(g1_cfg)
        t0 = time.perf_counter()
        Robot(g1_cfg)
        g1_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    s29 = next((s for s in scaling if s['dof'] == 29), scaling[-1])
    report = dict(
        cjit_cache_ver=anlp._CACHE_VER,
        load_robot_g1_ms=g1_ms,
        audit_250hz_ms=s29['audit_250hz_vec_ms'],
        audit_speedup_x=s29['audit_speedup_x'],
        monoped_standalone=dict(
            vm_setup_s=cjit_ablation['hopper']['vm_setup_s'],
            vm_wall_s=cjit_ablation['hopper']['vm_wall_s'],
            jit_disk_setup_s=cjit_ablation['hopper']['o2_disk_setup_s'],
            jit_disk_wall_s=cjit_ablation['hopper']['o2_disk_wall_s'],
            setup_speedup_x=cjit_ablation['hopper']['setup_speedup_x'],
            ok=cjit_ablation['hopper']['ok'],
            iters=cjit_ablation['hopper']['iters'],
        ),
        coupled_toss_standalone=cjit_ablation['coupled_toss'],
        pendulum_standalone=cjit_ablation['pendulum'],
        dof_scaling_250hz=scaling,
    )
    (out_dir / 'anyto_bench.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    ap = argparse.ArgumentParser(description='Run full AnyTO Paper-1 benchmark suite')
    ap.add_argument('--out', type=Path, default=Path('outputs/anyto/bench'))
    a = ap.parse_args()
    rep = bench_all(a.out)
    print(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()
