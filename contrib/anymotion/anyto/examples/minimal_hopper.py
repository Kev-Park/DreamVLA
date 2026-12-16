"""Standalone AnyTO example: 2-DoF floating-base monoped jumping forward 0.35 m with zero external assets."""
import time
import casadi as ca
import numpy as np
from anyto import G, NLP, RigidBodyTree, SA, SL, SV, add_hs_defects, friction_pyramid, run_ipopt_nlp

HOPPER_MJCF = """<mujoco model="monoped">
  <compiler angle="radian" autolimits="true"/>
  <worldbody>
    <body name="torso">
      <freejoint/>
      <inertial pos="0 0 0" mass="4.0" diaginertia="0.08 0.08 0.08"/>
      <body name="thigh" pos="0 0 -0.08">
        <joint name="hip" type="hinge" axis="0 1 0" range="-1.6 1.6" actuatorfrcrange="-80 80"/>
        <inertial pos="0 0 -0.15" mass="0.4" diaginertia="0.004 0.004 0.001"/>
        <body name="shin" pos="0 0 -0.30">
          <joint name="knee" type="hinge" axis="0 1 0" range="0.15 2.4" actuatorfrcrange="-80 80"/>
          <inertial pos="0 0 -0.15" mass="0.3" diaginertia="0.003 0.003 0.001"/>
          <body name="foot" pos="0 0 -0.30">
            <inertial pos="0 0 0" mass="0.01" diaginertia="1e-4 1e-4 1e-4"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>"""


def solve_hopper_jump(verbose: bool = True):
    tree = RigidBodyTree(HOPPER_MJCF)
    foot_id = tree.get_frame_id('foot')
    q, v, a, f, dv = ca.SX.sym('q', tree.nq), ca.SX.sym('v', tree.nv), ca.SX.sym('a', tree.nv), ca.SX.sym('f', 3), ca.SX.sym('dv', tree.nv)
    oMi_R, oMi_p, oMf_p = tree.sx_frames_fk(q)
    J_foot = tree.sx_frame_jacobian_lwa(oMi_R, oMi_p, oMf_p[foot_id], foot_id)[:3, :]
    inv_dyn = ca.Function('inv_dyn', [q, v, a, f], [tree.sx_rnea(q, v, a) - J_foot.T @ f])
    foot_kin = ca.Function('foot_kin', [q, v], [oMf_p[foot_id], J_foot @ v])
    integ = ca.Function('integ', [q, dv], [tree.sx_integrate(q, dv)])

    q0 = tree.neutral()
    q0[7], q0[8] = -0.6, 1.2
    p_f0 = tree.frame_placements(q0)[3][foot_id]
    q0[2] = float(-p_f0[2])
    q0[0] = float(-p_f0[0])

    nlp = NLP()
    mg = tree.mass * G
    phases, prev = [], None
    for name, contact, n, T_bnd in (('push', True, 8, (0.18, 0.45)), ('flight', False, 10, (0.25, 0.65))):
        Q = nlp.var(tree.nq, n + 1) if prev is None else np.hstack([prev['Q'][:, -1:], nlp.var(tree.nq, n)])
        Qm = nlp.var(tree.nq, n)
        Vs = nlp.var(tree.nv, n + 1) if prev is None else np.hstack([prev['Vs'][:, -1:], nlp.var(tree.nv, n)])
        Vms, As, Ams = nlp.var(tree.nv, n), nlp.var(tree.nv, n + 1), nlp.var(tree.nv, n)
        T = nlp.var(1, lb=T_bnd[0], ub=T_bnd[1])
        F = nlp.var(3, n + 1) if contact else np.zeros((0, n + 1), int)
        Fm = nlp.var(3, n) if contact else np.zeros((0, n), int)
        for X in (Q, Qm):
            nlp.bound(X[1], -1e-4, 1e-4)  # sagittal plane
            nlp.bound(X[3], -1e-4, 1e-4)
            nlp.bound(X[5], -1e-4, 1e-4)
            nlp.bound(X[7], -1.6, 1.6)
            nlp.bound(X[8], 0.15, 2.4)
            nlp.bound(X[2], 0.20, 2.0)

        def dyn(qk, vks, aks, *fl):
            vk, ak = SV * vks, SA * aks
            fk = SL * fl[0] if contact else ca.DM.zeros(3)
            res = inv_dyn(qk, vk, ak, fk)
            rows = [(res[:6] / mg, 0.0, 0.0), (res[6:8] / 80.0, -1.0, 1.0)]
            pf, vf = foot_kin(qk, vk)
            if contact:
                rows.extend([(pf[2], 0.0, 0.0), (vf, 0.0, 0.0), (friction_pyramid(fk, 0.8), 0.0, np.inf)])
            else:
                rows.append((pf[2], 0.0, np.inf))
            return rows

        nlp.subject_to(dyn, [Q, Vs, As, F] if contact else [Q, Vs, As])
        nlp.subject_to(dyn, [Qm, Vms, Ams, Fm] if contact else [Qm, Vms, Ams])
        nlp.subject_to(
            lambda q0_, qm_, q1_, v0s, vms, v1s, a0s, ams, a1s, t: (
                rows := [],
                add_hs_defects(rows, q0_, qm_, q1_, SV * v0s, SV * vms, SV * v1s, SA * a0s, SA * ams, SA * a1s, t / n, integ),
            )[0],
            [Q[:, :-1], Qm, Q[:, 1:], Vs[:, :-1], Vms, Vs[:, 1:], As[:, :-1], Ams, As[:, 1:], T],
        )
        nlp.minimize(lambda a0s, ams, a1s: 5e-2 * (ca.sumsqr(a0s) + ca.sumsqr(ams) + ca.sumsqr(a1s)), [As[:, :-1], Ams, As[:, 1:]])
        phases.append(dict(name=name, Q=Q, Qm=Qm, Vs=Vs, Vms=Vms, As=As, Ams=Ams, F=F, Fm=Fm, T=T, n=n, contact=contact))
        prev = phases[-1]

    nlp.bound(phases[0]['Q'][:, 0], q0, q0)
    nlp.bound(phases[0]['Vs'][:, 0], 0.0, 0.0)
    nlp.bound(phases[1]['Q'][0, -1], 0.35, 0.45)
    nlp.bound(phases[1]['Q'][2, 5], 0.80, 1.50)

    x0 = np.zeros(nlp.nx)
    for d in phases:
        x0[d['Q']] = q0[:, None]
        x0[d['Qm']] = q0[:, None]
        x0[d['T']] = 0.35
        if d['contact']:
            x0[d['F'][2]] = mg / SL
            x0[d['Fm'][2]] = mg / SL
    t0 = time.perf_counter()
    x_sol, meta = run_ipopt_nlp(nlp, x0, tag='monoped', max_iter=300, verbose=verbose)
    meta['total_s'] = time.perf_counter() - t0
    return x_sol, meta, phases


if __name__ == '__main__':
    _, meta, _ = solve_hopper_jump(verbose=False)
    print('Solved standalone AnyTO monoped jump:', meta)
    assert meta['ok'], meta
