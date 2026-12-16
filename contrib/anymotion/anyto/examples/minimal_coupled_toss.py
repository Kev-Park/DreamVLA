"""Standalone AnyTO example: coupled 2-body throw-and-catch with exact Newton's 3rd-law action-reaction (zero assets)."""
import casadi as ca
import numpy as np
from anyto import G, NLP, RigidBodyTree, SA, SL, SV, add_hs_defects, friction_pyramid, run_ipopt_nlp

THROWER_MJCF = """<mujoco model="thrower">
  <compiler angle="radian" autolimits="true"/>
  <worldbody>
    <body name="base">
      <freejoint/>
      <inertial pos="0 0 0" mass="6.0" diaginertia="0.12 0.12 0.12"/>
      <body name="arm" pos="0 0 0.15">
        <joint name="shoulder" type="hinge" axis="0 1 0" range="-2.4 2.4" actuatorfrcrange="-80 80"/>
        <inertial pos="0.20 0 0" mass="0.5" diaginertia="0.004 0.008 0.008"/>
        <body name="hand" pos="0.40 0 0">
          <inertial pos="0 0 0" mass="0.01" diaginertia="1e-4 1e-4 1e-4"/>
        </body>
      </body>
      <body name="foot" pos="0 0 -0.50">
        <inertial pos="0 0 0" mass="0.01" diaginertia="1e-4 1e-4 1e-4"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""

BALL_MJCF = """<mujoco model="payload">
  <compiler angle="radian"/>
  <worldbody>
    <body name="ball">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.2" diaginertia="0.01 0.01 0.01"/>
    </body>
  </worldbody>
</mujoco>"""


def solve_coupled_toss(verbose: bool = False):
    tr_a, tr_b = RigidBodyTree(THROWER_MJCF), RigidBodyTree(BALL_MJCF)
    hand_id, foot_id = tr_a.get_frame_id('hand'), tr_a.get_frame_id('foot')
    qa, va, aa, f_foot, f_hand = (
        ca.SX.sym('qa', tr_a.nq), ca.SX.sym('va', tr_a.nv), ca.SX.sym('aa', tr_a.nv),
        ca.SX.sym('ff', 3), ca.SX.sym('fh', 3),
    )
    oR, op, ofp = tr_a.sx_frames_fk(qa)
    Jh = tr_a.sx_frame_jacobian_lwa(oR, op, ofp[hand_id], hand_id)[:3, :]
    Jf = tr_a.sx_frame_jacobian_lwa(oR, op, ofp[foot_id], foot_id)[:3, :]
    # Exact Newton 3rd law: f_hand acts on thrower hand, -f_hand acts on payload CoM!
    dyn_a = ca.Function('dyn_a', [qa, va, aa, f_foot, f_hand], [tr_a.sx_rnea(qa, va, aa) - Jf.T @ f_foot - Jh.T @ f_hand])
    kin_a = ca.Function('kin_a', [qa, va], [ofp[foot_id], Jf @ va, ofp[hand_id], Jh @ va])
    dqa = ca.SX.sym('dqa', tr_a.nv)
    int_a = ca.Function('int_a', [qa, dqa], [tr_a.sx_integrate(qa, dqa)])

    qb, vb, ab, f_b = ca.SX.sym('qb', tr_b.nq), ca.SX.sym('vb', tr_b.nv), ca.SX.sym('ab', tr_b.nv), ca.SX.sym('fb', 3)
    oRb, opb, _ = tr_b.sx_frames_fk(qb)
    Jb = tr_b.sx_frame_jacobian_lwa(oRb, opb, opb[0], 0)[:3, :]
    dyn_b = ca.Function('dyn_b', [qb, vb, ab, f_b], [tr_b.sx_rnea(qb, vb, ab) - Jb.T @ f_b])
    dqb = ca.SX.sym('dqb', tr_b.nv)
    int_b = ca.Function('int_b', [qb, dqb], [tr_b.sx_integrate(qb, dqb)])

    qa0 = tr_a.neutral()
    qa0[2], qa0[7] = 0.50, 0.6
    qb0 = tr_b.neutral()
    qb0[:3] = tr_a.frame_placements(qa0)[3][hand_id]

    nlp = NLP()
    mga, mgb = tr_a.mass * G, tr_b.mass * G
    phases, prev = [], None
    for name, coupled, n, T_bnd in (('throw', True, 8, (0.20, 0.55)), ('flight', False, 8, (0.25, 0.70))):
        Qa = nlp.var(tr_a.nq, n + 1) if prev is None else np.hstack([prev['Qa'][:, -1:], nlp.var(tr_a.nq, n)])
        Qam = nlp.var(tr_a.nq, n)
        Va = nlp.var(tr_a.nv, n + 1) if prev is None else np.hstack([prev['Va'][:, -1:], nlp.var(tr_a.nv, n)])
        Vam, Aa, Aam = nlp.var(tr_a.nv, n), nlp.var(tr_a.nv, n + 1), nlp.var(tr_a.nv, n)
        Qb = nlp.var(tr_b.nq, n + 1) if prev is None else np.hstack([prev['Qb'][:, -1:], nlp.var(tr_b.nq, n)])
        Qbm = nlp.var(tr_b.nq, n)
        Vb = nlp.var(tr_b.nv, n + 1) if prev is None else np.hstack([prev['Vb'][:, -1:], nlp.var(tr_b.nv, n)])
        Vbm, Ab, Abm = nlp.var(tr_b.nv, n), nlp.var(tr_b.nv, n + 1), nlp.var(tr_b.nv, n)
        T = nlp.var(1, lb=T_bnd[0], ub=T_bnd[1])
        Ff, Ffm = nlp.var(3, n + 1), nlp.var(3, n)
        Fh = nlp.var(3, n + 1) if coupled else np.zeros((0, n + 1), int)
        Fhm = nlp.var(3, n) if coupled else np.zeros((0, n), int)
        for X in (Qa, Qam):
            nlp.bound(X[1], -1e-4, 1e-4); nlp.bound(X[3], -1e-4, 1e-4); nlp.bound(X[5], -1e-4, 1e-4); nlp.bound(X[7], -2.4, 2.4)
        for X in (Qb, Qbm):
            nlp.bound(X[1], -1e-4, 1e-4)
            nlp.bound(X[3:7], np.array([[0.0], [0.0], [0.0], [1.0]]), np.array([[0.0], [0.0], [0.0], [1.0]]))

        def dyn(qa_, vas, aas, qb_, vbs, abs_, ff_, *fl):
            va_, aa_, vb_, ab_ = SV * vas, SA * aas, SV * vbs, SA * abs_
            ff, fh = SL * ff_, (SL * fl[0] if coupled else ca.DM.zeros(3))
            ra = dyn_a(qa_, va_, aa_, ff, fh)
            rb = dyn_b(qb_, vb_, ab_, -fh)  # exact Newton 3rd law: f_A + f_B == 0
            pf, vf, ph, vh = kin_a(qa_, va_)
            rows = [
                (ra[:6] / mga, 0.0, 0.0), (ra[6:7] / 80.0, -1.0, 1.0),
                (rb[:3] / mgb, 0.0, 0.0), (rb[3:6] / mgb, 0.0, 0.0),
                (pf[2], 0.0, 0.0), (vf, 0.0, 0.0),
                (friction_pyramid(ff, 0.8), 0.0, np.inf),
            ]
            if coupled:
                rows.append((vh - vb_[:3], 0.0, 0.0))
            return rows

        args_n = [Qa, Va, Aa, Qb, Vb, Ab, Ff, Fh] if coupled else [Qa, Va, Aa, Qb, Vb, Ab, Ff]
        args_m = [Qam, Vam, Aam, Qbm, Vbm, Abm, Ffm, Fhm] if coupled else [Qam, Vam, Aam, Qbm, Vbm, Abm, Ffm]
        nlp.subject_to(dyn, args_n)
        nlp.subject_to(dyn, args_m)
        nlp.subject_to(
            lambda q0, qm, q1, v0, vm, v1, a0, am, a1, t: (
                rows := [], add_hs_defects(rows, q0, qm, q1, SV * v0, SV * vm, SV * v1, SA * a0, SA * am, SA * a1, t / n, int_a)
            )[0],
            [Qa[:, :-1], Qam, Qa[:, 1:], Va[:, :-1], Vam, Va[:, 1:], Aa[:, :-1], Aam, Aa[:, 1:], T],
        )
        nlp.subject_to(
            lambda q0, qm, q1, v0, vm, v1, a0, am, a1, t: (
                rows := [], add_hs_defects(rows, q0, qm, q1, SV * v0, SV * vm, SV * v1, SA * a0, SA * am, SA * a1, t / n, int_b)
            )[0],
            [Qb[:, :-1], Qbm, Qb[:, 1:], Vb[:, :-1], Vbm, Vb[:, 1:], Ab[:, :-1], Abm, Ab[:, 1:], T],
        )
        nlp.minimize(lambda a0, am, a1: 2e-2 * (ca.sumsqr(a0) + ca.sumsqr(am) + ca.sumsqr(a1)), [Aa[:, :-1], Aam, Aa[:, 1:]])
        phases.append(dict(name=name, coupled=coupled, Qa=Qa, Qam=Qam, Va=Va, Vam=Vam, Aa=Aa, Aam=Aam,
                           Qb=Qb, Qbm=Qbm, Vb=Vb, Vbm=Vbm, Ab=Ab, Abm=Abm, Ff=Ff, Ffm=Ffm, Fh=Fh, Fhm=Fhm, T=T, n=n))
        prev = phases[-1]

    nlp.bound(phases[0]['Qa'][:, 0], qa0, qa0); nlp.bound(phases[0]['Va'][:, 0], 0.0, 0.0)
    nlp.bound(phases[0]['Qb'][:, 0], qb0, qb0); nlp.bound(phases[0]['Vb'][:, 0], 0.0, 0.0)
    # Payload flies forward and upward to target [1.0, 0, 0.9]
    nlp.bound(phases[1]['Qb'][:3, -1], [0.9, -1e-3, 0.8], [1.2, 1e-3, 1.1])
    nlp.subject_to(lambda qa_, qb_: [(kin_a(qa_, ca.DM.zeros(tr_a.nv))[2] - qb_[:3], 0.0, 0.0)], [phases[0]['Qa'][:, -1:], phases[0]['Qb'][:, -1:]])

    x0 = np.zeros(nlp.nx)
    for d in phases:
        x0[d['Qa']] = qa0[:, None]; x0[d['Qam']] = qa0[:, None]
        x0[d['Qb']] = qb0[:, None]; x0[d['Qbm']] = qb0[:, None]
        x0[d['T']] = 0.4
        x0[d['Ff'][2]] = (mga + (mgb if d['coupled'] else 0.0)) / SL
        x0[d['Ffm'][2]] = (mga + (mgb if d['coupled'] else 0.0)) / SL
    x_sol, meta = run_ipopt_nlp(nlp, x0, tag='coupled_toss', max_iter=300, verbose=verbose)
    return x_sol, meta, phases


if __name__ == '__main__':
    _, meta, _ = solve_coupled_toss(verbose=False)
    print('Solved standalone AnyTO coupled 2-body toss:', meta)
    assert meta['ok'], meta
