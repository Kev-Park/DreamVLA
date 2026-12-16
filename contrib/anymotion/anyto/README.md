# AnyTO

**A standalone, formally verified $\mathbb{R}^3 \times \mathrm{SO}(3)$ multi-body, multi-contact trajectory optimization engine and unified declarative compiler in pure Python + CasADi.**

Part of [AnyMotion](../README.md) · [Benchmarks](BENCHMARK.md) · [Paper](../paper/main.tex) · [Live demo](https://fan-ziqi.github.io/anymotion/#anyto)

AnyTO is the base layer of AnyMotion (`anyto <- {anyflip, anytask}`). It contains zero robot-, task-, or ML-specific code: robots enter via `assets/<robot>/robot.json` (MJCF + limits + contacts), and all 504 downstream tasks (489 AnyFlip + 15 AnyTask) compile through one declarative IR (`anyto.unified`). It never imports `anyflip`, `anytask`, `torch`, or `mjlab`, and MuJoCo is imported lazily only for audits and rendering.

## Features

| Area | What AnyTO provides |
|---|---|
| **Unified Compiler** | `anyto.unified`: typed `MotionSpec` IR (`BodySpec`, `PhaseSpec` with phase-interpolated `q_nom_override`, 5 `ContactSpec` kinds with `roll_box`-scoped wheel braking, `ClearanceSpec` with `at='all'`, 14 goal primitives including DoF-normalized `PostureHint`, pure-axis `SpinGoal`, and selective-axis `RefTrackGoal`), frozen gentle Froude-nondimensionalized `DimensionlessCostCfg()` (including interior base-residual penalty `w_res_int`), automatic impact-impulse inference, exact sagittal mirror subspace projection (`1.77–1.97×` fewer variables), `n_custom_constraints = 0` across all 504 tasks |
| **Dynamics & Lie Math** | Symbolic Featherstone RNEA, 10-param spatial-inertia CRBA (`7,601` ops on G1), FK, LWA Jacobians, $O(N)$ single-pass `joint_momentum_fn`, base-pose-invariant local-FK `selfcol_fn` on CasADi SX; fourth-order body-frame $\mathrm{SO}(3)$ Magnus integration ($O(h^4)$ global, $O(h^5)$ local); exact wheel and rounded-hand contact-patch rolling moment (`p_hub - r_w e_z`); recursive SHA-256 MJCF sphere-cache fingerprinting & sagittal inertia symmetrization |
| **Transcription** | Multi-phase and coupled multi-body Hermite--Simpson collocation, 4-node interior envelopes `INT_NODES = (1/6, 2/6, 4/6, 5/6)` with Froude-scaled `R_int` bounds, coarse-only airborne Newtonian `ballistic_cost`, single-body `<= 4`-phase adaptive interior enforcement (strict `ClearanceSpec.at` honoring + component-sparse `> 5 mm` inter-knot clearance tunneling promoted at exact Hermite quarter-knots `fq ∈ {0.25, 0.75}` with Froude-degree-0 elastic-L1/L2 slacks `3000/60000` initialized feasible via `eval_hermite_batch`, `>=25%` full-grid promotion under `two_stage=True`, violation-adaptive Stage-2/3 warm barriers vs. fresh duals when violation `>0.35`, full IPOPT iterative refinement, and wide-barrier `mu_init=1.0` cold-start recovery), 2-point Gauss--Legendre `RING_NODES` contact-velocity damping, inscribed 3D friction pyramids, unilateral tethers, Newton's-third-law coupling |
| **Geometry** | Provably conservative smooth box / capsule / cylinder SDFs (`0 <= d_exact - d_eps <= sqrt(eps)`), shifted KS soft-min, reachability-pruned local-FK sphere-chain self-collision, gimbal-collapsed `_body_tree_hops` (`min_link_len = 0.045 m`) non-adjacent `tree_collision_pairs`, Stage-1.5 `mj_geomDistance` witness-point refiner (`refine.py`) |
| **NLP & Audit** | Parametric block-deduplicated CasADi AD (`NLP.params`, merged Simpson stage costs, `v5` auto-JIT default with `-march=native` and `ANYTO_JIT=0` SX VM opt-out), vectorized `eval_hermite_batch` + `jit_batch` C kernels for 250 Hz physics, kinematic-tree/visual/contact/provenance audits (`audit.py`) |

## Modules

| File | Role |
|---|---|
| `unified/spec.py` | Typed declarative IR (`MotionSpec`, `BodySpec`, `PhaseSpec`, `ContactSpec`, `ClearanceSpec`, goals, Froude `DimensionlessCostCfg`) |
| `unified/compiler.py` | `compile_motion`, `solve_motion`, `unpack_motion`: mirror subspace, automatic impacts, contact-patch wrenches, block assembly |
| `dynamics.py` | `RigidBodyTree`: MJCF parsing, SX FK / Jacobians / RNEA / CRBA, numeric FK and CoM, Lie integration |
| `robot.py` | `Robot`, `load_robot_spec`: JSON spec with recursive `"extends"`, limits, PD gains, end effectors, stances, collision, `symbolic()` |
| `nlp.py` | `NLP`, `jit_fn`, `jit_batch`: parametric block compiler (`NLP.params`), derivative cache (`_CACHE_VER='v5'`), `-march=native` C codegen (`blk_*.so` & `bf_*.so`) in `outputs/anyto/cache/` |
| `collocation.py` | Phase allocation, Hermite--Simpson defects, IPOPT runner, vectorized `sample_coupled_250hz` |
| `math.py` | Fourth-order Magnus `poly` & `eval_hermite_batch`, `eval_quad`, quaternion helpers, conservative SDFs, friction cones, Huber jerk |
| `audit.py`, `refine.py`, `ik.py`, `viz.py` | Vectorized 250 Hz `dense_check`, packet export, kinematic-tree/visual/contact/provenance audits, Stage-1.5 `mj_geomDistance` witness-point refiner (inspired by [`roto`](https://github.com/qiayuanl/roto)), pose IK, MuJoCo XML and studio media helpers |
| `examples/` | Zero-asset `minimal_pendulum`, `minimal_hopper` (2-DoF monoped jump), `minimal_coupled_toss` (two bodies, Newton's 3rd law) |
| `bench/run.py` | C-JIT ablation, linear-solver probe, synthetic 6–58 DoF scaling, conditioning study |

## Usage

```bash
scripts/anyto.sh demo     # run the three zero-asset examples
scripts/anyto.sh bench    # CPU benchmark suite -> outputs/anyto/bench/
scripts/anyto.sh test     # SymPy invariant proofs
```

```python
from anyto import Robot, jit_batch
import casadi as ca, numpy as np

robot = Robot('assets/g1/robot.json')                  # 29-DoF humanoid, ~3.5 ms warm
t = robot.tree
q, v, a = (ca.SX.sym(n, k) for n, k in (('q', t.nq), ('v', t.nv), ('a', t.nv)))
rnea = jit_batch(ca.Function('rnea', [q, v, a], [t.sx_rnea(q, v, a)]))
Q = np.tile(t.neutral(), (250, 1)); V = A = np.zeros((250, t.nv))
tau = rnea(Q, V, A)                                     # (250, 35) generalized forces, ~0.26 ms
```

## Benchmarks

Full tables, 4th-order Magnus convergence verification, and reproduction steps: **[`BENCHMARK.md`](BENCHMARK.md)** (AMD Ryzen 9 9950X, CPU only).

| Measurement | Result |
|---|---|
| Robot load (`Robot(...)`, warm), 6 → 29 DoF | `1.0 ms` → `3.5 ms` (`1.7` → `5.6 ms` cold) |
| 250-sample RNEA / 10-param CRBA, `jit_batch` C vs SX scalar loop | RNEA `37 µs` (6 DoF, `104×`) → `258 µs` (`1.03 µs`/call, 29 DoF, `28×`); CRBA `26 µs` → `267 µs` (`1.07 µs`/call, `7,601` ops); synthetic chains up to `156×` |
| Vectorized CPU post-solve hot paths | `sample_coupled_250hz` `36.7–45.7×`, `export` `26.2–28.4×`, `dense_check` `9.6×` |
| Inverse-dynamics block Jacobian + Hessian build (G1, 29 DoF) | `0.21 s` (`61 ms` Jac + `144 ms` Hess), Hessian `23.6%` dense (`4,372` nnz) |
| `minimal_hopper` / `minimal_coupled_toss` end-to-end IPOPT solve | Hopper: `0.23 s` warm `v5` JIT vs `0.42 s` VM (`3.3×` faster setup, 94 iters; MUMPS `2.0×` faster than SPRAL); Coupled toss: `0.49 s` JIT vs `0.69 s` VM (78 iters) |

**JIT policy.** Because `NLP.params` separates numeric constants from symbolic block archetypes, both NLP-block C-JIT (`blk_<sha>.so`, size-tiered `-O2/-O1/-O0` with `-march=native` for blocks in `8k–2.2M` ops) and batched audit kernels (`bf_<sha>.so`, `-O3 -march=native`) default to **on** (`ANYTO_JIT=1`, `_CACHE_VER='v5'`). Set `ANYTO_JIT=0` to opt out cleanly to CasADi's multi-threaded SX VM with zero compiled `.so` files. All compiled artifacts live in `outputs/anyto/cache/` (override with `ANYTO_JIT_DIR`).

**References.** AnyTO builds on [CasADi](https://github.com/casadi/casadi), [IPOPT](https://github.com/coin-or/Ipopt), and [MuJoCo](https://github.com/google-deepmind/mujoco), benchmarks against [Pinocchio](https://github.com/stack-of-tasks/pinocchio), and draws inspiration from [`roto`](https://github.com/qiayuanl/roto) for Stage-1.5 `mj_geomDistance` witness-point refinement (`refine.py`) and generic geometry/visual/contact/provenance audits (`audit.py`).
