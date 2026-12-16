# AnyTO Performance Benchmark

CPU-only micro- and macro-benchmarks of the standalone `anyto` engine: robot loading, symbolic kinematics and dynamics (FK, RNEA, 10-parameter spatial-inertia CRBA), automatic differentiation of the inverse-dynamics NLP block, parametric `v5` C-JIT and vectorized post-solve pipelines, fourth-order $\mathrm{SO}(3)$ Magnus convergence, linear-solver choice, and end-to-end IPOPT solves of the zero-asset examples. Micro-benchmarks were measured on `2026-12-11` (`v0.1.0`) with no GPU in use (`CUDA_VISIBLE_DEVICES=""`).

> Downstream end-to-end TO numbers (489 stunts, 8 robots, 12 workers) live in [`../anyflip/BENCHMARK.md`](../anyflip/BENCHMARK.md). AnyTask timings live in [`../anytask/BENCHMARK.md`](../anytask/BENCHMARK.md).

---

## 1. System & Software Environment

| Component | Specification |
|---|---|
| **OS / Kernel** | Ubuntu 22.04.5 LTS (`Linux 6.8.0-149-generic x86_64`) |
| **CPU** | AMD Ryzen 9 9950X (`16` physical cores / `32` threads, up to `5.75 GHz`) |
| **System RAM** | `60 GiB` DDR5 (`0 B` swap) |
| **GPU** | Not used by any benchmark on this page |
| **Python / Core** | Python `3.13.15`, NumPy `2.5.5`, SciPy `1.18.1` |
| **Symbolic / NLP** | CasADi `3.8.2` (SX graphs, SX VM, `CodeGenerator`), IPOPT `3.14.19`, MUMPS `5.8.2` (default linear solver), SPRAL (probed) |
| **C compiler** | `clang 14.0.0` (`/usr/bin/clang`, picked before `gcc 11.4.0`) |
| **Threads** | `ANYTO_THREADS=8` (CasADi `map(..., 'thread')` for NLP blocks); kernels are timed single-threaded |
| **JIT cache** | Workspace-local `outputs/anyto/cache/` (`_CACHE_VER='v5'`, parametric `NLP.params` auto-JIT default `ANYTO_JIT=1`, reusable `bf_*.so` audit cache `14.2 MiB`); zero files under `~/.cache` |
| **Timing method** | `time.perf_counter`; median of `7` repeats (`3` for the per-sample scalar loop); first-call compile time reported separately |

---

## 2. Robot Loading & Symbolic Model Construction (8 Real Robots, 6–29 DoF)

`Robot(assets/<robot>/robot.json)` parses the MJCF, resolves `"extends"` overlays, applies armature/limit overrides, compresses collision spheres, and symmetrizes inertias. `SX build` constructs the CasADi graphs for FK + RNEA + CRBA; `symbolic()` builds every per-robot NLP function (inverse dynamics with contact wrenches, contact kinematics, impact map, self-collision, integration).

| Robot | Act. DoF | `nq` / `nv` | Mass | Contact pts | Load cold / warm | SX build (FK+RNEA+CRBA) | `symbolic()` build |
|---|---:|---:|---:|---:|---:|---:|---:|
| `beni` | 6 | 13 / 12 | `1.68 kg` | 2 | `1.65` / `1.03 ms` | `8.9 ms` | `8.5 ms` |
| `tron2_sf` | 10 | 17 / 16 | `35.66 kg` | 4 | `5.63` / `1.58 ms` | `14.3 ms` | `15.7 ms` |
| `tron2_wf` | 10 | 17 / 16 | `35.54 kg` | 2 | `2.62` / `1.46 ms` | `13.9 ms` | `11.9 ms` |
| `as2` | 12 | 19 / 18 | `17.64 kg` | 4 | `2.93` / `2.12 ms` | `16.1 ms` | `23.4 ms` |
| `l2` | 12 | 19 / 18 | `22.02 kg` | 4 | `2.53` / `1.95 ms` | `15.8 ms` | `17.3 ms` |
| `as2w` | 16 | 23 / 22 | `26.00 kg` | 4 | `3.24` / `2.35 ms` | `21.0 ms` | `26.6 ms` |
| `l2w` | 16 | 23 / 22 | `28.47 kg` | 4 | `2.88` / `2.11 ms` | `20.5 ms` | `21.2 ms` |
| `g1` | 29 | 36 / 35 | `36.64 kg` | 10 | `4.85` / `3.48 ms` | `39.1 ms` | `52.0 ms` |

Wheeled variants (`l2w`, `as2w`, `tron2_wf`) count each wheel as an actuated joint. Every robot, including the 29-DoF humanoid, is fully loaded and symbolically instantiated in under `0.10 s`.

---

## 3. Kinematics & Dynamics Kernels: SX VM vs `jit_batch` C (250 Samples)

Each kernel is evaluated on a 250-sample batch (one second of a 250 Hz audit trajectory, random joint angles in `±0.3 rad`, random `v`, `a`):

- **Scalar loop** — 250 Python calls into the CasADi SX virtual machine.
- **SX `map(250)`** — one vectorized CasADi call (still interpreted).
- **`jit_batch` C** — `anyto.jit_batch(fun, opt='-O3')`: CasADi C codegen plus a zero-copy `ctypes` loop over contiguous NumPy arrays, disk-cached as `outputs/anyto/cache/bf_<sha>.so`.

C outputs match the SX VM bit for bit on every robot and kernel (max absolute error `0.0`).

| Robot | DoF | Kernel | SX instr. | Scalar loop | SX `map(250)` | `jit_batch` C | Per call | vs scalar | vs `map` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `beni` | 6 | FK | 488 | `1.55 ms` | `0.20 ms` | **`33 µs`** | `0.13 µs` | `46.7×` | `6.1×` |
| `beni` | 6 | RNEA | 1,498 | `3.81 ms` | `0.56 ms` | **`37 µs`** | `0.15 µs` | `103.8×` | `15.4×` |
| `beni` | 6 | CRBA | 968 | `1.66 ms` | `0.31 ms` | **`26 µs`** | `0.10 µs` | `63.4×` | `11.8×` |
| `tron2_wf` | 10 | FK | 916 | `1.69 ms` | `0.33 ms` | **`31 µs`** | `0.12 µs` | `54.3×` | `10.6×` |
| `tron2_wf` | 10 | RNEA | 2,673 | `4.50 ms` | `1.11 ms` | **`77 µs`** | `0.31 µs` | `58.1×` | `14.4×` |
| `tron2_wf` | 10 | CRBA | 2,548 | `2.30 ms` | `0.82 ms` | **`58 µs`** | `0.23 µs` | `39.7×` | `14.2×` |
| `l2` | 12 | FK | 1,219 | `1.83 ms` | `0.44 ms` | **`85 µs`** | `0.34 µs` | `21.4×` | `5.1×` |
| `l2` | 12 | RNEA | 2,416 | `4.07 ms` | `0.96 ms` | **`83 µs`** | `0.33 µs` | `49.0×` | `11.5×` |
| `l2` | 12 | CRBA | 1,699 | `1.95 ms` | `0.61 ms` | **`53 µs`** | `0.21 µs` | `37.0×` | `11.6×` |
| `l2w` | 16 | FK | 1,233 | `1.85 ms` | `0.46 ms` | **`44 µs`** | `0.18 µs` | `41.5×` | `10.4×` |
| `l2w` | 16 | RNEA | 3,113 | `4.59 ms` | `1.17 ms` | **`106 µs`** | `0.43 µs` | `43.1×` | `11.0×` |
| `l2w` | 16 | CRBA | 2,077 | `2.24 ms` | `0.76 ms` | **`69 µs`** | `0.28 µs` | `32.5×` | `11.0×` |
| `g1` | 29 | FK | 2,690 | `2.39 ms` | `0.97 ms` | **`104 µs`** | `0.42 µs` | `23.0×` | `9.3×` |
| `g1` | 29 | RNEA | 6,587 | `7.31 ms` | `3.99 ms` | **`258 µs`** | `1.03 µs` | `28.3×` | `15.5×` |
| `g1` | 29 | CRBA | 7,601 | `5.75 ms` | `4.38 ms` | **`267 µs`** | `1.07 µs` | `21.6×` | `16.4×` |

<details>
<summary>Remaining robots (<code>tron2_sf</code>, <code>as2</code>, <code>as2w</code>)</summary>

| Robot | DoF | Kernel | SX instr. | Scalar loop | SX `map(250)` | `jit_batch` C | Per call | vs scalar | vs `map` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `tron2_sf` | 10 | FK | 1,263 | `1.76 ms` | `0.41 ms` | **`39 µs`** | `0.16 µs` | `45.2×` | `10.4×` |
| `tron2_sf` | 10 | RNEA | 2,672 | `4.33 ms` | `1.07 ms` | **`77 µs`** | `0.31 µs` | `56.5×` | `13.9×` |
| `tron2_sf` | 10 | CRBA | 2,548 | `2.26 ms` | `0.84 ms` | **`59 µs`** | `0.24 µs` | `38.4×` | `14.3×` |
| `as2` | 12 | FK | 1,201 | `1.76 ms` | `0.42 ms` | **`43 µs`** | `0.17 µs` | `41.0×` | `9.8×` |
| `as2` | 12 | RNEA | 2,717 | `4.24 ms` | `1.01 ms` | **`92 µs`** | `0.37 µs` | `46.1×` | `11.0×` |
| `as2` | 12 | CRBA | 1,856 | `2.10 ms` | `0.65 ms` | **`109 µs`** | `0.44 µs` | `19.2×` | `5.9×` |
| `as2w` | 16 | FK | 1,231 | `1.88 ms` | `0.48 ms` | **`44 µs`** | `0.18 µs` | `42.7×` | `10.9×` |
| `as2w` | 16 | RNEA | 3,274 | `4.69 ms` | `1.31 ms` | **`120 µs`** | `0.48 µs` | `39.1×` | `10.9×` |
| `as2w` | 16 | CRBA | 2,125 | `2.14 ms` | `0.70 ms` | **`67 µs`** | `0.27 µs` | `32.0×` | `10.5×` |

</details>

**Takeaways.**
- A full 250 Hz RNEA audit of one second of motion costs `37 µs` (6 DoF) to `258 µs` (29 DoF), i.e. `1.03 µs`/call on the humanoid, while 10-parameter spatial-inertia CRBA cuts G1 mass-matrix ops in half (`15,324 → 7,601` ops) and evaluates in `267 µs` (`1.07 µs`/call).
- The scalar loop is dominated by Python call overhead (`3.8–4.7 ms` from 6 to 16 DoF), so C speedups span `104×` (6 DoF RNEA) to `28×` (29 DoF RNEA). Against vectorized SX `map`, the C kernel is `5–16×` faster across FK, RNEA, and CRBA.
- One-time compile cost of a `-O3 -march=native` kernel is `0.07–0.45 s` (largest: G1 CRBA, `7.6k` instructions), then reused from `outputs/anyto/cache/bf_*.so` (`14.2 MiB`).

### Synthetic Chain Scaling (6 → 58 DoF)

Floating-base serial/branched chains generated by `anyto/bench/run.py` isolate DoF scaling from robot-specific geometry (RNEA, 250 samples):

| DoF | `nq` / `nv` | RNEA build | Scalar loop | `jit_batch` C | Speedup |
|---:|---:|---:|---:|---:|---:|
| 6 | 13 / 12 | `5.7 ms` | `5.07 ms` | **`32 µs`** | `155.9×` |
| 12 | 19 / 18 | `6.6 ms` | `3.95 ms` | **`57 µs`** | `69.1×` |
| 18 | 25 / 24 | `9.2 ms` | `4.25 ms` | **`189 µs`** | `22.5×` |
| 29 | 36 / 35 | `13.9 ms` | `4.77 ms` | **`190 µs`** | `25.1×` |
| 58 | 65 / 64 | `27.3 ms` | `6.48 ms` | **`442 µs`** | `14.7×` |

Symbolic build time grows linearly in DoF (`~0.5 ms`/DoF); compiled evaluation grows slightly super-linearly (`~7.6 µs`/DoF at 58 DoF).

### Vectorized CPU Hot Paths & Fourth-Order $\mathrm{SO}(3)$ Magnus Verification

On top of compiled C RNEA (`28–104×` over scalar SX loops across the 6–29 DoF robots; `15–156×` across synthetic 6–58 DoF chains; `5–16×` vs. CasADi's vectorized SX `map`), replacing per-sample Python loops with batched NumPy Hermite--Simpson--Magnus interpolation (`eval_hermite_batch`, `eval_quad`) and `jit_batch` C kernels yields the following measured CPU speedups:

| CPU hot path | Module | Measured Speedup | Mechanism |
|---|---|---:|---|
| Compiled C RNEA (`jit_batch`) | `anyto/nlp.py` | **`28–104×`** (real), **`15–156×`** (chains) | `-O3 -march=native` C codegen + zero-copy `ctypes` batch loop |
| `sample_coupled_250hz` | `anyto/collocation.py` | **`36.7–45.7×`** | Vectorized `eval_hermite_batch` + `eval_quad` |
| `export` (50/250 Hz packet) | `anyflip/to/solve.py` | **`26.2–28.4×`** | Vectorized 4th-order Magnus batch + `jit_batch` |
| `dense_check` (250 Hz audit) | `anyto/audit.py` | **`9.6×`** | Batched C inverse dynamics + contact-patch wrench |
| Warm `Robot(...)` load | `anyto/robot.py` | **`1.30–3.56×`** (`1.03–3.48 ms`) | In-process cached spec/symbolic reuse |

**Fourth-order body-frame $\mathrm{SO}(3)$ Magnus convergence (`anyto/math.py`).** Verified on a free asymmetric tumbling rigid body ($I = (1, 2, 3.5)$, $\omega_0 = (0.3, 4.0, 0.4)\,\text{rad/s}$, $T = 2\,\text{s}$, DOP853 reference at $\text{rtol} = \text{atol} = 10^{-13}$; verified by `tests/test_invariants.py` invariant `I05`):

| Intervals `N` | 4th-order Magnus $+\frac{s^2}{12}[\omega(0),\omega(s)]$ | Empirical order | Without commutator | Flipped sign |
|---:|---:|---:|---:|---:|
| 8 | `6.24e-3 rad` | — | `1.13e-1 rad` | `2.16e-1 rad` |
| 16 | `4.38e-4 rad` | `3.83` | `2.81e-2 rad` | `5.56e-2 rad` |
| 32 | `2.82e-5 rad` | `3.96` | `7.02e-3 rad` | `1.40e-2 rad` |
| 64 | `1.78e-6 rad` | `3.99` | `1.75e-3 rad` | `3.51e-3 rad` |
| 128 | **`1.11e-7 rad`** | **`4.00`** ($O(h^4)$) | `4.38e-4 rad` ($O(h^2)$) | `8.77e-4 rad` ($O(h^2)$) |

Local single-step error over $h \in \{0.2, 0.1, 0.05, 0.025\}\,\text{s}$ drops from `4.13e-5` to `1.47e-9 rad` (empirical local order `4.90 → 4.95`, $O(h^5)$).

**Unified declarative compiler (`anyto/unified/`).** All 504 tasks across AnyFlip (489) and AnyTask (15) compile through `compile_motion(MotionSpec)` with one universal Froude-nondimensionalized `DimensionlessCostCfg()` ($L_c = h_{\text{ref}}$, $T_c = \sqrt{h_{\text{ref}}/g}$, $V_c = \sqrt{g h_{\text{ref}}}$, $\Omega_c = \sqrt{g/h_{\text{ref}}}$, $P_c = m V_c$, $F_c = m g$), wheel and rounded-hand contact-patch rolling moments (`p_hub - r_w e_z`), four interior envelope nodes `INT_NODES = (1/6, 2/6, 4/6, 5/6)`, 2-point Gauss--Legendre `RING_NODES` contact-velocity damping, and `n_custom_constraints = 0`.

---

## 4. Automatic Differentiation of the NLP Dynamics Block

Every collocation node of an `anyto` NLP contains the inverse-dynamics residual `inv_dyn(q, v, a, f) = RNEA(q, v, a) − Σ Jᵀ f` (from `Robot.symbolic()`). `NLP.solver()` differentiates each unique block once (SX deduplication), producing the constraint Jacobian `∇` and the Lagrangian Hessian `∇² (λᵀ r)`:

| Robot | DoF | Block inputs `n_x` | Residuals | `inv_dyn` instr. | ∇ nnz | ∇ instr. | ∇ build | ∇² nnz (full) | ∇² instr. | ∇² build |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `beni` | 6 | 43 | 12 | 1,907 | 409 | 14,955 | `6 ms` | 688 | 35,952 | `15 ms` |
| `tron2_wf` | 10 | 55 | 16 | 3,482 | 665 | 37,564 | `13 ms` | 1,216 | 88,049 | `30 ms` |
| `tron2_sf` | 10 | 61 | 16 | 3,871 | 727 | 39,980 | `15 ms` | 1,372 | 98,696 | `37 ms` |
| `l2` | 12 | 67 | 18 | 3,348 | 729 | 29,729 | `13 ms` | 1,348 | 66,994 | `31 ms` |
| `as2` | 12 | 67 | 18 | 3,649 | 729 | 31,435 | `14 ms` | 1,348 | 70,194 | `32 ms` |
| `l2w` | 16 | 79 | 22 | 4,060 | 913 | 38,926 | `17 ms` | 1,696 | 84,941 | `41 ms` |
| `as2w` | 16 | 79 | 22 | 4,221 | 913 | 39,512 | `18 ms` | 1,696 | 85,926 | `45 ms` |
| `g1` | 29 | 136 | 35 | 9,845 | 2,279 | 129,566 | `61 ms` | 4,372 | 329,774 | `144 ms` |

Exact second-order derivatives of the 29-DoF humanoid block are built in `0.21 s` and stay sparse (`4,372` of `18,496` Hessian entries, `23.6%`). Because each parametric block is differentiated once and then `map`-ed over all `N` nodes, derivative construction cost is independent of horizon length and reused across tasks sharing the archetype.

---

## 5. End-to-End NLP Solves, Parametric C-JIT v5 Ablation & Linear Solver

Zero-asset examples in `anyto/examples/` (fresh process, `ANYTO_THREADS=8`, `_CACHE_VER='v5'`). `wall` includes NLP setup.

| Example | Bodies / contacts | Mode | Setup | Wall | IPOPT iters | Status |
|---|---|---|---:|---:|---:|---|
| `minimal_pendulum` (`N=24`) | 1 link, no contact | SX VM (`ANYTO_JIT=0`) | — | **`0.016 s`** | 37 | `Solve_Succeeded` |
| | | C-JIT, cold (`ANYTO_JIT=1`, `JIT_MIN_OPS=1`) | — | `0.085 s` | 37 | `Solve_Succeeded` |
| `minimal_hopper` | 2-DoF monoped, multi-phase contact | SX VM (`ANYTO_JIT=0`) | `0.040 s` | `0.425 s` | 94 | `Solve_Succeeded` |
| | | C-JIT `-O0`, cold compile | `0.229 s` | `0.484 s` | 94 | `Solve_Succeeded` |
| | | C-JIT `v5` `-O2`, disk-cached `.so` | **`0.012 s`** (`3.3×`) | **`0.233 s`** (`1.8×`) | 94 | `Solve_Succeeded` |
| `minimal_coupled_toss` | 2 coupled bodies, Newton's 3rd law | SX VM (`ANYTO_JIT=0`) | `0.043 s` | `0.687 s` | 78 | `Solve_Succeeded` |
| | | C-JIT `v5` `-O2`, disk-cached `.so` | **`0.016 s`** (`2.7×`) | **`0.492 s`** (`1.4×`) | 78 | `Solve_Succeeded` |

**Linear solver (hopper, identical 94 iterations):** MUMPS `5.8.2` completes in `0.95 s` wall (`0.96 s` total) vs. SPRAL `1.95 s` wall (`1.96 s` total, **`2.0×` faster**). HSL `ma57`/`ma97` and Pardiso are probed but not installed on this host. MUMPS remains the default (`ANYTO_LINEAR_SOLVER` overrides).

**Grid / torque conditioning (pendulum swing-up):**

| `N` | `tau_max` | Iters | Wall | Objective |
|---:|---:|---:|---:|---:|
| 16 | `3.5` | 22 | `0.008 s` | `4.8278` |
| 24 | `3.5` | 37 | `0.011 s` | `3.9718` |
| 36 | `3.5` | 37 | `0.013 s` | `3.9770` |
| 24 | `5.0` | 17 | `0.006 s` | `0.0393` |

Refining the grid from 24 to 36 nodes leaves iterations unchanged, and a looser torque bound turns the swing-up into a near-trivial problem (`17` iterations): convergence is set by problem conditioning, not horizon length.

**Full robots.** For full-robot NLPs (thousands of variables, 6–29 DoF), see the 489-task parametric `v5` + adaptive interior sweep in [`../anyflip/BENCHMARK.md`](../anyflip/BENCHMARK.md) (`489 / 489` = `100.0%` `Solve_Succeeded` in `8.90 CPU-h` / `64.7 min` wall on 12 workers, `2.12×` faster CPU and `2.40×` faster wall than the non-parametric / non-adaptive baseline, with `468 / 489` = `95.7%` strict quality gate).

---

## 6. Parametric C-JIT (`v5`) vs SX VM Policy

Two independent JIT paths exist in `anyto/nlp.py`, and both now default to **on** (`ANYTO_JIT=1`, `_CACHE_VER='v5'`):

| Path | What is compiled | Default | Controlled by |
|---|---|---|---|
| **NLP blocks** (`NLP.solver`) | Parametric `f + jv + hv` (value, Jacobian nonzeros, upper-triangular Lagrangian Hessian, runtime `NLP.params`) per unique archetype → `blk_<sha>.so` + `.meta.npz` | **On** (`-march=native`, size-tiered `-O2/-O1/-O0` for `8k–2.2M` ops, direct `nlp_grad` injection) | `ANYTO_JIT=0` to opt out to SX VM + threaded `map` |
| **Batch kernels** (`jit_batch`) | One SX function + `ctypes` batch loop → `bf_<sha>.so` (`-O3 -march=native`) | **On** (used by 250 Hz audits and adaptive interior audits) | Disabled only if `ANYTO_JIT=0` is set explicitly |

**Why parametric `NLP.params` unlocked default auto-JIT.** When task-specific numeric constants (grid weights, friction `μ`, target poses, phase weights, spin axes) are baked directly into SX expressions, cross-task cache reuse across sweeps breaks down. Separating runtime constants into `NLP.params` collapses all 489 AnyFlip stunts onto a compact set of reusable archetypes (`blk_*.so`) so both standalone solves (`1.4–1.8×` faster total wall, `2.7–3.3×` faster setup) and full multi-robot sweeps (`2.12×` faster total CPU / `2.40×` faster wall alongside adaptive interior collocation) benefit out of the box.

**Cache location & hygiene.**
- All `.so`, `.meta.npz` and generated `.c` files go to `outputs/anyto/cache/` inside the workspace (override with `ANYTO_JIT_DIR`). Nothing is written to `~/.cache`.
- Keys are `sha256(_CACHE_VER : compiler : opt-level : serialized parametric SX graph)`, so stale artifacts are never reused after an engine change. Writes are atomic (`*.tmp` + `os.replace`) and safe under concurrent workers.
- Other knobs: `ANYTO_JIT_OPT` (`auto` picks `-O2`/`-O1`/`-O0` by graph size with `-march=native`), `ANYTO_JIT_MIN_OPS` (`8000`, smaller blocks stay in the VM), `ANYTO_JIT_MAX_OPS` (`2,200,000`), `ANYTO_THREADS` (default `min(8, cpu_count)`; also caps parallel compile jobs), `ANYTO_LINEAR_SOLVER`.

---

## 7. Reproduce

```bash
# Use only the CPU and a workspace-local cache
export CUDA_VISIBLE_DEVICES="" ANYTO_THREADS=8 ANYTO_JIT_DIR=outputs/anyto/cache

# Sections 3 (synthetic chains) and 5: C-JIT ablation, solver probe, DoF scaling, conditioning
scripts/anyto.sh bench          # -> outputs/anyto/bench/{anyto_bench,cjit_ablation,solver_ablation,dof_scaling,conditioning_abl}.json

# Zero-asset examples on their own
scripts/anyto.sh demo

# Sections 2-4: real-robot load / FK / RNEA / CRBA / AD scaling
PYTHONPATH=. .venv/bin/python -m anyto.bench.robot_scaling . outputs/anyto/bench/robot_scaling.json

# External dynamics & AD verification vs. Pinocchio 4.1.0 (C++ and Pinocchio-SX-C)
PYTHONPATH=. .venv/bin/python anyto/bench/baseline_pinocchio.py all
```

Absolute timings vary by a few percent between runs and depend on CPU frequency scaling. Speedup ratios and instruction/nonzero counts are stable.
