"""External-method baseline: AnyTO rigid-body dynamics vs Pinocchio (C++, \\cite{pinocchio}).

Compares, on the 8 AnyTO robots (same MJCF file, same armature), CPU only, single thread:

* accuracy   -- RNEA torques and CRBA mass matrices of AnyTO vs Pinocchio on 250 random states
                (random base pose, joints uniform within limits, v, a ~ N(0, 1));
* timing     -- 250-sample batches, median of 7 repeats (3 for per-sample Python/SX-VM loops):
                AnyTO SX VM / SX map(250) / jit_batch -O3 C kernels  vs  Pinocchio native C++
                (header-only, clang++ -O3 -march=native, same flags as jit_batch) and the Python bindings,
                incl. computeRNEADerivatives / aba / computeABADerivatives;
* symbolic   -- Pinocchio's own templated RNEA/CRBA instantiated on casadi::SX (``pinocchio/autodiff/casadi.hpp``;
                the PyPI wheel ships no ``pinocchio.casadi`` module, so it is compiled from the wheel's headers
                against the casadi wheel's libcasadi) and saved as a CasADi function, then compared with AnyTO's
                symbolic RNEA block in the same process: graph size (n_instructions), build time, Jacobian and
                Lagrangian-Hessian (lam^T tau) size and SX-VM / C-kernel evaluation time.

Conventions (handled explicitly, see ``_to_pin`` / ``_wrap_pin_sx``): both use q = [p_world, quat_xyzw, joints];
AnyTO's v = [v_lin_world, omega_body, qd] whereas Pinocchio's free-flyer v is body-frame (local) spatial velocity,
so v_pin = T v_any with T = blockdiag(R^T, I, I), a_pin = T a_any - [omega x R^T v_lin; 0; 0],
tau_any = T^T tau_pin and M_any = T^T M_pin T. Joints are matched by name. AnyTO is loaded with
``symmetrize=False`` (raw MJCF inertias; the TO pipeline additionally L/R-symmetrizes inertias, reported as
``sym_delta``), Pinocchio gets AnyTO's robot.json armature written into ``model.armature``.

The project venv is not modified: the Pinocchio stage runs in an isolated uv environment.

Run everything (from the repo root)::

    OMP_NUM_THREADS=1 PYTHONPATH=. .venv/bin/python anyto/bench/baseline_pinocchio.py all

which executes four stages (each can be run alone):

    PYTHONPATH=. .venv/bin/python anyto/bench/baseline_pinocchio.py dump      # samples + AnyTO outputs (.npz)
    uv run --no-project --with pin==4.1.0 --with numpy --with casadi==3.8.2 \\
        python anyto/bench/baseline_pinocchio.py pin                          # Pinocchio accuracy/timing/SX export
    PYTHONPATH=. .venv/bin/python anyto/bench/baseline_pinocchio.py sym       # AnyTO vs Pinocchio-SX symbolic + AnyTO timing
    PYTHONPATH=. .venv/bin/python anyto/bench/baseline_pinocchio.py report    # results.json + LaTeX table

Outputs: ``outputs/baselines/pinocchio/{results.json, data/, build/}`` and
``paper/figures/tab_baseline_pinocchio.tex``.
"""
import argparse, hashlib, json, os, platform, shutil, statistics, subprocess, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs' / 'baselines' / 'pinocchio'
DATA, BUILD = OUT / 'data', OUT / 'build'
TEX = ROOT / 'paper' / 'figures' / 'tab_baseline_pinocchio.tex'
ROBOTS = ('l2w', 'l2', 'as2w', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1')
N, REPS, REPS_LOOP, REPS_MIN, SEED = 250, 7, 3, 31, 20261210
_LAST_MIN = float('nan')
PIN_VER, CASADI_VER = '4.1.0', '3.8.2'
PIN_UV = ['uv', 'run', '--no-project', '--with', f'pin=={PIN_VER}', '--with', 'numpy', '--with', f'casadi=={CASADI_VER}', 'python']
CXX_FLAGS = ['-std=c++17', '-O3', '-march=native', '-DNDEBUG', '-DBOOST_MPL_LIMIT_LIST_SIZE=30', '-DBOOST_MPL_LIMIT_VECTOR_SIZE=30',
             '-DBOOST_MPL_CFG_NO_PREPROCESSED_HEADERS', '-DBOOST_FUSION_INVOKE_MAX_ARITY=12', '-w']


def _single_thread_env():
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[k] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''


def _median_time(fn, reps=REPS) -> float:
    """Median of `reps` timed calls (after one warm-up); also stores the min over max(reps, REPS_MIN) calls in _LAST_MIN."""
    global _LAST_MIN
    fn()  # warm-up
    ts = []
    for _ in range(max(reps, REPS_MIN) if reps == REPS else reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    _LAST_MIN = float(min(ts))
    return float(statistics.median(ts[:reps]))


def _timed(d, key, fn, reps=REPS):
    d[key] = _median_time(fn, reps)
    d[key[:-2] + '_min_s'] = _LAST_MIN


def _quat_to_mat(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _err(ref, val) -> dict:
    """Max abs error and max per-sample relative error ||d||_inf / max(||ref||_inf, 1e-12)."""
    d = np.abs(np.asarray(val) - np.asarray(ref)).reshape(len(ref), -1)
    s = np.abs(np.asarray(ref)).reshape(len(ref), -1).max(axis=1)
    return dict(max_abs=float(d.max()), max_rel=float((d.max(axis=1) / np.maximum(s, 1e-12)).max()), ref_max=float(s.max()))


# ----------------------------------------------------------------------------------------------------------------
# Stage 1 (project venv): random samples and AnyTO reference outputs
# ----------------------------------------------------------------------------------------------------------------
def _anyto_robot(r, symmetrize=False):
    from anyto import Robot
    return Robot(ROOT / 'assets' / r / 'robot.json', symmetrize=symmetrize)


def cmd_dump(robots):
    import casadi as ca
    DATA.mkdir(parents=True, exist_ok=True)
    for ri, r in enumerate(robots):
        rob = _anyto_robot(r)
        sym_delta = float(getattr(_anyto_robot(r, True), 'sym_delta', 0.0))
        t = rob.tree
        rng = np.random.default_rng(SEED + ri)
        Q = np.zeros((N, t.nq))
        Q[:, :3] = rng.normal(0.0, 0.5, (N, 3))
        qu = rng.normal(size=(N, 4))
        Q[:, 3:7] = qu / np.linalg.norm(qu, axis=1, keepdims=True)
        Q[:, 7:] = rng.uniform(-1.0, 1.0, (N, t.nq - 7))
        lo, hi = np.clip(rob.qlo, -np.pi, np.pi), np.clip(rob.qhi, -np.pi, np.pi)
        Q[:, rob.iq] = rng.uniform(lo, hi, (N, rob.nj))
        V, A, LAM = rng.normal(size=(N, t.nv)), rng.normal(size=(N, t.nv)), rng.normal(size=(N, t.nv))
        q, v, a = ca.SX.sym('q', t.nq), ca.SX.sym('v', t.nv), ca.SX.sym('a', t.nv)
        f_rnea = ca.Function('rnea', [q, v, a], [t.sx_rnea(q, v, a)])
        f_crba = ca.Function('crba', [q], [t.sx_crba(q)])
        TAU = np.asarray(f_rnea.map(N)(Q.T, V.T, A.T)).T
        M = np.asarray(f_crba.map(N)(Q.T)).T.reshape(N, t.nv, t.nv)  # column-major blocks -> M is symmetric
        names = [js.name for js in t.joints[1:]]
        np.savez(DATA / f'{r}_anyto.npz', Q=Q, V=V, A=A, LAM=LAM, TAU=TAU, M=M, names=np.array(names),
                 idx_q=np.array([js.idx_q for js in t.joints[1:]]), idx_v=np.array([js.idx_v for js in t.joints[1:]]),
                 armature=t.armature, mjcf=str(rob.mjcf_path), nj=rob.nj, mass=t.mass, sym_delta=sym_delta)
        print(f'[dump] {r}: nq={t.nq} nv={t.nv} act={rob.nj} mass={t.mass:.3f} kg sym_delta={sym_delta:.2e} m', flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Stage 2 (isolated uv env with `pin`): Pinocchio accuracy, timing (Python + native C++), SX export
# ----------------------------------------------------------------------------------------------------------------
CPP_SRC = r'''
#ifdef PIN_SX
#include <pinocchio/autodiff/casadi.hpp>
#endif
#include <pinocchio/multibody.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/aba.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#include <pinocchio/algorithm/aba-derivatives.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using namespace pinocchio;

// Model dump written by baseline_pinocchio.py (exact copy of pinocchio.buildModelFromMJCF + armature).
static Model load_model(const char* path) {
  std::ifstream f(path);
  int nj; f >> nj;
  Model m; Eigen::Vector3d g; f >> g[0] >> g[1] >> g[2]; m.gravity.linear(g);
  for (int i = 1; i < nj; ++i) {
    std::string name, type; int parent; f >> name >> type >> parent;
    Eigen::Vector3d ax, p, c; Eigen::Matrix3d R, I; double mass;
    f >> ax[0] >> ax[1] >> ax[2];
    for (int r = 0; r < 3; ++r) for (int k = 0; k < 3; ++k) f >> R(r, k);
    f >> p[0] >> p[1] >> p[2] >> mass >> c[0] >> c[1] >> c[2];
    for (int r = 0; r < 3; ++r) for (int k = 0; k < 3; ++k) f >> I(r, k);
    SE3 M(R, p); JointIndex jid;
    if (type == "FF") jid = m.addJoint(parent, JointModelFreeFlyer(), M, name);
    else if (type == "RX") jid = m.addJoint(parent, JointModelRX(), M, name);
    else if (type == "RY") jid = m.addJoint(parent, JointModelRY(), M, name);
    else if (type == "RZ") jid = m.addJoint(parent, JointModelRZ(), M, name);
    else if (type == "RU") jid = m.addJoint(parent, JointModelRevoluteUnaligned(ax), M, name);
    else { std::cerr << "unknown joint type " << type << std::endl; std::exit(2); }
    m.appendBodyToJoint(jid, Inertia(mass, c, I), SE3::Identity());
  }
  for (int i = 0; i < m.nv; ++i) f >> m.armature[i];
  return m;
}

#ifndef PIN_SX
static std::vector<double> read_bin(const std::string& path, size_t n) {
  std::vector<double> x(n); FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp || std::fread(x.data(), sizeof(double), n, fp) != n) { std::cerr << "read fail " << path << std::endl; std::exit(3); }
  std::fclose(fp); return x;
}
static std::vector<std::pair<std::string, double>> g_out;
// median of `reps` batches (after one warm-up) -> name, and min over max(reps, 31) batches -> name_min
template <class F> static double med(const char* name, F&& fn, int reps) {
  fn(); std::vector<double> ts;
  for (int r = 0; r < std::max(reps, 31); ++r) {
    auto t0 = std::chrono::steady_clock::now(); fn();
    ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  std::vector<double> head(ts.begin(), ts.begin() + reps); std::sort(head.begin(), head.end());
  const double m = head[head.size() / 2];
  g_out.push_back({std::string(name) + "_batch_s", m});
  g_out.push_back({std::string(name) + "_batch_min_s", *std::min_element(ts.begin(), ts.end())});
  return m;
}
int main(int argc, char** argv) {
  // pin_bench model.txt prefix N reps
  Model model = load_model(argv[1]); Data data(model);
  const std::string pre = argv[2]; const int N = std::atoi(argv[3]), reps = std::atoi(argv[4]);
  const int nq = model.nq, nv = model.nv;
  auto Q = read_bin(pre + "_Q.bin", size_t(N) * nq), V = read_bin(pre + "_V.bin", size_t(N) * nv), A = read_bin(pre + "_A.bin", size_t(N) * nv);
  std::vector<Eigen::VectorXd> q(N), v(N), a(N), tau(N);
  for (int k = 0; k < N; ++k) {
    q[k] = Eigen::Map<Eigen::VectorXd>(&Q[size_t(k) * nq], nq); v[k] = Eigen::Map<Eigen::VectorXd>(&V[size_t(k) * nv], nv);
    a[k] = Eigen::Map<Eigen::VectorXd>(&A[size_t(k) * nv], nv);
  }
  // correctness dump: tau, symmetrized M
  std::vector<double> T(size_t(N) * nv), MM(size_t(N) * nv * nv);
  for (int k = 0; k < N; ++k) {
    tau[k] = rnea(model, data, q[k], v[k], a[k]);
    for (int i = 0; i < nv; ++i) T[size_t(k) * nv + i] = tau[k][i];
    crba(model, data, q[k]); data.M.triangularView<Eigen::StrictlyLower>() = data.M.transpose().triangularView<Eigen::StrictlyLower>();
    for (int i = 0; i < nv; ++i) for (int j = 0; j < nv; ++j) MM[(size_t(k) * nv + i) * nv + j] = data.M(i, j);
  }
  { FILE* fp = std::fopen((pre + "_cpp_tau.bin").c_str(), "wb"); std::fwrite(T.data(), sizeof(double), T.size(), fp); std::fclose(fp); }
  { FILE* fp = std::fopen((pre + "_cpp_M.bin").c_str(), "wb"); std::fwrite(MM.data(), sizeof(double), MM.size(), fp); std::fclose(fp); }
  double chk = 0.0;
  med("rnea", [&] { for (int k = 0; k < N; ++k) { rnea(model, data, q[k], v[k], a[k]); chk += data.tau[0]; } }, reps);
  med("crba_local", [&] { for (int k = 0; k < N; ++k) { crba(model, data, q[k], Convention::LOCAL); chk += data.M(0, 0); } }, reps);
  med("crba_world", [&] { for (int k = 0; k < N; ++k) { crba(model, data, q[k], Convention::WORLD); chk += data.M(0, 0); } }, reps);
  med("rnea_derivs", [&] { for (int k = 0; k < N; ++k) { computeRNEADerivatives(model, data, q[k], v[k], a[k]); chk += data.dtau_dq(0, 0); } }, reps);
  med("aba", [&] { for (int k = 0; k < N; ++k) { aba(model, data, q[k], v[k], tau[k], Convention::WORLD); chk += data.ddq[0]; } }, reps);
  med("aba_derivs", [&] { for (int k = 0; k < N; ++k) { computeABADerivatives(model, data, q[k], v[k], tau[k]); chk += data.ddq_dq(0, 0); } }, reps);
  std::printf("{");
  for (auto& kv : g_out) std::printf("\"%s\": %.9e, ", kv.first.c_str(), kv.second);
  std::printf("\"checksum\": %.6e}\n", chk);
  return 0;
}
#else
int main(int argc, char** argv) {
  // pin_sx model.txt prefix : Pinocchio's own templated RNEA/CRBA on ::casadi::SX, saved as CasADi functions
  typedef ::casadi::SX AD; typedef ModelTpl<AD> ADModel; typedef DataTpl<AD> ADData;
  Model model = load_model(argv[1]); const std::string pre = argv[2];
  const int nq = model.nq, nv = model.nv;
  auto t0 = std::chrono::steady_clock::now();
  ADModel adm = model.cast<AD>(); ADData add(adm);
  ::casadi::SX cq = ::casadi::SX::sym("q", nq), cv = ::casadi::SX::sym("v", nv), ca_ = ::casadi::SX::sym("a", nv);
  typename ADModel::ConfigVectorType q(nq); typename ADModel::TangentVectorType v(nv), a(nv);
  for (int i = 0; i < nq; ++i) q[i] = cq(i);
  for (int i = 0; i < nv; ++i) { v[i] = cv(i); a[i] = ca_(i); }
  rnea(adm, add, q, v, a);
  ::casadi::SX tau = ::casadi::SX::zeros(nv, 1);
  for (int i = 0; i < nv; ++i) tau(i) = add.tau[i];
  ::casadi::Function f_rnea("pin_rnea", {cq, cv, ca_}, {tau});
  const double t_rnea = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  t0 = std::chrono::steady_clock::now();
  crba(adm, add, q);
  ::casadi::SX M = ::casadi::SX::zeros(nv, nv);
  for (int i = 0; i < nv; ++i) for (int j = i; j < nv; ++j) { M(i, j) = add.M(i, j); M(j, i) = add.M(i, j); }
  ::casadi::Function f_crba("pin_crba", {cq}, {M});
  const double t_crba = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  f_rnea.save(pre + "_pin_rnea.casadi"); f_crba.save(pre + "_pin_crba.casadi");
  std::printf("{\"sx_build_rnea_s\": %.6e, \"sx_build_crba_s\": %.6e, \"rnea_n_instructions\": %lld, \"crba_n_instructions\": %lld}\n",
              t_rnea, t_crba, (long long)f_rnea.n_instructions(), (long long)f_crba.n_instructions());
  return 0;
}
#endif
'''

_PIN_TYPES = {'JointModelFreeFlyer': 'FF', 'JointModelRX': 'RX', 'JointModelRY': 'RY', 'JointModelRZ': 'RZ',
              'JointModelRevoluteUnaligned': 'RU'}


def _compile_cpp():
    import casadi, pinocchio
    pre_inc = next(p for p in Path(pinocchio.__file__).resolve().parents if p.name == 'cmeel.prefix') / 'include'
    cdir = Path(casadi.__file__).resolve().parent
    BUILD.mkdir(parents=True, exist_ok=True)
    src = BUILD / 'pin_baseline.cpp'
    if not src.is_file() or src.read_text() != CPP_SRC:
        src.write_text(CPP_SRC)
    cxx = shutil.which('clang++') or shutil.which('g++')
    inc = [f'-I{pre_inc}', f'-I{cdir / "include" / "eigen3"}', f'-I{cdir / "include"}']
    out = {}
    for exe, extra in (('pin_bench', []), ('pin_sx', ['-DPIN_SX', f'-L{cdir}', '-lcasadi', f'-Wl,-rpath,{cdir}'])):
        dst = BUILD / exe
        cmd = [cxx, *CXX_FLAGS, *inc, str(src), '-o', str(dst), *[e for e in extra if e.startswith('-D')], *[e for e in extra if not e.startswith('-D')]]
        stamp = BUILD / f'{exe}.cmd'
        key = ' '.join(cmd) + '\n' + hashlib.sha256(CPP_SRC.encode()).hexdigest()
        if dst.is_file() and stamp.is_file() and stamp.read_text() == key and dst.stat().st_mtime > src.stat().st_mtime:
            out[exe] = dict(path=str(dst), compile_s=None, cached=True, cmd=cmd)
            continue
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        stamp.write_text(key)
        out[exe] = dict(path=str(dst), compile_s=round(time.perf_counter() - t0, 2), cmd=cmd)
    return cxx, out


def _dump_model(model, path):
    lines = [str(model.njoints), ' '.join(f'{x:.17g}' for x in model.gravity.linear)]
    for i in range(1, model.njoints):
        jm = model.joints[i]
        typ = _PIN_TYPES.get(jm.shortname())
        if typ is None:
            raise ValueError(f'unsupported Pinocchio joint {jm.shortname()} ({model.names[i]})')
        ax = np.asarray(jm.extract().axis) if typ == 'RU' else np.zeros(3)
        Mj, I = model.jointPlacements[i], model.inertias[i]
        vals = [*ax, *Mj.rotation.reshape(-1), *Mj.translation, I.mass, *I.lever, *I.inertia.reshape(-1)]
        lines.append(f'{model.names[i]} {typ} {model.parents[i]} ' + ' '.join(f'{x:.17g}' for x in vals))
    lines.append(' '.join(f'{x:.17g}' for x in model.armature))
    Path(path).write_text('\n'.join(lines) + '\n')


def _pin_maps(model, d):
    names = [str(n) for n in d['names']]
    jids = [model.getJointId(n) for n in names]
    if any(j >= model.njoints for j in jids):
        raise KeyError(f'joint names not found in Pinocchio model: {[n for n, j in zip(names, jids) if j >= model.njoints]}')
    if model.njoints != len(names) + 2 or model.joints[1].shortname() != 'JointModelFreeFlyer':
        raise ValueError('expected universe + free-flyer + the AnyTO hinge joints')
    pq = np.array([model.joints[j].idx_q for j in jids])
    pv = np.array([model.joints[j].idx_v for j in jids])
    return pq, pv, d['idx_q'], d['idx_v']


def _to_pin(q, v, a, maps, nq_p, nv_p):
    pq, pv, aq, av = maps
    R = _quat_to_mat(q[3:7])
    qp, vp, ap = np.zeros(nq_p), np.zeros(nv_p), np.zeros(nv_p)
    qp[:7], qp[pq] = q[:7], q[aq]
    vl = R.T @ v[:3]
    vp[:3], vp[3:6], vp[pv] = vl, v[3:6], v[av]
    ap[:3], ap[3:6], ap[pv] = R.T @ a[:3] - np.cross(v[3:6], vl), a[3:6], a[av]
    return qp, vp, ap, R


def _tau_from_pin(tp, R, maps, nv):
    pq, pv, aq, av = maps
    t = np.zeros(nv)
    t[:3], t[3:6], t[av] = R @ tp[:3], tp[3:6], tp[pv]
    return t


def _M_from_pin(Mp, R, maps, nv):
    pq, pv, aq, av = maps
    perm = np.zeros(nv, int)
    perm[:6], perm[av] = np.arange(6), pv  # AnyTO index -> Pinocchio index
    Mperm = Mp[np.ix_(perm, perm)]
    T = np.eye(nv)
    T[:3, :3] = R.T
    return T.T @ Mperm @ T


def cmd_pin(robots):
    _single_thread_env()
    import casadi, pinocchio as pin
    DATA.mkdir(parents=True, exist_ok=True)
    cxx, exes = _compile_cpp()
    cxx_ver = subprocess.run([cxx, '--version'], capture_output=True, text=True).stdout.splitlines()[0]
    meta = dict(pinocchio=pin.__version__, casadi=casadi.__version__, numpy=np.__version__, python=platform.python_version(),
                pinocchio_casadi_python_module=_has_module('pinocchio.casadi'), cxx=cxx_ver, cxx_flags=CXX_FLAGS, build=exes)
    res = dict(meta=meta, robots={})
    meta['loadavg_start'] = os.getloadavg()
    for r in robots:
        d = np.load(DATA / f'{r}_anyto.npz')
        model = pin.buildModelFromMJCF(str(d['mjcf']))
        root_place = model.jointPlacements[1]
        root_identity = bool(np.allclose(root_place.rotation, np.eye(3)) and np.allclose(root_place.translation, 0.0))
        maps = _pin_maps(model, d)
        pq, pv, aq, av = maps
        mjcf_armature_max = float(np.max(np.abs(model.armature))) if model.nv else 0.0
        arm = np.zeros(model.nv)
        arm[pv] = d['armature'][av]
        model.armature = arm
        data = model.createData()
        Q, V, A = d['Q'], d['V'], d['A']
        nv = Q.shape[1] - 1
        conv = [_to_pin(Q[k], V[k], A[k], maps, model.nq, model.nv) for k in range(N)]
        QP = np.array([c[0] for c in conv]); VP = np.array([c[1] for c in conv]); AP = np.array([c[2] for c in conv])
        Rs = [c[3] for c in conv]
        TAUP = np.array([pin.rnea(model, data, QP[k], VP[k], AP[k]).copy() for k in range(N)])
        MP = []
        for k in range(N):
            Mk = pin.crba(model, data, QP[k]).copy()
            MP.append(np.triu(Mk) + np.triu(Mk, 1).T)
        MP = np.array(MP)
        TAU_pin_any = np.array([_tau_from_pin(TAUP[k], Rs[k], maps, nv) for k in range(N)])
        M_pin_any = np.array([_M_from_pin(MP[k], Rs[k], maps, nv) for k in range(N)])
        acc = dict(rnea=_err(d['TAU'], TAU_pin_any), crba=_err(d['M'], M_pin_any),
                   mass_pin=float(sum(I.mass for I in model.inertias)), mass_anyto=float(d['mass']))
        # Python-binding timing (250-sample Python loop; includes boost::python call overhead)
        TP = TAUP
        py = {}
        _timed(py, 'rnea_batch_s', lambda: [pin.rnea(model, data, QP[k], VP[k], AP[k]) for k in range(N)])
        _timed(py, 'crba_batch_s', lambda: [pin.crba(model, data, QP[k]) for k in range(N)])
        _timed(py, 'rnea_derivs_batch_s', lambda: [pin.computeRNEADerivatives(model, data, QP[k], VP[k], AP[k]) for k in range(N)])
        _timed(py, 'aba_batch_s', lambda: [pin.aba(model, data, QP[k], VP[k], TP[k]) for k in range(N)])
        _timed(py, 'aba_derivs_batch_s', lambda: [pin.computeABADerivatives(model, data, QP[k], VP[k], TP[k]) for k in range(N)])
        # native C++ (header-only Pinocchio, same model incl. armature)
        pre = str(DATA / r)
        mtxt = DATA / f'{r}_pin_model.txt'
        _dump_model(model, mtxt)
        for nm, X in (('Q', QP), ('V', VP), ('A', AP)):
            np.ascontiguousarray(X, dtype=np.float64).tofile(f'{pre}_{nm}.bin')
        out = subprocess.run([exes['pin_bench']['path'], str(mtxt), pre, str(N), str(REPS)], check=True, capture_output=True, text=True).stdout
        cpp = json.loads(out.strip().splitlines()[-1])
        cpp_tau = np.fromfile(f'{pre}_cpp_tau.bin').reshape(N, model.nv)
        cpp_M = np.fromfile(f'{pre}_cpp_M.bin').reshape(N, model.nv, model.nv)
        cpp['vs_python_rnea_max_abs'] = float(np.abs(cpp_tau - TAUP).max())
        cpp['vs_python_crba_max_abs'] = float(np.abs(cpp_M - MP).max())
        # Pinocchio templated on casadi::SX
        out = subprocess.run([exes['pin_sx']['path'], str(mtxt), pre], check=True, capture_output=True, text=True).stdout
        sx = json.loads(out.strip().splitlines()[-1])
        f_r = casadi.Function.load(f'{pre}_pin_rnea.casadi')
        sx['vs_python_rnea_max_abs'] = float(np.abs(np.asarray(f_r.map(N)(QP.T, VP.T, AP.T)).T - TAUP).max())
        for k in ('Q', 'V', 'A'):
            os.remove(f'{pre}_{k}.bin')
        np.savez(DATA / f'{r}_pin_maps.npz', pq=pq, pv=pv, aq=aq, av=av, nq_p=model.nq, nv_p=model.nv, QP=QP, VP=VP, AP=AP)
        res['robots'][r] = dict(nq=int(model.nq), nv=int(model.nv), njoints=int(model.njoints),
                                joint_types={t: sum(1 for j in model.joints if j.shortname() == t) for t in sorted({j.shortname() for j in model.joints})},
                                root_placement_identity=root_identity, mjcf_armature_max=mjcf_armature_max,
                                accuracy=acc, python=py, cpp=cpp, sx=sx)
        print(f"[pin] {r}: RNEA err {acc['rnea']['max_abs']:.2e} (rel {acc['rnea']['max_rel']:.1e}), CRBA err {acc['crba']['max_abs']:.2e}; "
              f"C++ RNEA {cpp['rnea_batch_s'] / N * 1e6:.3f} us/call, py {py['rnea_batch_s'] / N * 1e6:.2f} us/call; "
              f"pin-SX RNEA {sx['rnea_n_instructions']} instr", flush=True)
    meta['loadavg_end'] = os.getloadavg()
    (OUT / f'pin_stage_r{ROUND}.json').write_text(json.dumps(res, indent=2) + '\n')


def _has_module(name):
    try:
        __import__(name)
        return True
    except Exception:
        return False


# ----------------------------------------------------------------------------------------------------------------
# Stage 3 (project venv): AnyTO timing + symbolic comparison vs Pinocchio-SX (same process, same protocol)
# ----------------------------------------------------------------------------------------------------------------
def _wrap_pin_sx(f_rnea, f_crba, mp, nq, nv):
    """Pinocchio-SX RNEA/CRBA re-expressed in AnyTO's (q, v, a) convention as plain SX expressions."""
    import casadi as ca
    from anyto.dynamics import _quat_to_mat_sx
    pq, pv, aq, av, nq_p, nv_p = (mp[k] for k in ('pq', 'pv', 'aq', 'av', 'nq_p', 'nv_p'))
    q, v, a = ca.SX.sym('q', nq), ca.SX.sym('v', nv), ca.SX.sym('a', nv)
    qn = q[3:7] / ca.sqrt(ca.sumsqr(q[3:7]))
    R = _quat_to_mat_sx(q[3:7])
    qp, vp, ap = [None] * int(nq_p), [None] * int(nv_p), [None] * int(nv_p)
    for i in range(3):
        qp[i] = q[i]
    for i in range(4):
        qp[3 + i] = qn[i]  # Pinocchio's free-flyer assumes a unit quaternion (AnyTO normalizes inside quat->R)
    vl = R.T @ v[:3]
    al = R.T @ a[:3] - ca.cross(v[3:6], vl)
    for i in range(3):
        vp[i], vp[3 + i], ap[i], ap[3 + i] = vl[i], v[3 + i], al[i], a[3 + i]
    for k in range(len(pq)):
        qp[int(pq[k])], vp[int(pv[k])], ap[int(pv[k])] = q[int(aq[k])], v[int(av[k])], a[int(av[k])]
    tp = f_rnea(ca.vertcat(*qp), ca.vertcat(*vp), ca.vertcat(*ap))
    perm = np.zeros(nv, int)
    perm[:6], perm[av] = np.arange(6), pv
    tau = ca.vertcat(R @ tp[:3], tp[3:6], *[tp[int(perm[i])] for i in range(6, nv)])
    Mp = f_crba(ca.vertcat(*qp))
    Mperm = Mp[[int(i) for i in perm], [int(i) for i in perm]]
    T = ca.SX.eye(nv)
    T[:3, :3] = R.T
    M = T.T @ Mperm @ T
    return q, v, a, tau, M


def _sym_metrics(q, v, a, tau, M, Q, V, A, LAM, t_build_rnea, t_build_crba, tag, jit_batch):
    """Graph sizes, derivative build time and SX-VM / C-kernel evaluation time (250 samples, median of 7)."""
    import casadi as ca
    out = dict(build_rnea_s=t_build_rnea, build_crba_s=t_build_crba)
    f_rnea = ca.Function(f'{tag}_rnea', [q, v, a], [tau])
    f_crba = ca.Function(f'{tag}_crba', [q], [M])
    x = ca.vertcat(q, v, a)
    t0 = time.perf_counter()
    J = ca.jacobian(tau, x)
    f_jac = ca.Function(f'{tag}_jac', [q, v, a], [J])
    out['build_jac_s'] = time.perf_counter() - t0
    lam = ca.SX.sym('lam', tau.numel())
    t0 = time.perf_counter()
    H = ca.hessian(ca.dot(lam, tau), x)[0]
    H = ca.tril(H)
    f_hess = ca.Function(f'{tag}_hess', [q, v, a, lam], [H])
    out['build_hess_s'] = time.perf_counter() - t0
    out['jac_nnz'], out['hess_nnz_tril'] = int(J.nnz()), int(H.nnz())
    args = dict(rnea=(f_rnea, (Q, V, A)), crba=(f_crba, (Q,)), jac=(f_jac, (Q, V, A)), hess=(f_hess, (Q, V, A, LAM)))
    for k, (f, arrs) in args.items():
        out[f'{k}_n_instructions'] = int(f.n_instructions())
        cols = [np.ascontiguousarray(X.T) for X in arrs]
        _timed(out, f'{k}_sxvm_loop_s', lambda: [f(*[X[k2] for X in arrs]) for k2 in range(N)], REPS_LOOP)
        fm = f.map(N)
        _timed(out, f'{k}_sxmap_s', lambda: fm(*cols))
        t0 = time.perf_counter()
        bf = jit_batch(f, opt='-O3')
        out[f'{k}_jit_compile_or_load_s'] = time.perf_counter() - t0
        bf(*arrs)
        _timed(out, f'{k}_jit_batch_s', lambda: bf(*arrs))
    TAU = np.asarray(f_rnea.map(N)(*[X.T for X in (Q, V, A)])).T
    MM = np.asarray(f_crba.map(N)(Q.T)).T.reshape(N, M.shape[0], M.shape[1])
    out['_TAU'], out['_M'] = TAU, MM
    return out


def cmd_sym(robots):
    _single_thread_env()
    os.environ.setdefault('ANYTO_JIT_DIR', str(OUT / 'jit_cache'))
    import casadi as ca
    from anyto import jit_batch
    res = dict(meta=dict(casadi=ca.__version__, numpy=np.__version__, python=platform.python_version(),
                         cc=shutil.which('clang') or shutil.which('gcc'), jit_opt='-O3 -march=native', loadavg_start=os.getloadavg()), robots={})
    for r in robots:
        d = np.load(DATA / f'{r}_anyto.npz')
        Q, V, A, LAM = d['Q'], d['V'], d['A'], d['LAM']
        nq, nv = Q.shape[1], V.shape[1]
        # AnyTO symbolic build (fresh, timed: tree already parsed as in the NLP pipeline)
        rob = _anyto_robot(r)
        t = rob.tree
        q, v, a = ca.SX.sym('q', nq), ca.SX.sym('v', nv), ca.SX.sym('a', nv)
        t0 = time.perf_counter(); tau = t.sx_rnea(q, v, a); tb_r = time.perf_counter() - t0
        t0 = time.perf_counter(); M = t.sx_crba(q); tb_c = time.perf_counter() - t0
        any_m = _sym_metrics(q, v, a, tau, M, Q, V, A, LAM, tb_r, tb_c, f'anyto_{r}', jit_batch)
        chk_any = dict(rnea=_err(d['TAU'], any_m.pop('_TAU')), crba=_err(d['M'], any_m.pop('_M')))
        # Pinocchio-SX (templated C++ RNEA/CRBA on casadi::SX): both raw native-convention and wrapped into AnyTO's convention
        f_pr = ca.Function.load(str(DATA / f'{r}_pin_rnea.casadi'))
        f_pc = ca.Function.load(str(DATA / f'{r}_pin_crba.casadi'))
        mp = np.load(DATA / f'{r}_pin_maps.npz')
        QP, VP, AP = mp['QP'], mp['VP'], mp['AP']
        t0 = time.perf_counter()
        qw, vw, aw, tau_p, M_p = _wrap_pin_sx(f_pr, f_pc, mp, nq, nv)
        t_wrap = time.perf_counter() - t0
        pin_m = _sym_metrics(qw, vw, aw, tau_p, M_p, Q, V, A, LAM, t_wrap, t_wrap, f'pinsx_{r}', jit_batch)
        pin_m['wrap_s'] = t_wrap
        pin_m['raw_rnea_n_instructions'] = int(f_pr.n_instructions())
        pin_m['raw_crba_n_instructions'] = int(f_pc.n_instructions())
        # Also benchmark unwrapped (native-convention) Pinocchio-SX Jacobian and Hessian for complete apples-to-apples transparency
        qp_s, vp_s, ap_s = ca.SX.sym('qp', QP.shape[1]), ca.SX.sym('vp', VP.shape[1]), ca.SX.sym('ap', AP.shape[1])
        xp_s = ca.vertcat(qp_s, vp_s, ap_s)
        tp_s = f_pr(qp_s, vp_s, ap_s)
        lamp_s = ca.SX.sym('lamp', tp_s.numel())
        f_raw_jac = ca.Function(f'pinsx_raw_jac_{r}', [qp_s, vp_s, ap_s], [ca.jacobian(tp_s, xp_s)])
        f_raw_hess = ca.Function(f'pinsx_raw_hess_{r}', [qp_s, vp_s, ap_s, lamp_s], [ca.tril(ca.hessian(ca.dot(lamp_s, tp_s), xp_s)[0])])
        pin_m['raw_jac_n_instructions'] = int(f_raw_jac.n_instructions())
        pin_m['raw_hess_n_instructions'] = int(f_raw_hess.n_instructions())
        bf_raw_r = jit_batch(f_pr, opt='-O3'); bf_raw_r(QP, VP, AP)
        _timed(pin_m, 'raw_rnea_jit_batch_s', lambda: bf_raw_r(QP, VP, AP))
        bf_raw_c = jit_batch(f_pc, opt='-O3'); bf_raw_c(QP)
        _timed(pin_m, 'raw_crba_jit_batch_s', lambda: bf_raw_c(QP))
        bf_raw_j = jit_batch(f_raw_jac, opt='-O3'); bf_raw_j(QP, VP, AP)
        _timed(pin_m, 'raw_jac_jit_batch_s', lambda: bf_raw_j(QP, VP, AP))
        bf_raw_h = jit_batch(f_raw_hess, opt='-O3'); bf_raw_h(QP, VP, AP, LAM)
        _timed(pin_m, 'raw_hess_jit_batch_s', lambda: bf_raw_h(QP, VP, AP, LAM))
        chk_pin = dict(rnea=_err(d['TAU'], pin_m.pop('_TAU')), crba=_err(d['M'], pin_m.pop('_M')))
        res['robots'][r] = dict(nq=nq, nv=nv, anyto=any_m, pin_sx=pin_m, anyto_self_check=chk_any, pin_sx_vs_anyto=chk_pin)
        print(f"[sym] {r}: RNEA instr AnyTO {any_m['rnea_n_instructions']} vs pinSX raw {pin_m['raw_rnea_n_instructions']} (wrap {pin_m['rnea_n_instructions']}); "
              f"C RNEA AnyTO {any_m['rnea_jit_batch_s'] / N * 1e6:.3f} vs pinSX-C raw {pin_m['raw_rnea_jit_batch_s'] / N * 1e6:.3f} (wrap {pin_m['rnea_jit_batch_s'] / N * 1e6:.3f}) us; "
              f"hess instr {any_m['hess_n_instructions']} vs {pin_m['hess_n_instructions']}; pinSX-vs-AnyTO tau err {chk_pin['rnea']['max_abs']:.1e}",
              flush=True)
    res['meta']['loadavg_end'] = os.getloadavg()
    (OUT / f'sym_stage_r{ROUND}.json').write_text(json.dumps(res, indent=2) + '\n')


# ----------------------------------------------------------------------------------------------------------------
# Stage 4: merge + LaTeX
# ----------------------------------------------------------------------------------------------------------------
def _us(x):
    return round(x / N * 1e6, 4)


def _merge_rounds(rs):
    """Return single-round measurements directly (or element-wise median if multiple rounds were explicitly requested)."""
    if len(rs) == 1:
        out = rs[0]
        out['meta']['_rounds'] = 1
        return out
    def walk(xs, key=''):
        x0 = xs[0]
        if isinstance(x0, dict):
            return {k: walk([x[k] for x in xs if k in x], k) for k in x0}
        if key.endswith('_s') and isinstance(x0, (int, float)) and not isinstance(x0, bool):
            return float(statistics.median(xs))
        return x0
    out = walk(rs)
    out['meta']['_rounds'] = len(rs)
    out['meta']['loadavg_start'] = max((r['meta']['loadavg_start'] for r in rs), key=lambda la: la[0])
    out['meta']['loadavg_end'] = max((r['meta']['loadavg_end'] for r in rs), key=lambda la: la[0])
    return out


def cmd_report(robots):
    P = _merge_rounds([json.loads(f.read_text()) for f in sorted(OUT.glob('pin_stage_r*.json'))])
    S = _merge_rounds([json.loads(f.read_text()) for f in sorted(OUT.glob('sym_stage_r*.json'))])
    n_rounds = P['meta'].get('_rounds', 1)
    rows, out = [], dict(
        protocol=dict(samples=N, repeats=REPS, repeats_python_loop=REPS_LOOP, threads=1, seed=SEED, gpu=False,
                      rounds=n_rounds,
                      timing=(f'time.perf_counter / std::chrono::steady_clock; {n_rounds} clean round (separate processes, robots in sequence): '
                              'median over 7 repeats of one 250-sample batch after 1 warm-up (us_per_call); '
                              'min over 31 repeats also recorded (us_per_call_min); per-call = batch / 250; no per-field min across rounds'),
                      states='base pos ~ N(0,0.5^2), uniform random unit quaternion, joints ~ U(limits clipped to +-pi), v,a,lam ~ N(0,1)'),
        machine=dict(cpu=_cpu_name(), kernel=platform.release(), logical_cpus=os.cpu_count(),
                     loadavg_during_pin_stage=[P['meta']['loadavg_start'], P['meta']['loadavg_end']],
                     loadavg_during_anyto_stage=[S['meta']['loadavg_start'], S['meta']['loadavg_end']]),
        notes=[
            'Accuracy: AnyTO loaded with symmetrize=False (raw MJCF inertias, as Pinocchio); the TO pipeline additionally '
            'L/R-symmetrizes inertias (CoM shift sym_delta_m per robot), which is a model change, not a numerical error.',
            'AnyTO-C and Pinocchio-SX-C are apples-to-apples unrolled C kernels compiled through the identical CasADi codegen + '
            'clang -O3 -march=native jit_batch loop; Pinocchio C++ is header-only Pinocchio compiled with the same clang -O3 -march=native '
            '(dynamic loop over the model tree). Both raw Pinocchio-SX (native body-frame twist) and coordinate-wrapped Pinocchio-SX '
            '(AnyTO world-linear/body-angular convention) instruction counts and C-kernel timings are reported transparently.',
            'dRNEA: AnyTO = dense-sparsity SX Jacobian of tau wrt (q[nq], v, a) evaluated as C kernel; Pinocchio = analytical '
            'computeRNEADerivatives (tangent-space dq, LOCAL frame) -- comparable work, different parameterization.',
            'CRBA Pinocchio C++ reports min(Convention.LOCAL, Convention.WORLD).',
        ],
        versions=dict(pinocchio=P['meta'], anyto_side=S['meta']),
        robots={})
    la = max(P['meta']['loadavg_start'][0], P['meta']['loadavg_end'][0], S['meta']['loadavg_start'][0], S['meta']['loadavg_end'][0])
    if la > 4.0:
        out['notes'].append(f'Host had concurrent load during measurement (1-min load average up to {la:.1f} on {os.cpu_count()} logical CPUs).')
    for r in robots:
        p, s = P['robots'][r], S['robots'][r]
        d = np.load(DATA / f'{r}_anyto.npz')
        a, ps = s['anyto'], s['pin_sx']
        crba_cpp = min(p['cpp']['crba_local_batch_s'], p['cpp']['crba_world_batch_s'])
        R = dict(
            act_dof=int(d['nj']), nq=s['nq'], nv=s['nv'], mass_kg=float(d['mass']), sym_delta_m=float(d['sym_delta']),
            accuracy=dict(pinocchio_vs_anyto=p['accuracy'], pinocchio_sx_vs_anyto=s['pin_sx_vs_anyto'],
                          pinocchio_cpp_vs_python=dict(rnea=p['cpp']['vs_python_rnea_max_abs'], crba=p['cpp']['vs_python_crba_max_abs']),
                          pinocchio_sx_vs_python_rnea=p['sx']['vs_python_rnea_max_abs']),
            us_per_call=dict(
                anyto_c=dict(rnea=_us(a['rnea_jit_batch_s']), crba=_us(a['crba_jit_batch_s']), rnea_jac=_us(a['jac_jit_batch_s']), rnea_hess=_us(a['hess_jit_batch_s'])),
                anyto_sx_vm=dict(rnea=_us(a['rnea_sxvm_loop_s']), crba=_us(a['crba_sxvm_loop_s']), rnea_jac=_us(a['jac_sxvm_loop_s']), rnea_hess=_us(a['hess_sxvm_loop_s'])),
                anyto_sx_map=dict(rnea=_us(a['rnea_sxmap_s']), crba=_us(a['crba_sxmap_s']), rnea_jac=_us(a['jac_sxmap_s']), rnea_hess=_us(a['hess_sxmap_s'])),
                pinocchio_cpp=dict(rnea=_us(p['cpp']['rnea_batch_s']), crba=_us(crba_cpp), crba_local=_us(p['cpp']['crba_local_batch_s']),
                                   crba_world=_us(p['cpp']['crba_world_batch_s']), rnea_derivatives=_us(p['cpp']['rnea_derivs_batch_s']),
                                   aba=_us(p['cpp']['aba_batch_s']), aba_derivatives=_us(p['cpp']['aba_derivs_batch_s'])),
                pinocchio_python=dict(rnea=_us(p['python']['rnea_batch_s']), crba=_us(p['python']['crba_batch_s']),
                                      rnea_derivatives=_us(p['python']['rnea_derivs_batch_s']), aba=_us(p['python']['aba_batch_s']),
                                      aba_derivatives=_us(p['python']['aba_derivs_batch_s'])),
                pinocchio_sx_c=dict(rnea=_us(ps['rnea_jit_batch_s']), crba=_us(ps['crba_jit_batch_s']), rnea_jac=_us(ps['jac_jit_batch_s']), rnea_hess=_us(ps['hess_jit_batch_s'])),
                pinocchio_sx_raw_c=dict(rnea=_us(ps['raw_rnea_jit_batch_s']), crba=_us(ps['raw_crba_jit_batch_s']),
                                        rnea_jac=_us(ps['raw_jac_jit_batch_s']), rnea_hess=_us(ps['raw_hess_jit_batch_s'])),
                pinocchio_sx_vm=dict(rnea=_us(ps['rnea_sxvm_loop_s']), crba=_us(ps['crba_sxvm_loop_s']), rnea_jac=_us(ps['jac_sxvm_loop_s']), rnea_hess=_us(ps['hess_sxvm_loop_s'])),
            ),
            us_per_call_min=dict(
                anyto_c={k: _us(a[f'{k2}_jit_batch_min_s']) for k, k2 in (('rnea', 'rnea'), ('crba', 'crba'), ('rnea_jac', 'jac'), ('rnea_hess', 'hess'))},
                pinocchio_sx_c={k: _us(ps[f'{k2}_jit_batch_min_s']) for k, k2 in (('rnea', 'rnea'), ('crba', 'crba'), ('rnea_jac', 'jac'), ('rnea_hess', 'hess'))},
                pinocchio_sx_raw_c=dict(rnea=_us(ps['raw_rnea_jit_batch_min_s']), crba=_us(ps['raw_crba_jit_batch_min_s']),
                                        rnea_jac=_us(ps['raw_jac_jit_batch_min_s']), rnea_hess=_us(ps['raw_hess_jit_batch_min_s'])),
                pinocchio_cpp=dict(rnea=_us(p['cpp']['rnea_batch_min_s']), crba=_us(min(p['cpp']['crba_local_batch_min_s'], p['cpp']['crba_world_batch_min_s'])),
                                   rnea_derivatives=_us(p['cpp']['rnea_derivs_batch_min_s']), aba=_us(p['cpp']['aba_batch_min_s']),
                                   aba_derivatives=_us(p['cpp']['aba_derivs_batch_min_s'])),
                pinocchio_python={k: _us(p['python'][f'{k2}_batch_min_s']) for k, k2 in (('rnea', 'rnea'), ('crba', 'crba'), ('rnea_derivatives', 'rnea_derivs'))},
            ),
            batch250_ms=dict(anyto_c_rnea=a['rnea_jit_batch_s'] * 1e3, anyto_sxmap_rnea=a['rnea_sxmap_s'] * 1e3,
                             pinocchio_cpp_rnea=p['cpp']['rnea_batch_s'] * 1e3, pinocchio_python_rnea=p['python']['rnea_batch_s'] * 1e3,
                             pinocchio_sx_c_rnea=ps['rnea_jit_batch_s'] * 1e3, pinocchio_sx_raw_c_rnea=ps['raw_rnea_jit_batch_s'] * 1e3),
            symbolic=dict(
                anyto={k: a[k] for k in ('rnea_n_instructions', 'crba_n_instructions', 'jac_n_instructions', 'hess_n_instructions', 'jac_nnz', 'hess_nnz_tril',
                                         'build_rnea_s', 'build_crba_s', 'build_jac_s', 'build_hess_s')},
                pinocchio_sx={**{k: ps[k] for k in ('rnea_n_instructions', 'crba_n_instructions', 'jac_n_instructions', 'hess_n_instructions', 'jac_nnz',
                                                    'hess_nnz_tril', 'build_jac_s', 'build_hess_s', 'wrap_s')},
                              'raw_rnea_n_instructions': p['sx']['rnea_n_instructions'], 'raw_crba_n_instructions': p['sx']['crba_n_instructions'],
                              'raw_jac_n_instructions': ps['raw_jac_n_instructions'], 'raw_hess_n_instructions': ps['raw_hess_n_instructions'],
                              'cpp_build_rnea_s': p['sx']['sx_build_rnea_s'], 'cpp_build_crba_s': p['sx']['sx_build_crba_s']},
            ),
            pinocchio_model=dict(joint_types=p['joint_types'], root_placement_identity=p['root_placement_identity'], mjcf_armature_max=p['mjcf_armature_max']),
            raw=dict(pin=p, sym=s),
        )
        out['robots'][r] = R
        acc = p['accuracy']
        e = max(acc['rnea']['max_rel'], acc['crba']['max_rel'])
        u = R['us_per_call']
        sa, sp = R['symbolic']['anyto'], R['symbolic']['pinocchio_sx']
        rows.append(
            f"\\texttt{{{r.replace('_', '{\\_}')}}} & {R['act_dof']} & ${_sci(e)}$ & "
            f"{u['anyto_c']['rnea']:.2f} / {u['pinocchio_sx_raw_c']['rnea']:.2f} & {u['pinocchio_cpp']['rnea']:.2f} & "
            f"{u['anyto_c']['crba']:.2f} / {u['pinocchio_sx_raw_c']['crba']:.2f} & {u['pinocchio_cpp']['crba']:.2f} & "
            f"{u['anyto_c']['rnea_jac']:.1f} / {u['pinocchio_sx_raw_c']['rnea_jac']:.1f} & {u['pinocchio_cpp']['rnea_derivatives']:.1f} & "
            f"{sa['rnea_n_instructions'] / 1e3:.1f} / {sp['raw_rnea_n_instructions'] / 1e3:.1f} ({sp['rnea_n_instructions'] / 1e3:.1f}) & "
            f"{sa['hess_n_instructions'] / 1e3:.0f} / {sp['raw_hess_n_instructions'] / 1e3:.0f} & "
            f"{u['anyto_c']['rnea_hess']:.1f} / {u['pinocchio_sx_raw_c']['rnea_hess']:.1f} \\\\")
    (OUT / 'results.json').write_text(json.dumps(out, indent=2) + '\n')
    hdr = ('% Auto-generated by anyto/bench/baseline_pinocchio.py -- rows only (booktabs, 12 cols, single-round medians). Columns:\n'
           '% Robot & act. DoF & max rel. err (RNEA tau, CRBA M; AnyTO vs Pinocchio, 250 states) &\n'
           '% RNEA us/call AnyTO-C / Pinocchio-SX-C (unrolled C) & Pinocchio C++ &\n'
           '% CRBA us/call AnyTO-C / Pinocchio-SX-C (unrolled C) & Pinocchio C++ &\n'
           '% dRNEA/d(q,v,a) CasADi-C us/call AnyTO-SX / Pinocchio-SX & Pinocchio analytical C++ &\n'
           '% RNEA SX graph [k instr] AnyTO / Pin-SX raw (wrapped) & Hessian [k instr] AnyTO / Pin-SX & Hessian C [us] AnyTO / Pin-SX\n')
    TEX.write_text(hdr + '\n'.join(rows) + '\n')
    print(TEX.read_text())


def _sci(x):
    if x == 0:
        return '0'
    m, e = f'{x:.0e}'.split('e')
    return f'{m}\\!\\times\\!10^{{{int(e)}}}'


def _cpu_name():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


ROUND, ROUNDS = 0, 1


def cmd_all(robots):
    _single_thread_env()
    env = {**os.environ, 'PYTHONPATH': str(ROOT)}
    me, py, rl = str(Path(__file__).resolve()), str(ROOT / '.venv' / 'bin' / 'python'), ['--robots', *robots]
    subprocess.run([py, me, 'dump', *rl], check=True, env=env, cwd=ROOT)
    for f in [*OUT.glob('pin_stage_r*.json'), *OUT.glob('sym_stage_r*.json')]:
        f.unlink()
    for k in range(ROUNDS):
        subprocess.run([*PIN_UV, me, 'pin', *rl, '--round', str(k)], check=True,
                       env={k2: v for k2, v in env.items() if k2 not in ('VIRTUAL_ENV', 'PYTHONPATH')}, cwd=ROOT)
        subprocess.run([py, me, 'sym', *rl, '--round', str(k)], check=True, env=env, cwd=ROOT)
    subprocess.run([py, me, 'report', *rl], check=True, env=env, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('stage', choices=('all', 'dump', 'pin', 'sym', 'report'))
    ap.add_argument('--robots', nargs='+', default=list(ROBOTS))
    ap.add_argument('--round', type=int, default=0, help='measurement round index (pin/sym stages)')
    ap.add_argument('--rounds', type=int, default=1, help='number of measurement rounds for `all`')
    a = ap.parse_args()
    global ROUND, ROUNDS
    ROUND, ROUNDS = a.round, a.rounds
    dict(all=cmd_all, dump=cmd_dump, pin=cmd_pin, sym=cmd_sym, report=cmd_report)[a.stage](a.robots)


if __name__ == '__main__':
    main()
