"""Block-structured NLP container with SX deduplication, disk-persisted diff/sparsity cache, and full C-JIT."""
import ctypes, hashlib, os, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import casadi as ca, numpy as np

_JIT_CC = shutil.which('clang') or shutil.which('gcc')
_EXT_CACHE: dict[tuple[str, str], ca.Function] = {}
_BATCH_CACHE: dict[str, object] = {}
_BATCH_BY_ID: dict[int, tuple[ca.Function, object]] = {}
_DIFF_CACHE: dict[str, dict] = {}
_CACHE_VER = 'v5'


def _env(key: str, default: str) -> str:
    return os.environ.get(f'ANYTO_{key}', default)


_ROOT = Path(__file__).resolve().parents[1]


def _jit_dir() -> Path:
    return Path(_env('JIT_DIR', str(_ROOT / 'outputs' / 'anyto' / 'cache')))


def _jit_enabled(default: str) -> bool:
    """ANYTO_JIT selects native C kernels ('1') or the CasADi SX VM ('0'); requesting JIT without a C compiler is an error."""
    if _env('JIT', default) == '0':
        return False
    if _JIT_CC is None:
        raise RuntimeError('ANYTO_JIT=1 requires clang or gcc on PATH (set ANYTO_JIT=0 to run on the CasADi SX VM)')
    return True


def _compile_block(job):
    key, f_fn, jv_fn, hv_fn, meta, cc, opt, jdir = job
    so_path, meta_path = jdir / f'blk_{key}.so', jdir / f'blk_{key}.meta.npz'
    if not (so_path.is_file() and meta_path.is_file()):
        jdir.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()
        c_name = f'blk_{key}_{pid}.c'
        c_path, tmp_so, tmp_meta = jdir / c_name, jdir / f'blk_{key}_{pid}.tmp.so', jdir / f'blk_{key}_{pid}.tmp.npz'
        try:
            cg = ca.CodeGenerator(c_name)
            cg.add(f_fn)
            cg.add(jv_fn)
            if hv_fn is not None:
                cg.add(hv_fn)
            cg.generate(str(jdir) + '/')
            subprocess.run([cc, opt, '-march=native', '-fPIC', '-shared', str(c_path), '-o', str(tmp_so), '-lm'],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            np.savez(tmp_meta, ng=np.int64(meta['ng']), ops=np.int64(meta['ops']),
                     f_ops=np.int64(meta['f_ops']), jv_ops=np.int64(meta['jv_ops']), hv_ops=np.int64(meta['hv_ops']),
                     has_hv=np.int8(hv_fn is not None), jr=meta['jr'], jc=meta['jc'], hr=meta['hr'], hc=meta['hc'])
            os.replace(tmp_so, so_path)
            os.replace(tmp_meta, meta_path)
        finally:
            for p in (c_path, tmp_so, tmp_meta):
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
    return key, str(so_path)


def _load_ext(sym: str, so_path: str) -> ca.Function:
    k = (sym, so_path)
    if k not in _EXT_CACHE:
        _EXT_CACHE[k] = ca.external(sym, so_path)
    return _EXT_CACHE[k]


def jit_fn(fun: ca.Function, *, opt: str = '-O2') -> ca.Function:
    """Compile a single CasADi SX Function to a disk-cached native C shared object (for 100x+ batched audits)."""
    if not _jit_enabled('1'):
        return fun
    key = hashlib.sha256(f'{_CACHE_VER}:fn:{_JIT_CC}:{opt}:{fun.serialize()}'.encode()).hexdigest()[:20]
    sym = f'fn_{key}'
    jdir = _jit_dir()
    so_path = jdir / f'{sym}.so'
    if not so_path.is_file():
        jdir.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()
        c_name, tmp_so = f'{sym}_{pid}.c', jdir / f'{sym}_{pid}.tmp.so'
        c_path = jdir / c_name
        try:
            f_named = ca.Function(sym, [fun.sx_in(i) for i in range(fun.n_in())],
                                  list(fun.call([fun.sx_in(i) for i in range(fun.n_in())])))
            cg = ca.CodeGenerator(c_name)
            cg.add(f_named)
            cg.generate(str(jdir) + '/')
            subprocess.run([_JIT_CC, opt, '-fPIC', '-shared', str(c_path), '-o', str(tmp_so), '-lm'],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.replace(tmp_so, so_path)
        finally:
            for p in (c_path, tmp_so):
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
    return _load_ext(sym, str(so_path))


def jit_batch(fun: ca.Function, *, opt: str = '-O3'):
    """Compile a CasADi SX Function into a disk-cached zero-copy ctypes C batch kernel (up to 130x faster than SX VM)."""
    hit = _BATCH_BY_ID.get(id(fun))
    if hit is not None and hit[0] is fun:
        return hit[1]
    n_in, n_out = fun.n_in(), fun.n_out()
    in_dims = [int(fun.size1_in(i) * fun.size2_in(i)) for i in range(n_in)]
    out_dims = [int(fun.size1_out(i) * fun.size2_out(i)) for i in range(n_out)]
    if not _jit_enabled('1'):
        def _sx_vm(*arrays):
            N = len(arrays[0])
            res = fun.map(N)(*(np.asarray(a, float).T for a in arrays))
            if n_out == 1:
                return np.asarray(res, float).T
            return tuple(np.asarray(r, float).T for r in res)
        _BATCH_BY_ID[id(fun)] = (fun, _sx_vm)
        return _sx_vm
    key = hashlib.sha256(f'{_CACHE_VER}:batchd:{_JIT_CC}:{opt}:{fun.serialize()}'.encode()).hexdigest()[:20]
    if key in _BATCH_CACHE:
        _BATCH_BY_ID[id(fun)] = (fun, _BATCH_CACHE[key])
        return _BATCH_CACHE[key]
    sym = f'bf_{key}'
    jdir = _jit_dir()
    so_path = jdir / f'{sym}.so'
    if not so_path.is_file():
        jdir.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()
        c_name, tmp_so = f'{sym}_{pid}.c', jdir / f'{sym}_{pid}.tmp.so'
        c_path = jdir / c_name
        try:
            xs = [fun.sx_in(i) for i in range(n_in)]
            f_named = ca.Function(sym, xs, [ca.densify(o) for o in fun.call(xs)])
            cg = ca.CodeGenerator(c_name)
            cg.add(f_named)
            cg.generate(str(jdir) + '/')
            in_args = ', '.join(f'const double* in{i}' for i in range(n_in))
            out_args = ', '.join(f'double* out{i}' for i in range(n_out))
            set_in = '\n    '.join(f'arg[{i}] = in{i} + (long)k * {in_dims[i]};' for i in range(n_in))
            set_out = '\n    '.join(f'res[{i}] = out{i} + (long)k * {out_dims[i]};' for i in range(n_out))
            wrapper = (
                f'\nvoid batch_{sym}(int N, {in_args}, {out_args}) {{\n'
                f'  const casadi_real* arg[{max(n_in, 1)}];\n'
                f'  casadi_real* res[{max(n_out, 1)}];\n'
                f'  for (int k = 0; k < N; ++k) {{\n'
                f'    {set_in}\n    {set_out}\n'
                f'    {sym}(arg, res, 0, 0, 0);\n'
                f'  }}\n}}\n'
            )
            with open(c_path, 'a', encoding='utf-8') as f:
                f.write(wrapper)
            subprocess.run([_JIT_CC, opt, '-march=native', '-fPIC', '-shared', str(c_path), '-o', str(tmp_so), '-lm'],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.replace(tmp_so, so_path)
        finally:
            for p in (c_path, tmp_so):
                if p.exists():
                    try:
                        p.unlink()
                    except OSError:
                        pass
    lib = ctypes.CDLL(str(so_path))
    cfn = getattr(lib, f'batch_{sym}')
    cfn.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * (n_in + n_out)
    cfn.restype = None

    def _call(*arrays):
        in_c = [np.ascontiguousarray(a, dtype=np.float64) for a in arrays]
        N = in_c[0].shape[0]
        outs = [np.empty((N, d), dtype=np.float64) for d in out_dims]
        cfn(N, *(a.ctypes.data for a in in_c), *(o.ctypes.data for o in outs))
        return outs[0] if n_out == 1 else tuple(outs)

    _call._lib = lib  # prevent dlclose
    _BATCH_CACHE[key] = _call
    _BATCH_BY_ID[id(fun)] = (fun, _call)
    return _call


def _try_load_disk_cache(key: str, jdir: Path) -> dict | None:
    so_path, meta_path = jdir / f'blk_{key}.so', jdir / f'blk_{key}.meta.npz'
    if not (so_path.is_file() and meta_path.is_file()):
        return None
    with np.load(meta_path, allow_pickle=False) as z:
        so = str(so_path)
        has_hv = bool(int(z['has_hv']))
        return dict(
            f=_load_ext(f'f_{key}', so),
            jv=_load_ext(f'jv_{key}', so),
            hv=_load_ext(f'hv_{key}', so) if has_hv else None,
            ng=int(z['ng']), ops=int(z['ops']),
            f_ops=int(z['f_ops']), jv_ops=int(z['jv_ops']), hv_ops=int(z['hv_ops']),
            jr=z['jr'].astype(int), jc=z['jc'].astype(int),
            hr=z['hr'].astype(int), hc=z['hc'].astype(int),
            compiled=True,
        )


class NLP:
    def __init__(self):
        self.nx = 0
        self.lbx, self.ubx, self.x0, self.blocks = [], [], [], []

    def var(self, *shape, lb=-np.inf, ub=np.inf):
        n = int(np.prod(shape))
        idx = np.arange(self.nx, self.nx + n).reshape(shape, order='F')
        self.nx += n
        self.lbx.append(np.broadcast_to(np.asarray(lb, float), shape).ravel(order='F'))
        self.ubx.append(np.broadcast_to(np.asarray(ub, float), shape).ravel(order='F'))
        self.x0.append(np.zeros(n))
        return idx

    def bound(self, idx, lb, ub):
        lbx, ubx = np.concatenate(self.lbx), np.concatenate(self.ubx)
        idx_arr = np.asarray(idx, dtype=int)
        lb_v = np.broadcast_to(np.asarray(lb, float), idx_arr.shape).ravel()
        ub_v = np.broadcast_to(np.asarray(ub, float), idx_arr.shape).ravel()
        flat = idx_arr.ravel()
        np.maximum.at(lbx, flat, lb_v)
        np.minimum.at(ubx, flat, ub_v)
        if np.any(lbx[flat] > ubx[flat] + 1e-12):
            bad = flat[lbx[flat] > ubx[flat] + 1e-12][:8].tolist()
            raise ValueError(f'Conflicting bounds on indices {bad}: lbx > ubx')
        self.lbx, self.ubx = [lbx], [ubx]

    def _args(self, args, params=None):
        args = [np.asarray(a) for a in args]
        p_raw = [np.asarray(p, float) for p in params] if params else []
        N = max([a.shape[1] for a in args if a.ndim == 2] + [p.shape[1] for p in p_raw if p.ndim == 2] or [1])
        cols = [a.reshape(-1, 1).repeat(N, 1) if a.ndim == 1 else a for a in args]
        idx = np.vstack(cols)
        assert all(len(set(idx[:, i])) == idx.shape[0] for i in range(N)), 'Duplicate variable indices within instance'
        syms = [ca.SX.sym(f'a{i}', c.shape[0]) for i, c in enumerate(cols)]
        if p_raw:
            p_cols = [p.reshape(-1, 1).repeat(N, 1) if p.ndim <= 1 else p for p in p_raw]
            p_mat = np.vstack(p_cols)
            p_syms = [ca.SX.sym(f'p{i}', c.shape[0]) for i, c in enumerate(p_cols)]
        else:
            p_mat, p_syms = None, []
        return idx, syms, p_mat, p_syms, N

    def subject_to(self, fun, args, params=None):
        idx, syms, p_mat, p_syms, N = self._args(args, params)
        exprs, lbs, ubs = [], [], []
        for part in fun(*syms, *p_syms):
            e = ca.vec(part[0])
            m = e.shape[0]
            keep = np.broadcast_to(np.asarray(part[3] if len(part) > 3 else True, bool), (N,))[None, :]
            col = lambda b: np.broadcast_to(np.asarray(b, float).reshape(-1, 1), (m, 1))
            exprs.append(e)
            lbs.append(np.where(keep, col(part[1]), -np.inf))
            ubs.append(np.where(keep, col(part[2]), np.inf))
        ins = [ca.vertcat(*syms)] + ([ca.vertcat(*p_syms)] if p_syms else [])
        self.blocks.append((ca.Function('blk', ins, [ca.vertcat(*exprs)]), idx, np.vstack(lbs), np.vstack(ubs), False, p_mat))

    def minimize(self, fun, args, params=None):
        idx, syms, p_mat, p_syms, N = self._args(args, params)
        ins = [ca.vertcat(*syms)] + ([ca.vertcat(*p_syms)] if p_syms else [])
        self.blocks.append((ca.Function('cost', ins, [fun(*syms, *p_syms)]), idx, None, None, True, p_mat))

    def solver(self, opts):
        use_jit = _jit_enabled('1')
        jit_opt = _env('JIT_OPT', 'auto')
        n_threads = int(_env('THREADS', str(min(8, os.cpu_count() or 1))))
        thr_min_ops = int(_env('THREAD_MIN_OPS', '100000'))
        jit_min_ops = int(_env('JIT_MIN_OPS', '8000'))
        jit_max_ops = int(_env('JIT_MAX_OPS', '2200000'))
        jdir = _jit_dir()
        nzv = lambda e: ca.vertcat(*e.nonzeros()) if e.nnz() else ca.SX(0, 1)
        domap = lambda fn, N, fn_ops, is_c=False: (
            fn.map(N, 'thread', min(n_threads, N))
            if (n_threads > 1 and N >= 4 and fn_ops * N >= (thr_min_ops * 12 if is_c else thr_min_ops))
            else fn.map(N)
        )

        uniq, block_keys = {}, []
        for fun, idx, lb, ub, cost, p_mat in self.blocks:
            ser = fun.serialize()
            nz, N = idx.shape
            n_p = 0 if p_mat is None else int(p_mat.shape[0])
            key = hashlib.sha256(f'{_CACHE_VER}:{_JIT_CC}:{jit_opt}:{ser}'.encode()).hexdigest()[:20]
            block_keys.append(key)
            if key not in uniq:
                cached = _DIFF_CACHE.get(key)
                if cached is None and use_jit:
                    cached = _try_load_disk_cache(key, jdir)
                    if cached is not None:
                        _DIFF_CACHE[key] = cached
                if cached is not None:
                    uniq[key] = {**cached, 'max_N': N}
                else:
                    zs = ca.SX.sym('z', nz)
                    if n_p > 0:
                        ps = ca.SX.sym('p', n_p)
                        gs = fun(zs, ps)
                        in_base = [zs, ps]
                    else:
                        gs = fun(zs)
                        in_base = [zs]
                    ng = gs.shape[0]
                    f_fn = ca.Function(f'f_{key}', in_base, [gs])
                    Js = ca.jacobian(gs, zs)
                    jv_fn = ca.Function(f'jv_{key}', in_base, [nzv(Js)])
                    jr, jc = (np.array(a, int) for a in Js.sparsity().get_triplet())
                    ls = ca.SX.sym('l', ng)
                    Hs = ca.triu(ca.hessian(ca.dot(ls, gs), zs)[0])
                    hv_fn = ca.Function(f'hv_{key}', [*in_base, ls], [nzv(Hs)]) if Hs.nnz() else None
                    hr, hc = (np.array(a, int) for a in Hs.sparsity().get_triplet()) if Hs.nnz() else (np.zeros(0, int), np.zeros(0, int))
                    f_ops, jv_ops = int(f_fn.n_instructions()), int(jv_fn.n_instructions())
                    hv_ops = int(hv_fn.n_instructions()) if hv_fn is not None else 0
                    ops = f_ops + jv_ops + hv_ops
                    entry = dict(f=f_fn, jv=jv_fn, hv=hv_fn, ng=ng, jr=jr, jc=jc, hr=hr, hc=hc,
                                 f_ops=f_ops, jv_ops=jv_ops, hv_ops=hv_ops, ops=ops, compiled=False)
                    _DIFF_CACHE[key] = entry
                    uniq[key] = {**entry, 'max_N': N}
            else:
                uniq[key]['max_N'] = max(uniq[key]['max_N'], N)

        if use_jit:
            jobs = []
            for k, u in uniq.items():
                if not u.get('compiled') and jit_min_ops <= u['ops'] <= jit_max_ops and (u['max_N'] >= 2 or u['ops'] >= 25000):
                    if jit_opt == 'auto':
                        opt_k = '-O2' if u['ops'] <= 30000 else ('-O1' if u['ops'] <= 120000 else '-O0')
                    else:
                        opt_k = jit_opt
                    jobs.append((k, u['f'], u['jv'], u['hv'], u, _JIT_CC, opt_k, jdir))
            if jobs:
                if len(jobs) > 1 and n_threads > 1:
                    with ThreadPoolExecutor(max_workers=min(len(jobs), n_threads)) as ex:
                        list(ex.map(_compile_block, jobs))
                else:
                    for job in jobs:
                        _compile_block(job)
                for k, *_ in jobs:
                    so = str(jdir / f'blk_{k}.so')
                    u = uniq[k]
                    u['f'] = _load_ext(f'f_{k}', so)
                    u['jv'] = _load_ext(f'jv_{k}', so)
                    if u['hv'] is not None:
                        u['hv'] = _load_ext(f'hv_{k}', so)
                    u['compiled'] = True
                    _DIFF_CACHE[k] = {kk: vv for kk, vv in u.items() if kk != 'max_N'}

        x, lam_f = ca.MX.sym('x', self.nx), ca.MX.sym('lam_f')
        nrow, g, lbg, ubg, J, H, grad, f_val, pending, g_slices = 0, [], [], [], [], [], [], 0, [], []
        inst = lambda loc, idx: idx[np.asarray(loc, int)[:, None], np.arange(idx.shape[1])[None, :]]
        for key, (fun, idx, lb, ub, cost, p_mat) in zip(block_keys, self.blocks):
            u = uniq[key]
            nz, N = idx.shape
            ng = u['ng']
            z = ca.reshape(x[idx.ravel(order='F')], nz, N)
            pm = ca.DM(p_mat) if p_mat is not None else None
            call_args = (z, pm) if pm is not None else (z,)
            is_c = bool(u.get('compiled'))
            jv = ca.vec(domap(u['jv'], N, u['jv_ops'], is_c)(*call_args))
            if cost:
                f_val += ca.sum2(domap(u['f'], N, u['f_ops'], is_c)(*call_args))
                grad.append((inst(u['jc'], idx).T.ravel(), np.zeros(u['jc'].size * N, int), jv))
                rows = None
            else:
                keep = (np.isfinite(lb) | np.isfinite(ub))
                rows = np.full((ng, N), -1)
                rows.T[keep.T] = nrow + np.arange(keep.sum())
                sel = np.where(keep.T.ravel())[0]
                g.append(ca.vec(domap(u['f'], N, u['f_ops'], is_c)(*call_args))[sel.tolist()])
                lbg.append(lb.T.ravel()[sel])
                ubg.append(ub.T.ravel()[sel])
                g_slices.append((key, nrow, nrow + sel.size))
                nrow += sel.size
                gr = inst(u['jr'], rows).T.ravel()
                m = np.where(gr >= 0)[0]
                J.append((gr[m], inst(u['jc'], idx).T.ravel()[m], jv[m.tolist()]))
            if u['hv'] is not None:
                gi, gj = inst(u['hr'], idx).T.ravel(), inst(u['hc'], idx).T.ravel()
                pending.append((u['hv'], u['hv_ops'], is_c, call_args, rows, ng, N, np.minimum(gi, gj), np.maximum(gi, gj)))
        lam_g = ca.MX.sym('lam_g', nrow)
        lam_ext = ca.vertcat(lam_g, 0)
        for hv, hv_ops, is_c, call_args, rows, ng, N, a, b in pending:
            L = ca.repmat(lam_f, ng, N) if rows is None else ca.reshape(
                lam_ext[np.where(rows >= 0, rows, nrow).ravel(order='F').tolist()], ng, N)
            H.append((a, b, ca.vec(domap(hv, N, hv_ops, is_c)(*call_args, L))))

        def scatter(parts, shape):
            if not parts:
                return ca.MX(ca.Sparsity(shape[0], shape[1]))
            r_, c_ = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
            sp, mp = ca.Sparsity.triplet(shape[0], shape[1], r_.tolist(), c_.tolist(), True)
            S = ca.DM(ca.Sparsity.triplet(sp.nnz(), r_.size, list(mp), list(range(r_.size))), 1.)
            return ca.MX(sp, ca.mtimes(S, ca.vertcat(*[p[2] for p in parts])))

        g = ca.vertcat(*g) if g else ca.MX(0, 1)
        p = ca.MX.sym('p', 0)
        jg_mx = scatter(J, (nrow, self.nx))
        gf_mx = ca.densify(scatter(grad, (self.nx, 1)))
        hl_mx = scatter(H, (self.nx, self.nx))
        grad_gamma = lam_f * gf_mx + (ca.mtimes(jg_mx.T, lam_g) if nrow > 0 else ca.MX.zeros(self.nx, 1))
        self.callbacks = dict(
            jac_g=ca.Function('nlp_jac_g', [x, p], [g, jg_mx], ['x', 'p'], ['g', 'jac_g_x']),
            grad_f=ca.Function('nlp_grad_f', [x, p], [f_val, gf_mx], ['x', 'p'], ['f', 'grad_f_x']),
            hess_lag=ca.Function('nlp_hess_l', [x, p, lam_f, lam_g], [hl_mx], ['x', 'p', 'lam_f', 'lam_g'], ['triu_hess_gamma_x_x']),
        )
        cache_opts = dict(opts.get('cache', {}))
        cache_opts['nlp_grad'] = ca.Function(
            'nlp_grad', [x, p, lam_f, lam_g], [f_val, g, grad_gamma, ca.MX(0, 1)],
            ['x', 'p', 'lam_f', 'lam_g'], ['f', 'g', 'grad_gamma_x', 'grad_gamma_p'],
        )
        opts = dict(opts, **self.callbacks, cache=cache_opts)
        env_ls = _env('LINEAR_SOLVER', '')
        if env_ls and 'ipopt.linear_solver' not in opts:
            opts['ipopt.linear_solver'] = env_ls
        self.lbg = np.concatenate(lbg) if lbg else np.zeros(0)
        self.ubg = np.concatenate(ubg) if ubg else np.zeros(0)
        self.block_g_slices = g_slices
        return ca.nlpsol('nlp', 'ipopt', {'x': x, 'f': f_val, 'g': g}, opts)

    def solve(self, solver, x0, *, lam_x0=None, lam_g0=None):
        lbx, ubx = np.concatenate(self.lbx), np.concatenate(self.ubx)
        kw = dict(x0=np.clip(x0, lbx, ubx), lbx=lbx, ubx=ubx, lbg=self.lbg, ubg=self.ubg)
        if lam_x0 is not None:
            kw['lam_x0'] = lam_x0
        if lam_g0 is not None:
            kw['lam_g0'] = lam_g0
        return solver(**kw)
