"""Launch precompiled Triton cubins through the CUDA driver API and time them.  Needs torch and libcuda, not Triton.

usage: launcher.py DIR TAG_A TAG_B OUT.jsonl [--check-ref] [--kernels] [--sweep] [--rounds N] [--only substr]
  --kernels    the corpus kernels: outputs of A and B compared on fresh inputs, then A / B timed alternately
  --sweep      the single-reduce sweep: per configuration the whole kernel (iters = 1) and one more reduce
  --check-ref  compare each tag's output with the .ref.pt written by `compile_local.py --ref` (local validation)"""
import ctypes, glob, json, os, statistics, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cases

torch.cuda.init(); torch.zeros(1, device='cuda')          # the context has to exist before cuModuleLoadData
cuda = ctypes.CDLL('libcuda.so.1')
cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
cuda.cuLaunchKernel.argtypes = [ctypes.c_void_p] + [ctypes.c_uint] * 7 + [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]


class LaunchAttr(ctypes.Structure):          # CUlaunchAttribute: 4-byte id, 4 bytes of padding, 64-byte value union
    _fields_ = [('id', ctypes.c_int), ('pad', ctypes.c_char * 4), ('value', ctypes.c_uint * 16)]


class LaunchConfig(ctypes.Structure):        # CUlaunchConfig
    _fields_ = [('gridDimX', ctypes.c_uint), ('gridDimY', ctypes.c_uint), ('gridDimZ', ctypes.c_uint), ('blockDimX', ctypes.c_uint), ('blockDimY', ctypes.c_uint),
                ('blockDimZ', ctypes.c_uint), ('sharedMemBytes', ctypes.c_uint), ('hStream', ctypes.c_void_p), ('attrs', ctypes.POINTER(LaunchAttr)), ('numAttrs', ctypes.c_uint)]


assert ctypes.sizeof(LaunchAttr) == 72
cuda.cuLaunchKernelEx.argtypes = [ctypes.POINTER(LaunchConfig), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
CLUSTER_DIMENSION, CLUSTER_SCHEDULING_POLICY_PREFERENCE, POLICY_SPREAD = 4, 5, 1
CT = dict(i32=ctypes.c_int32, i64=ctypes.c_int64, u32=ctypes.c_uint32, u64=ctypes.c_uint64, fp32=ctypes.c_float, fp64=ctypes.c_double,
          i8=ctypes.c_int8, i16=ctypes.c_int16, u8=ctypes.c_uint8, u16=ctypes.c_uint16, i1=ctypes.c_bool)


def ck(r, what):
    if r != 0: raise RuntimeError(f'{what} failed with CUDA error {r}')


class Kernel:
    def __init__(self, stem):
        self.meta = m = json.load(open(stem + '.json'))
        assert not m['launch_pdl'] and not m['launch_cooperative_grid'] and m['profile_scratch_size'] == 0, m
        self.cubin = open(stem + '.cubin', 'rb').read()
        self.mod, self.fn = ctypes.c_void_p(), ctypes.c_void_p()
        ck(cuda.cuModuleLoadData(ctypes.byref(self.mod), self.cubin), 'cuModuleLoadData')
        ck(cuda.cuModuleGetFunction(ctypes.byref(self.fn), self.mod, m['name'].encode()), 'cuModuleGetFunction')

    def bind(self, args, grid=None):
        """Fix the arguments; returns a zero-argument launch function."""
        m = self.meta; g = list(grid or m['grid']) + [1, 1]
        vals = []
        for kind, v in m['plan']:
            vals.append(ctypes.c_void_p(args[v].data_ptr()) if kind == 'ptr' else CT[kind](v))
        nblk = g[0] * g[1] * g[2]
        self.scratch = torch.zeros(max(1, nblk * m['global_scratch_size']), dtype=torch.uint8, device='cuda') if m['global_scratch_size'] else None
        vals.append(ctypes.c_void_p(self.scratch.data_ptr() if self.scratch is not None else 0)); vals.append(ctypes.c_void_p(0))
        self.vals = vals
        params = (ctypes.c_void_p * len(vals))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in vals])
        fn, f = self.fn, cuda.cuLaunchKernel
        a = (g[0], g[1], g[2], 32 * m['num_warps'], 1, 1, m['shared'], None, params, None)

        def launch():
            r = f(fn, *a)
            if r: raise RuntimeError(f'cuLaunchKernel failed with CUDA error {r}')
        nc = m['num_ctas']
        if nc == 1 and not os.environ.get('LAUNCH_EX'): return launch
        # same launch as Triton's driver.c: the grid counts clusters, each cluster is (num_ctas, 1, 1) blocks, spread over SMs
        attrs = (LaunchAttr * 2)(); n = 0
        if nc != 1:
            attrs[0].id = CLUSTER_DIMENSION; attrs[0].value[0], attrs[0].value[1], attrs[0].value[2] = nc, 1, 1
            attrs[1].id = CLUSTER_SCHEDULING_POLICY_PREFERENCE; attrs[1].value[0] = POLICY_SPREAD; n = 2
        cfg = LaunchConfig(g[0] * nc, g[1], g[2], 32 * m['num_warps'], 1, 1, m['shared'], None, attrs, n)
        self.cfg, self.attrs = cfg, attrs; fex, pc = cuda.cuLaunchKernelEx, ctypes.byref(cfg)

        def launch_ex():
            r = fex(pc, fn, params, None)
            if r: raise RuntimeError(f'cuLaunchKernelEx failed with CUDA error {r}')
        return launch_ex


def sync(): torch.cuda.synchronize()


def time_ab(launches, rounds, target=0.02):
    """launches: {tag: fn}.  Alternating samples; returns {tag: [us per launch]} and the fraction of time the GPU was still busy."""
    K, busy = {}, {}
    for t, fn in launches.items():
        for _ in range(3): fn()
        sync(); t0 = time.perf_counter(); fn(); sync(); one = time.perf_counter() - t0
        n = max(1, min(int(0.05 / one), 20000))      # a fixed number of launches: queueing for 0.05 s piles up thousands of long kernels
        sync(); t0 = time.perf_counter()
        for _ in range(n): fn()
        t1 = time.perf_counter(); sync(); t2 = time.perf_counter()
        K[t] = max(2, int(target / ((t2 - t0) / n))); busy[t] = (t2 - t1) / (t2 - t0)
    out = {t: [] for t in launches}; tags = list(launches)
    for r in range(rounds):
        for t in (tags if r % 2 == 0 else tags[::-1]):
            fn, k = launches[t], K[t]
            sync(); t0 = time.perf_counter()
            for _ in range(k): fn()
            sync(); out[t].append((time.perf_counter() - t0) / k * 1e6)
    return out, busy


def rel(a, b):
    return max(((x - y).abs().max() / x.abs().max().clamp_min(1e-30)).item() if x.numel() else 0.0 for x, y in zip(a, b))


if __name__ == '__main__':
    d, ta, tb, outp = sys.argv[1:5]; rest = sys.argv[5:]
    tags = [ta] + tb.split(',')        # several builds can be compared with the first one
    tb = tags[1]
    rounds = int(rest[rest.index('--rounds') + 1]) if '--rounds' in rest else 20
    only = rest[rest.index('--only') + 1] if '--only' in rest else ''
    emit = lambda rec: (open(outp, 'a').write(json.dumps(rec) + '\n'), print(json.dumps(rec), flush=True))
    gpu = torch.cuda.get_device_name(0)
    if '--kernels' in rest:
        stems = sorted({os.path.basename(f).rsplit('__', 1)[0] for f in glob.glob(f'{d}/*__{ta}.json') if not os.path.basename(f).startswith('sweep')})
        for stem in stems:
            if only and not any(o in stem for o in only.split(',')): continue
            name, size = stem.split('__')
            try:
                ks = {t: Kernel(f'{d}/{stem}__{t}') for t in tags}
                first = {}
                for t in tags:                                      # fresh inputs for each build's first launch
                    torch.manual_seed(0); c = cases.CASES[name](size)
                    ks[t].bind(c['args'], c['grid'])(); sync()
                    first[t] = [c['args'][i].float().cpu() for i in c['outs']]
                    if t != tags[-1]: del c; torch.cuda.empty_cache()
                rec = dict(kind='kernel', case=name, size=size, gpu=gpu, desc=c['desc'], out_rel_diff=max(rel(first[ta], first[t]) for t in tags[1:]), racy=name in cases.RACY,
                           counts={t: ks[t].meta['counts'] for t in ks}, same_ptx=ks[ta].meta['ptx_hash'] == ks[tb].meta['ptx_hash'])
                if '--check-ref' in rest:
                    rec['ref_rel_diff'] = {t: rel(torch.load(f'{d}/{stem}__{t}.ref.pt'), first[t]) for t in ks}
                times, busy = time_ab({t: ks[t].bind(c['args'], c['grid']) for t in ks}, rounds)
                rec.update(us={t: statistics.median(v) for t, v in times.items()}, lo={t: min(v) for t, v in times.items()}, hi={t: max(v) for t, v in times.items()},
                           ratio=statistics.median(times[tb]) / statistics.median(times[ta]), busy=busy,
                           ratios={t: statistics.median(times[t]) / statistics.median(times[ta]) for t in tags[1:]})
            except Exception as e:  # noqa: BLE001
                rec = dict(kind='kernel', case=name, size=size, error=f'{type(e).__name__}: {e}'[:300])
            emit(rec); c = ks = None; torch.cuda.empty_cache()
    if '--sweep' in rest:
        for cf in cases.sweep_configs():
            if only and only not in f"sweep{cf['ci']:02d}": continue
            try:
                rec = dict(kind='sweep', gpu=gpu, **cf, d=cf['w'] - cf['la']); t = {}
                for iters in (1, 1 + cases.SWEEP_EXTRA):
                    c = cases.sweep_args(cf, iters); x, y = c['args'][0], c['args'][1]
                    ks = {tg: Kernel(f"{d}/sweep{cf['ci']:02d}_i{iters}__{tg}") for tg in (ta, tb)}
                    fns = {tg: ks[tg].bind(c['args'], c['grid']) for tg in ks}
                    res = {}
                    for tg in ks:
                        y.zero_(); fns[tg](); sync(); res[tg] = y.clone()
                    if iters == 1:
                        rec['correct'] = bool(all((res[tg] == x.sum(0)).all().item() for tg in ks))
                        rec['counts'] = {tg: ks[tg].meta['counts'] for tg in ks}
                        if '--check-ref' in rest:
                            rec['ref_rel_diff'] = {tg: rel(torch.load(f"{d}/sweep{cf['ci']:02d}_i1__{tg}.ref.pt"), [res[tg].cpu()]) for tg in ks}
                    else:
                        rec['agree65'] = rel([res[ta]], [res[tb]])
                    times, busy = time_ab(fns, max(6, rounds // 2))
                    t[iters] = {tg: statistics.median(v) for tg, v in times.items()}
                    if iters == 1: rec['busy'] = busy
                rec['one_us'] = t[1]
                rec['per_reduce_us'] = {tg: (t[1 + cases.SWEEP_EXTRA][tg] - t[1][tg]) / cases.SWEEP_EXTRA for tg in t[1]}
            except Exception as e:  # noqa: BLE001
                rec = dict(kind='sweep', ci=cf['ci'], error=f'{type(e).__name__}: {e}'[:300])
            emit(rec)
    emit(dict(kind='done', gpu=gpu))
