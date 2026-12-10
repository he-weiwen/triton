"""Compile the benchmark kernels with the Triton that is first on PYTHONPATH, for sm_$ARCH, without launching them.
For each config writes OUT/<name>_i<iters>__<TAG>.{cubin,ptx,json}; the json holds what launcher.py needs.

usage: ARCH=100 [PART=i/n] [ONLY=configs.json] gr_compile.py TAG OUT      (TAG is 'base' for upstream, 'new' for the PR)"""
import json, os, re, sys
import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.driver import CudaDriver
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gr_cases as gc

ARCH = int(os.environ.get('ARCH', '100'))
CudaDriver.get_current_target = lambda self: GPUTarget('cuda', ARCH, 32)
COUNT = dict(bar=r'bar\.sync', shfl=r'shfl\.sync', st=r'st\.(?:volatile\.)?shared|stmatrix', ld=r'ld\.(?:volatile\.)?shared|ldmatrix')


def emit(out, stem, ck, kfn_args, c, extra):
    md = ck.metadata
    plan = []
    for (pname, ty), a in zip(ck.src.signature.items(), kfn_args):
        if ty == 'constexpr': continue
        plan.append(['ptr', next(i for i, b in enumerate(kfn_args) if b is a)] if ty.startswith('*') else [ty, a])
    ptx = ck.asm['ptx']
    meta = dict(name=md.name, shared=md.shared, num_warps=md.num_warps, num_ctas=getattr(md, 'num_ctas', 1),
                global_scratch_size=md.global_scratch_size, global_scratch_align=md.global_scratch_align, profile_scratch_size=md.profile_scratch_size,
                launch_pdl=bool(getattr(md, 'launch_pdl', False)), launch_cooperative_grid=bool(getattr(md, 'launch_cooperative_grid', False)),
                plan=plan, grid=list(c['grid']), outs=c['outs'], arch=ARCH,
                counts={k: len(re.findall(r'^\s+(?:@!?%\w+\s+)?(?:' + v + ')', ptx, re.M)) for k, v in COUNT.items()}, **extra)
    open(f'{out}/{stem}.cubin', 'wb').write(ck.asm['cubin']); open(f'{out}/{stem}.ptx', 'w').write(ptx)
    json.dump(meta, open(f'{out}/{stem}.json', 'w'))
    return meta


@gluon.jit
def c_or(a, b):
    return a | b


@gluon.jit
def c_and(a, b):
    return a & b


@gluon.jit
def c_mul(a, b):
    return a * b


@gluon.jit
def c_argmax(av, ai, bv, bi):
    gt = (av > bv) | ((av == bv) & (ai > bi))      # ties go to the larger index, so the combiner is commutative
    return gl.where(gt, av, bv), gl.where(gt, ai, bi)


@gluon.jit
def k(x_ptr, y_ptr, iters, S0: gl.constexpr, S1: gl.constexpr, NOUT: gl.constexpr, L: gl.constexpr, AX: gl.constexpr, OP: gl.constexpr, FLT: gl.constexpr):
    o0 = gl.arange(0, S0, layout=gl.SliceLayout(1, L))[:, None]
    o1 = gl.arange(0, S1, layout=gl.SliceLayout(0, L))[None, :]
    x = gl.load(x_ptr + o0 * S1 + o1)
    acc = gl.zeros([NOUT], x.dtype, gl.SliceLayout(AX, L))
    for i in range(iters):
        if AX == 0:
            a = acc[None, :]
        else:
            a = acc[:, None]
        if FLT:
            v = x + a * 0.25
            if OP == 'sum':
                acc = acc * 0.5 + gl.sum(v, axis=AX)
            elif OP == 'max':
                acc = acc * 0.5 + gl.max(v, axis=AX).to(x.dtype)
            else:
                if AX == 0:
                    idx = o0 + gl.zeros_like(x).to(gl.int32)
                else:
                    idx = o1 + gl.zeros_like(x).to(gl.int32)
                r, j = gl.reduce((v, idx), AX, c_argmax)
                acc = acc * 0.5 + r + j.to(x.dtype)
        else:
            v = x + a
            if OP == 'xor':
                acc = acc ^ gl.xor_sum(v, axis=AX)
            elif OP == 'max':
                acc = acc ^ gl.max(v, axis=AX).to(x.dtype)
            elif OP == 'and':
                acc = acc ^ gl.reduce(v, AX, c_and)
            elif OP == 'mul':
                acc = acc ^ gl.reduce(v, AX, c_mul)
            elif OP == 'any':
                acc = acc ^ gl.reduce(v != 0, AX, c_or).to(x.dtype)
            elif OP == 'all':
                acc = acc ^ gl.reduce(v != 0, AX, c_and).to(x.dtype)
            else:
                if AX == 0:
                    idx = o0 + gl.zeros_like(x).to(gl.int32)
                else:
                    idx = o1 + gl.zeros_like(x).to(gl.int32)
                r, j = gl.reduce((v, idx), AX, c_argmax)
                acc = acc ^ r ^ j.to(x.dtype)
    cols = gl.arange(0, NOUT, layout=gl.SliceLayout(AX, L))
    gl.store(y_ptr + gl.program_id(0) * 32 + cols, acc, mask=cols < 32)


tag, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
conf = gc.ALL
if os.environ.get('ONLY'): conf = [tuple(c) for c in json.load(open(os.environ['ONLY']))]
if os.environ.get('PART'):
    i, n = map(int, os.environ['PART'].split('/')); conf = conf[i::n]
for c in conf:
    dt, op = c[4], c[5]
    nm = gc.name(c)
    if os.path.exists(f'{out}/{nm}_i{1 + gc.EXTRA}__{tag}.json'): continue
    try:
        g = gc.geom(c)
        L = gl.BlockedLayout(g['spt'], g['tpw'], g['wpc'], [1, 0], g['cga']) if g['cga'] else gl.BlockedLayout(g['spt'], g['tpw'], g['wpc'], [1, 0])
        for iters in (1, 1 + gc.EXTRA):
            a = gc.args(c, iters); full = a['args'] + [g['shape'][0], g['shape'][1], g['nout'], L, g['ax'], op, dt.startswith('float')]
            kw = dict(num_warps=g['nw'], num_ctas=g['nc']) if g['nc'] > 1 else dict(num_warps=g['nw'])
            ck = k.warmup(*full, grid=a['grid'], **kw)
            m = emit(out, f'{nm}_i{iters}__{tag}', ck, full, a, dict(case='grid', iters=iters, tag=tag, conf=list(c)))
        print(f'{nm} {tag}: ctas {m["num_ctas"]} {m["counts"]}', flush=True)
    except Exception as e:  # noqa: BLE001
        print(f'ERROR {nm} {tag}: {type(e).__name__}: {str(e)[:300]}', flush=True)
