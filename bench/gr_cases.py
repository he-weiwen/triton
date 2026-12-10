"""Full-factorial reduce benchmark, upstream vs branch.

axes: (w, z) in SHAPES; the w axis bases all on warps or all on CTAs; the reduced dimension is the slow (dim 0) or the fast (dim 1) one;
(element type, combiner) one per class of combiners with an identical change; R values per thread.
slow: BlockedLayout([1, R], [2^z, 32 >> z], [warps, 1], [1, 0]), fast: BlockedLayout([R, 1], [32 >> z, 2^z], [1, warps], [1, 0]);
with CTAs, cga_layout puts the 2^w CTAs along the reduced dimension.  Exactly one tile; every block (cluster) reads the same x and
writes the first 32 results to its own row of y."""
import functools
import torch
EXTRA = 32
THREADS = 1 << 20
SHAPES = ((1, 0), (2, 0), (2, 1))
SRC = ('warp', 'cta')
ORI = ('slow', 'fast')
RS = (1, 2, 4, 8, 16, 64)
TC = [('int8', 'xor'), ('int8', 'and'), ('int8', 'max'), ('int8', 'mul'), ('int8', 'argmax'), ('int8', 'any'), ('int8', 'all'),
      ('int16', 'xor'), ('int16', 'max'), ('int16', 'mul'), ('int16', 'argmax'),
      ('int32', 'xor'), ('int32', 'argmax'), ('int64', 'xor'), ('int64', 'argmax'),
      ('float16', 'sum'), ('float16', 'max'), ('float16', 'argmax'),
      ('float32', 'sum'), ('float32', 'max'), ('float32', 'argmax'),
      ('float64', 'sum'), ('float64', 'argmax')]
GRID = [(w, z, src, ori, dt, op, R) for (w, z) in SHAPES for src in SRC for ori in ORI for (dt, op) in TC for R in RS]
# controls: shapes for which the PR does not change the lowering (w = 3: two conversions in both builds; z >= w: one conversion in both)
CTRL_SHAPES = ((3, 0), (2, 2))
CONTROL = [(w, z, 'warp', ori, dt, op, R) for (w, z) in CTRL_SHAPES for ori in ORI for (dt, op) in TC for R in (4, 16)]
# broadcasting: the tensor is half a tile along the retained dimension ('half_other') or along the reduced one ('half_axis')
BRO_TC = [('float32', 'sum'), ('float16', 'sum'), ('int32', 'xor'), ('int8', 'mul')]
BROADCAST = [(w, z, 'warp', ori, dt, op, R, var) for (w, z) in SHAPES for ori in ORI for (dt, op) in BRO_TC for R in (4, 16) for var in ('half_other', 'half_axis')]
ALL = GRID + CONTROL + BROADCAST


def name(c):
    w, z, src, ori, dt, op, R = c[:7]
    return f'g_w{w}z{z}_{src}_{ori}_{dt}_{op}_R{R}' + (f'_{c[7]}' if len(c) > 7 else '')


def geom(c):
    w, z, src, ori, dt, op, R = c[:7]
    var = c[7] if len(c) > 7 else 'tile'
    nw, nc = (1 << w, 1) if src == 'warp' else (1, 1 << w)
    M, N = 1 << (z + w), R * (32 >> z)          # M along the reduced dimension, N results
    if var == 'half_other': N //= 2
    if var == 'half_axis': M //= 2
    if ori == 'slow':
        g = dict(shape=(M, N), ax=0, spt=[1, R], tpw=[1 << z, 32 >> z], wpc=[nw, 1], cga=[[1 << i, 0] for i in range(w)])
    else:
        g = dict(shape=(N, M), ax=1, spt=[R, 1], tpw=[32 >> z, 1 << z], wpc=[1, nw], cga=[[0, 1 << i] for i in range(w)])
    if src == 'warp': g['cga'] = None
    return dict(g, nout=N, nw=nw, nc=nc)


def args(c, iters):
    dt = c[4]
    g = geom(c)
    torch.manual_seed(1)
    t = getattr(torch, dt)
    x = torch.randint(0, 4, g['shape'], device='cuda').to(t); G = THREADS // (32 * g['nw'] * g['nc'])
    y = torch.zeros(G, 32, device='cuda', dtype=t)
    return dict(grid=(G, ), args=[x, y, iters], nw=g['nw'], nc=g['nc'], outs=[1])


def ref(c, x):
    """result of one iteration starting from acc = 0"""
    dt, op = c[4], c[5]
    ax = geom(c)['ax']
    red = lambda f: functools.reduce(f, x.unbind(ax))
    if op == 'sum': return x.sum(ax).to(x.dtype)
    if op == 'max': return x.max(ax).values
    if op == 'xor': return red(torch.bitwise_xor)
    if op == 'and': return red(torch.bitwise_and)
    if op == 'mul': return red(torch.mul)
    if op == 'any': return (x != 0).any(ax).to(x.dtype)
    if op == 'all': return (x != 0).all(ax).to(x.dtype)
    v = x.max(ax, keepdim=True).values                      # argmax: ties go to the larger index
    idx = torch.arange(x.shape[ax], device=x.device).reshape([-1, 1] if ax == 0 else [1, -1]).expand_as(x)
    j = torch.where(x == v, idx, torch.full_like(idx, -1)).max(ax).values
    v = v.squeeze(ax)
    return (v + j.to(x.dtype)) if dt.startswith('float') else (v ^ j.to(x.dtype))
