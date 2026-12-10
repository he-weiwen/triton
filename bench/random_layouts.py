"""Random linear layouts with (w, z): run reduces on this machine's GPU and save raw result bits.  usage: rl.py TAG"""
import random, sys, torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _sub(a, b):
    return a - b


@gluon.jit
def _mul(a, b):
    return a * b


@gluon.jit
def k(x_ptr, y_ptr, c_ptr, shape: gl.constexpr, L: gl.constexpr, AX: gl.constexpr, OP: gl.constexpr):
    o0 = gl.arange(0, shape[0], layout=gl.SliceLayout(1, L))[:, None]
    o1 = gl.arange(0, shape[1], layout=gl.SliceLayout(0, L))[None, :]
    x = gl.load(x_ptr + o0 * shape[1] + o1)
    oy = gl.arange(0, shape[1 - AX], layout=gl.SliceLayout(AX, L))
    if OP == 'sum':
        y = gl.sum(x, axis=AX)
    elif OP == 'max':
        y = gl.max(x, axis=AX)
    elif OP == 'sub':
        y = gl.reduce(x, AX, _sub)
    else:
        y = gl.reduce(x, AX, _mul) + gl.load(c_ptr + oy)
    gl.store(y_ptr + oy, y)


def layout(rng, w, lane_axis, zero_lanes, axis):
    """w axis bases on warps, lane_axis axis bases on lanes, zero_lanes zero lane bases; everything else random."""
    other = 1 - axis
    n_reg = rng.randint(0, 2); reg_dims = [rng.choice([axis, other]) for _ in range(n_reg)]
    lane_dims = [axis] * lane_axis + [None] * zero_lanes; lane_dims += [other] * (5 - len(lane_dims)); rng.shuffle(lane_dims)
    warp_dims = [axis] * w + [other] * rng.randint(0, 3 - w); rng.shuffle(warp_dims)
    slots = [('reg', d) for d in reg_dims] + [('lane', d) for d in lane_dims] + [('warp', d) for d in warp_dims]
    nbits = [sum(d == dim for _, d in slots) for dim in (0, 1)]
    bits = [rng.sample(range(nbits[dim]), nbits[dim]) for dim in (0, 1)]      # which bit of the dim each slot gets: random
    out = {'reg': [], 'lane': [], 'warp': []}
    for kind, d in slots:
        v = [0, 0]
        if d is not None: v[d] = 1 << bits[d].pop()
        out[kind].append(v)
    shape = (1 << nbits[0], 1 << nbits[1])
    return gl.DistributedLinearLayout(out["reg"], out["lane"], out["warp"], [], list(shape)), shape, 1 << len(warp_dims)


CASES = [('w1z0', 1, 0, 0), ('w2z1_zero_lane', 2, 0, 1), ('w2z1_axis_lane', 2, 1, 0), ('w2z0', 2, 0, 0)]
tag = sys.argv[1]; fus = '--fusion' in sys.argv
out = {}
for name, w, la, zl in CASES:
    for i in range(6 if name == 'w2z0' else 24):
        rng = random.Random(f'{name}{i}'); axis = rng.randint(0, 1)
        L, shape, nw = layout(rng, w, la, zl, axis)
        g = torch.Generator().manual_seed(i * 7 + w)
        n = shape[1 - axis]
        for op in ('sum', 'sub', 'max', 'muladd'):
            if op == 'max':        # signed zeros and ties
                x = torch.randint(0, 3, shape, generator=g).float() * 0.0 * torch.where(torch.rand(shape, generator=g) < 0.5, -1.0, 1.0)
                x = torch.where(torch.rand(shape, generator=g) < 0.15, -torch.rand(shape, generator=g), x)
            elif op == 'muladd':
                x = 0.5 + torch.rand(shape, generator=g)
            else:
                x = torch.randn(shape, generator=g) * 3
            x = x.float().cuda(); c = torch.randn(n, generator=g).float().cuda(); y = torch.zeros(n, device='cuda')
            kw = dict(enable_fp_fusion=True) if fus else {}
            k[(1, )](x, y, c, shape, L, axis, op, num_warps=nw, **kw)
            out[(name, i, op)] = y.cpu().view(torch.int32).clone()
torch.save(out, f'out_{tag}.pt'); print(len(out), 'results', tag)
