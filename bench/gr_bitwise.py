"""Are the results of the two builds bit-identical on random floating-point inputs?  usage: gr_bitwise.py DIR OUT.jsonl"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import launcher as la_, gr_cases as gc
d, outp = sys.argv[1], sys.argv[2]
conf = [c for c in gc.GRID + gc.CONTROL if c[4].startswith('float') and c[5] == 'sum']
if os.environ.get('SHAPE'): conf = [c for c in conf if c in gc.GRID and f'{c[0]},{c[1]}' == os.environ['SHAPE']]
for c in conf:
    rec = dict(conf=list(c), gpu=torch.cuda.get_device_name(0))
    try:
        for iters in (1, 33):
            a = gc.args(c, iters); x, y = a['args'][0], a['args'][1]
            g = torch.Generator().manual_seed(1234)
            x.copy_((torch.randn(x.shape, generator=g, dtype=torch.float64) * 3).to(x.dtype))
            res = {}
            for tg in ('base', 'new'):
                k = la_.Kernel(f'{d}/{gc.name(c)}_i{iters}__{tg}')
                y.zero_(); k.bind(a['args'], a['grid'])(); la_.sync(); res[tg] = y.clone()
            nn = min(32, y.shape[1])
            rec[f'identical{iters}'] = bool(torch.equal(res['base'][:, :nn], res['new'][:, :nn]))
            rec[f'maxrel{iters}'] = float(((res['base'][:, :nn].double() - res['new'][:, :nn].double()).abs() / res['base'][:, :nn].double().abs().clamp_min(1e-30)).max())
    except Exception as e:  # noqa: BLE001
        rec['error'] = f'{type(e).__name__}: {e}'[:300]
    open(outp, 'a').write(json.dumps(rec) + '\n'); print(json.dumps(rec), flush=True)
