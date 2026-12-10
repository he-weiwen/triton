"""usage: gr_time.py DIR OUT.jsonl ROUNDS [SAMPLE.json|-] [i/n|-] [TARGET_SECONDS]"""
import ctypes, json, os, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import launcher as la_, gr_cases as gc
d, outp, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3])
conf = [tuple(c) for c in json.load(open(sys.argv[4]))] if len(sys.argv) > 4 and sys.argv[4] != '-' else gc.ALL
if len(sys.argv) > 5 and sys.argv[5] != '-':
    i, n = map(int, sys.argv[5].split('/')); conf = conf[i::n]
target = float(sys.argv[6]) if len(sys.argv) > 6 else 0.02
ITERS = [int(x) for x in os.environ['ITERS'].split(',')] if os.environ.get('ITERS') else []
la_.cuda.cuModuleUnload.argtypes = [ctypes.c_void_p]
done = {tuple(json.loads(l)['conf']) for l in open(outp)} if os.path.exists(outp) else set()
for c in conf:
    if c in done: continue
    w, z, dt = c[0], c[1], c[4]
    rec = dict(conf=list(c), d=w - z, gpu=torch.cuda.get_device_name(0)); t = {}; t0 = time.perf_counter(); loaded = []
    try:
        isint = dt.startswith('int')
        for it in ITERS:                                    # extra iteration counts: the same code, only the runtime argument differs
            a = gc.args(c, it); y = a['args'][1]
            ks = {tg: la_.Kernel(f'{d}/{gc.name(c)}_i{1 + gc.EXTRA}__{tg}') for tg in ('base', 'new')}; loaded += list(ks.values())
            for tg in ks:
                sc = [e for e in ks[tg].meta['plan'] if e[0] != 'ptr']; assert len(sc) == 1 and sc[0][1] == 1 + gc.EXTRA; sc[0][1] = it
            fns = {tg: ks[tg].bind(a['args'], a['grid']) for tg in ks}
            res = {}
            for tg in ks:
                y.zero_(); fns[tg](); la_.sync(); res[tg] = y.clone()
            rec[f'agree{it}'] = bool((res['base'] == res['new']).all()) if isint else bool(torch.allclose(res['base'].double(), res['new'].double(), rtol=1e-3, equal_nan=True))
            times, busy = la_.time_ab(fns, rounds, target=target)
            rec[f'whole{it}'] = {tg: statistics.median(v) for tg, v in times.items()}
        for iters in (() if ITERS else (1, 1 + gc.EXTRA)):
            a = gc.args(c, iters); x, y = a['args'][0], a['args'][1]
            ks = {tg: la_.Kernel(f'{d}/{gc.name(c)}_i{iters}__{tg}') for tg in ('base', 'new')}; loaded += list(ks.values())
            fns = {tg: ks[tg].bind(a['args'], a['grid']) for tg in ks}
            res = {}
            for tg in ks:
                y.zero_(); fns[tg](); la_.sync(); res[tg] = y.clone()
            same = bool((res['base'] == res['new']).all()) if isint else bool(torch.allclose(res['base'].double(), res['new'].double(), rtol=1e-3, equal_nan=True))
            if iters == 1:
                ref = gc.ref(c, x); nn = min(32, ref.numel())
                rec['correct'] = bool(all((res[tg][:, :nn] == ref[:nn][None, :].to(y.dtype)).all() for tg in ks))
                rec['counts'] = {('old' if tg == 'base' else 'new'): ks[tg].meta['counts'] for tg in ks}
            else:
                rec['agree'] = same
            times, busy = la_.time_ab(fns, rounds, target=target)
            t[iters] = {tg: statistics.median(v) for tg, v in times.items()}
            rec[f'spread{iters}'] = {tg: (max(v) - min(v)) / statistics.median(v) for tg, v in times.items()}
        if not ITERS:
            rec['whole1'] = t[1]; rec['whole33'] = t[1 + gc.EXTRA]
            rec['old_us'] = (t[1 + gc.EXTRA]['base'] - t[1]['base']) / gc.EXTRA; rec['new_us'] = (t[1 + gc.EXTRA]['new'] - t[1]['new']) / gc.EXTRA
    except Exception as e:  # noqa: BLE001
        rec['error'] = f'{type(e).__name__}: {e}'[:300]
    for kk in loaded: la_.cuda.cuModuleUnload(kk.mod)
    rec['sec'] = time.perf_counter() - t0
    open(outp, 'a').write(json.dumps(rec) + '\n'); print(json.dumps(rec), flush=True)
