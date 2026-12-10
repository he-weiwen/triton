"""Heatmap of the grid: change in time per reduce, this PR vs upstream.  usage: heatmap_gate.py data/grid.csv OUT.png
Rows: element type x combiner; columns: (w, z) x R; a cell is the worse of the two reduced dimensions; a geomean row under every panel."""
import csv, math, sys, collections
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

d, out = sys.argv[1], sys.argv[2]
SURFACE, INK, INK2, MID, BLUE, RED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#f0efec', '#2a78d6', '#e34948', '#dddcd6'
SHAPES = [(1, 0), (2, 1), (2, 0)]
RS = [1, 2, 4, 8, 16, 64]
GROUPS = [('bool', [('int8', 'any'), ('int8', 'all')]),
          ('int8', [('int8', 'xor'), ('int8', 'and'), ('int8', 'max'), ('int8', 'mul'), ('int8', 'argmax')]),
          ('int16', [('int16', 'xor'), ('int16', 'max'), ('int16', 'mul'), ('int16', 'argmax')]),
          ('int32', [('int32', 'xor'), ('int32', 'argmax')]),
          ('int64', [('int64', 'xor'), ('int64', 'argmax')]),
          ('float16', [('float16', 'sum'), ('float16', 'max'), ('float16', 'argmax')]),
          ('float32', [('float32', 'sum'), ('float32', 'max'), ('float32', 'argmax')]),
          ('float64', [('float64', 'sum'), ('float64', 'argmax')])]
GAP = 0.45
TC, YPOS, GLAB = [], [], []
y = 0.0
for g, rows in GROUPS:
    GLAB.append((g, y + len(rows) / 2))
    for tc in rows: TC.append(tc); YPOS.append(y); y += 1
    y += GAP
YGM = y + 0.15                                           # the geomean row
YMAX = YGM + 1
LABEL = {('int8', 'max'): 'max*', ('int16', 'max'): 'max*', ('float16', 'max'): 'max*'}

acc = {}
for r in csv.DictReader(open(d)):
    if r['group'] == 'grid': acc[(int(r['w']), int(r['z']), r['axis_bases_on'], r['reduced_dim'], r['dtype'], r['combiner'], int(r['R']))] = 100 * (float(r['new_us']) / float(r['old_us']) - 1)
cell = {}; col = collections.defaultdict(list); pan = collections.defaultdict(list)
for (w, z, src, ori, dt, op, R), v in acc.items():
    k = (src, w, z, dt, op, R); cell[k] = max(cell.get(k, -1e9), v); col[(src, w, z, R)].append(v); pan[(src, w, z)].append(v)
gm = lambda v: 100 * (math.exp(sum(math.log(1 + x / 100) for x in v) / len(v)) - 1)

cmap = LinearSegmentedColormap.from_list('div', [(0, BLUE), (0.5, MID), (1, RED)])
norm = TwoSlopeNorm(vmin=-60, vcenter=0, vmax=20)
cw, ch = 0.47, 0.235
X0 = 1.25
W = X0 + len(SHAPES) * (len(RS) * cw + 0.12) + 1.0; Hb = YMAX * ch
HOUT = 0.07                                      
H = 2 * Hb + 4.05 + HOUT
fig = plt.figure(figsize=(W, H), dpi=110, facecolor=SURFACE)
def put(ax, ci, ri, v, bold_if_slower=True):
    slow = v > 3
    ax.add_patch(Rectangle((ci + 0.03, ri + 0.06), 0.94, 0.88, facecolor=cmap(norm(v)), edgecolor=INK if slow else 'none', linewidth=1.1 if slow else 0))
    ax.text(ci + 0.5, ri + 0.52, f'{v:+.0f}', ha='center', va='center', fontsize=7.2, color=INK, fontweight='bold' if slow else 'normal')
def bare(ax):
    ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
    for s in ax.spines.values(): s.set_visible(False)
def block(y0, src, title):
    for si, (w, z) in enumerate(SHAPES):
        ax = fig.add_axes([(X0 + si * (len(RS) * cw + 0.12)) / W, y0 / H, len(RS) * cw / W, Hb / H], facecolor=SURFACE)
        ax.set_xlim(0, len(RS)); ax.set_ylim(YMAX, 0)
        for ri, (dt, op) in zip(YPOS, TC):
            for ci, R in enumerate(RS): put(ax, ci, ri, cell[(src, w, z, dt, op, R)])
        for ci, R in enumerate(RS): put(ax, ci, YGM, gm(col[(src, w, z, R)]))
        ax.set_xticks([i + 0.5 for i in range(len(RS))]); ax.set_xticklabels([str(r) for r in RS], fontsize=7.5, color=INK2)
        ax.set_yticks([yy + 0.5 for yy in YPOS] + [YGM + 0.5])
        ax.set_yticklabels(([LABEL.get(tc, tc[1]) for tc in TC] + ['geomean']) if si == 0 else [], fontsize=7.5, color=INK2)
        if si == 0:
            for g, yc in GLAB: ax.text(-0.44, yc, g, transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=8, color=INK, fontweight='bold')
        bare(ax)
        v = pan[(src, w, z)]
        ax.set_title(f'w = {w}, z = {z}  (d = {w - z})\ngeomean {gm(v):+.0f}%, {sum(x > 3 for x in v)} of {len(v)} slower\nR =', fontsize=8.2, color=INK, pad=13, loc='left', linespacing=1.5)
    fig.text(0.012, (y0 + Hb + 0.86) / H, title, fontsize=9.5, color=INK, fontweight='bold', va='bottom')
yC = HOUT + 0.35; yW = yC + Hb + 1.4
block(yW, 'warp', 'Inside the gate: axis bases on warps')
block(yC, 'cta', 'Inside the gate: axis bases on CTAs')

cax = fig.add_axes([(X0 + len(SHAPES) * (len(RS) * cw + 0.12) + 0.18) / W, (yW + 0.25 * Hb) / H, 0.16 / W, 0.75 * Hb / H])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[-60, -40, -20, 0, 10, 20])
cb.ax.set_yticklabels(['−60%', '−40%', '−20%', '0', '+10%', '+20%'], fontsize=7.5, color=INK2); cb.outline.set_visible(False); cb.ax.tick_params(length=0)
cb.ax.set_title('slower', fontsize=7.5, color=INK2, pad=4); cb.ax.set_xlabel('faster', fontsize=7.5, color=INK2, labelpad=4)
allv = list(acc.values())
fig.text(0.012, 1 - 0.22 / H, 'Time per reduce, this PR vs upstream (B200)', fontsize=11.5, color=INK, fontweight='bold', va='top')
fig.text(0.012, 1 - 0.50 / H, f'Change in percent; outlined: slower by more than 3%. Each cell is the worse of reducing the slow and the fast dimension.\nAll {len(allv)} configs inside the gate: geomean {gm(allv):+.0f}%, {sum(x > 3 for x in allv)} slower.', fontsize=8, color=INK2, va='top', linespacing=1.45)
fig.text(0.012, 0.10 / H, '* the API max promotes 8- and 16-bit elements to 32 bits before reducing', fontsize=7.2, color=INK2, va='bottom')
fig.savefig(out, facecolor=SURFACE)
print(out, fig.get_size_inches() * fig.dpi)
