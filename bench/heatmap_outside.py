"""Shapes outside the gate, laid out like the main heatmap.  usage: heatmap_outside.py data/outside_the_gate.csv OUT.png
Blocks: where the axis bases and the zero lane bases are; panels: (w, z), one row of panels per w, ordered by d;
columns: R; rows: element type x combiner. A cell is one config. Hatching marks configs where the old path's PTX has redux.sync."""
import csv, math, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
matplotlib.rcParams['hatch.linewidth'] = 0.7
HATCH = (0.04, 0.04, 0.04, 0.42)

d, out = sys.argv[1], sys.argv[2]
SURFACE, INK, INK2, MID, BLUE, RED = '#fcfcfb', '#0b0b0b', '#52514e', '#f0efec', '#2a78d6', '#e34948'
OUT, REDUX = {}, set()
for r in csv.DictReader(open(d)):
    c = (int(r['w']), int(r['z']), r['axis_bases_on'], 'slow' if r['zero_lane_bases'] == 'highest lanes' else 'fast', 'int8' if r['dtype'] == 'bool' else r['dtype'], r['combiner'], int(r['R']))
    OUT[c] = 100 * (float(r['new_us']) / float(r['old_us']) - 1)
    if int(r['old_path_redux_sync']) > 0: REDUX.add(c)
chg = lambda c: OUT[c]
gm = lambda v: 100 * (math.exp(sum(math.log(1 + x / 100) for x in v) / len(v)) - 1)
GROUPS = [('bool', [('int8', 'any')]), ('int32', [('int32', 'xor'), ('int32', 'max')]), ('int64', [('int64', 'xor')]), ('float32', [('float32', 'sum')])]
GAP = 0.45
TC, YPOS, GLAB = [], [], []
y = 0.0
for g, rows in GROUPS:
    GLAB.append((g, y + len(rows) / 2))
    for tc in rows: TC.append(tc); YPOS.append(y); y += 1
    y += GAP
YMAX = y - GAP

cmap = LinearSegmentedColormap.from_list('div', [(0, BLUE), (0.5, MID), (1, RED)])
norm = TwoSlopeNorm(vmin=-60, vcenter=0, vmax=20)
cw, ch = 0.47, 0.235
X0, PGAP = 1.25, 0.32
PW = lambda n: n * cw
Hp = YMAX * ch                                            # height of one panel
PITCH = Hp + 1.05                                         # one row of panels with its titles
BH = 1.18 + 2 * PITCH + Hp + 0.5                                     # a block with the three rows w = 3, 4, 5
W = X0 + 5 * (PW(3) + PGAP) + 1.0
H = 2 * BH + (1.18 + Hp + 0.3) + 1.4
fig = plt.figure(figsize=(W, H), dpi=110, facecolor=SURFACE)
def panel(x, y0, src, ori, w, z, rs, first):
    ax = fig.add_axes([x / W, y0 / H, PW(len(rs)) / W, Hp / H], facecolor=SURFACE); ax.set_xlim(0, len(rs)); ax.set_ylim(YMAX, 0)
    vals = []
    for ri, (dt, op) in zip(YPOS, TC):
        for ci, R in enumerate(rs):
            c = (w, z, src, ori, dt, op, R)
            if c not in OUT: continue
            v = chg(c); vals.append(v); slow = v > 3
            face = cmap(norm(v)); redux = c in REDUX
            ax.add_patch(Rectangle((ci + 0.03, ri + 0.06), 0.94, 0.88, facecolor=face, edgecolor='none', linewidth=0))
            if redux: ax.add_patch(Rectangle((ci + 0.03, ri + 0.06), 0.94, 0.88, fill=False, hatch='/////', edgecolor=HATCH, linewidth=0))
            if slow: ax.add_patch(Rectangle((ci + 0.03, ri + 0.06), 0.94, 0.88, fill=False, edgecolor=INK, linewidth=1.1))
            tx = ax.text(ci + 0.5, ri + 0.52, f'{v:+.0f}', ha='center', va='center', fontsize=7.2, color=INK, fontweight='bold' if slow else 'normal')
            if redux: tx.set_path_effects([pe.withStroke(linewidth=2.4, foreground=face)])
    ax.set_xticks([i + 0.5 for i in range(len(rs))]); ax.set_xticklabels([str(r) for r in rs], fontsize=7.5, color=INK2)
    ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
    ax.set_yticks([yy + 0.5 for yy in YPOS]); ax.set_yticklabels([tc[1] for tc in TC] if first else [], fontsize=7.5, color=INK2)
    if first:
        for g, yc in GLAB: ax.text(-0.44 * 6 / len(rs) * (PW(len(rs)) / PW(6)) * 0 - (X0 - 0.12) / PW(len(rs)), yc, g, transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=8, color=INK, fontweight='bold')
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(f'w = {w}, z = {z}  (d = {w - z})\ngeomean {gm(vals):+.0f}%\nR =', fontsize=8.2, color=INK, pad=13, loc='left', linespacing=1.5)
def block(ytop, src, ori, ws, rs, title):
    fig.text(0.012, (ytop - 0.1) / H, title, fontsize=9.5, color=INK, fontweight='bold', va='top')
    for k, w in enumerate(ws):
        y0 = ytop - 1.18 - k * PITCH - Hp
        for z in range(w - 1, -1, -1):                    # d = 1 first; the column of a panel is its d
            panel(X0 + (w - z - 1) * (PW(3) + PGAP), y0, src, ori, w, z, rs, z == w - 1)
ytop = H - 1.4
block(ytop, 'warp', 'slow', (3, 4, 5), [1, 4, 16], 'Outside the gate: axis bases on warps, zero lane bases in the highest lanes')
block(ytop - BH, 'warp', 'fast', (3, 4, 5), [1, 4, 16], 'Outside the gate: axis bases on warps, zero lane bases in the lowest lanes')
block(ytop - 2 * BH, 'cta', 'slow', (3, ), [4], 'Outside the gate: axis bases on CTAs')
cax = fig.add_axes([(X0 + 5 * (PW(3) + PGAP) + 0.1) / W, (ytop - 1.18 - Hp - 1.9 * Hp) / H, 0.16 / W, 2.4 * Hp / H])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, ticks=[-60, -40, -20, 0, 10, 20])
cb.ax.set_yticklabels(['−60%', '−40%', '−20%', '0', '+10%', '+20%'], fontsize=7.5, color=INK2); cb.outline.set_visible(False); cb.ax.tick_params(length=0)
cb.ax.set_title('slower', fontsize=7.5, color=INK2, pad=4); cb.ax.set_xlabel('faster', fontsize=7.5, color=INK2, labelpad=4)
fig.text(0.012, 1 - 0.22 / H, 'Outside the gate: time per reduce, gate relaxed vs upstream (B200)', fontsize=11.5, color=INK, fontweight='bold', va='top')
fig.text(0.012, 1 - 0.50 / H, 'Change in percent; outlined: slower by more than 3%. Each cell is one config. One row of panels per w, ordered by d.\nNot enabled by this PR.', fontsize=8, color=INK2, va='top', linespacing=1.45)
lg = fig.add_axes([(X0 + 0.1) / W, 1 - 1.02 / H, 0.44 / W, 0.2 / H]); lg.set_xlim(0, 1); lg.set_ylim(0, 1); lg.axis('off')
lg.add_patch(Rectangle((0, 0), 1, 1, facecolor=MID, edgecolor='none')); lg.add_patch(Rectangle((0, 0), 1, 1, fill=False, hatch='/////', edgecolor=HATCH, linewidth=0))
fig.text((X0 + 0.62) / W, 1 - 0.92 / H, 'hatched: the old path uses redux.sync', fontsize=8.2, color=INK, va='center')
fig.savefig(out, facecolor=SURFACE)
print(out, fig.get_size_inches() * fig.dpi)
