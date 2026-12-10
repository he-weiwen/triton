# Benchmark data: one layout conversion in reductions across warps

Raw data, scripts and figures for the Triton PR "[BACKEND] Avoid the second layout conversion in reductions across warps"
(branch `reduce-single-layout-conversion` of this fork).

All timings are from an NVIDIA B200 (sm_100). Kernels are compiled ahead of time and launched without Triton.

- **old**: upstream `1b4ea3ef7a`
- **new**: the PR on top of it (`ac0e7629a3`)

The first measurements were taken on an earlier base, `3c2e327b69`. Every config for which either build generates
different PTX on the new base was measured again (772 of 1,936 rows of `grid.csv`, 27 of 375 of
`outside_the_gate.csv`); the others compile to the same code on both bases and keep their measurement. The `upstream`
column of each file says which is the case.

## Notation

| | |
| --- | --- |
| w | axis bases on warps and CTAs |
| z | zero lane bases |
| d | w − z, the axis bases that go to the registers on the new path |
| R | values per thread after the reduce |

The PR takes the new path when w ≤ 2.

## Files

| file | content |
| --- | --- |
| `data/grid.csv` | every config inside the gate (1,656), the controls (184) and the broadcast variants (96) |
| `data/outside_the_gate.csv` | w = 3, 4, 5 with z < w, measured with the gate relaxed (375 configs) |
| `data/bitwise.csv` | float16/32/64 sums on random inputs: are the results bit-identical to upstream? |
| `data/bitwise_random_layouts_d1.csv` | the same check on 72 random linear layouts with d = 1 (RTX 4090) |
| `data/real_kernels.csv` | whole-kernel times of kernels from `triton_kernels` and sglang |
| `figures/heatmap_gate.png` | `grid.csv` as a heatmap |
| `figures/heatmap_outside.png` | `outside_the_gate.csv` as a heatmap |

## Columns

`old_us` and `new_us` are the time of one reduce, in microseconds: `(t65 − t33) / 32`, where `t33` and `t65` are the
times of the whole kernel with 33 and 65 iterations of the loop (the `t33_*` and `t65_*` columns). `change_pct` is
`new_us / old_us − 1`.

`grid.csv`:

- `group`: `grid`, `control` (shapes the PR does not touch; both builds emit the same PTX) or `broadcast` (the tensor is
  half a tile wide, see `variant`).
- `axis_bases_on`: `warp` or `cta`.
- `reduced_dim`: `slow` or `fast`, the dimension that is reduced. The heatmap shows the worse of the two.
- `combiner`: `max` on int8, int16 and float16 is the API `max`, which promotes these types to 32 bits.
  `any` and `all` are reductions of a boolean tensor (their `dtype` column says int8, the type of the loaded tensor).
- `correct`: the result of both builds equals a PyTorch reference.
- `upstream`: the base the row was measured on (see above).
- `barriers_*`, `shuffles_*`: instruction counts in the PTX of the whole kernel.

`outside_the_gate.csv`:

- `zero_lane_bases`: whether the zero lane bases are the highest or the lowest lanes. The old path puts the axis bases in
  the lowest lanes, so this decides whether it can use `redux.sync` at w = 3.
- `old_path_redux_sync`, `new_path_redux_sync`: number of `redux.sync` instructions in the PTX.

## Reproducing

```sh
# compile with upstream, then with the PR (Triton first on PYTHONPATH)
ARCH=100 python bench/gr_compile.py base cubins
ARCH=100 python bench/gr_compile.py new cubins

# on the GPU: check against PyTorch and time 1 and 33 iterations, then time 33 and 65
python bench/gr_time.py cubins check.jsonl 8
ITERS=33,65 python bench/gr_time.py cubins slope.jsonl 8

# bitwise comparison of the two builds
python bench/gr_bitwise.py cubins bitwise.jsonl

# figures
python bench/heatmap_gate.py data/grid.csv figures/heatmap_gate.png
python bench/heatmap_outside.py data/outside_the_gate.csv figures/heatmap_outside.png
```

`bench/gr_cases.py` defines the grid and the layouts. The configs outside the gate are listed in `bench/outside_configs.json`:
pass it as `ONLY=` to `gr_compile.py` (with a build whose gate is relaxed as `new`) and as the fourth argument of `gr_time.py`. `bench/launcher.py` loads a cubin with the CUDA driver API and times
it. `bench/random_layouts.py` is the random-layout check; it runs through Triton's JIT.

## Not covered

AMD hardware, NVIDIA GPUs other than the B200 (and the RTX 4090 for the random-layout check), tensors of rank above 2.
16-CTA clusters do not launch on the B200, so w = 4 on CTAs is missing from `outside_the_gate.csv`.
