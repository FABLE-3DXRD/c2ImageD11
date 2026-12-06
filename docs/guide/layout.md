# Array Layout Conventions

`c2ImageD11` accepts both Array-of-Structures (AoS) and Structure-of-Arrays (SoA) layouts zero-copy for scattering geometry and indexing vector routines (`compute_xlylzl`, `compute_xlylzl_xpos_variable`, `compute_geometry`, `compute_gv`, `score`, `score_and_refine`, `score_and_assign`, `refine_assigned`, `splat`, `score_gvec_z`).

## Accepted zero-copy vector layouts

For a vector argument of width `K` (`K = 3`, or `K = 6` for `compute_geometry` outputs) and length `n`:

| Layout | Shape / Python type | Description |
| :--- | :--- | :--- |
| C-order AoS | `(n, K)` `order='C'` | Interleaved per-point records `[x0, y0, z0, x1, y1, z1, ...]` |
| F-order AoS | `(K, n)` `order='F'` (e.g. `aos.T`) | Interleaved per-point columns |
| C-order SoA | `(K, n)` `order='C'` | Contiguous coordinate planes (`gx`, `gy`, `gz`) |
| F-order SoA | `(n, K)` `order='F'` (e.g. `np.transpose((gx, gy, gz))`) | Column-major view over `K` contiguous 1D planes |
| Tuple of 1D arrays | `(c0, c1, ..., c_{K-1})` | `K`-tuple of contiguous 1D coordinate arrays (no stacking needed) |
| Outer-strided 2D slice | `(K, n)` slice (`buf[:, a:b]`) | Non-contiguous outer axis with contiguous length-`n` inner rows |

All six layouts operate directly on the caller's buffers without allocating temporary copies.

## `(3, 3)` ambiguity rule

When `K = 3` and `n = 3`, a `3 x 3` array has the same shape in AoS and SoA:

- **C-order `(3, 3)`** (`strides = (24, 8)` or `(12, 4)`) dispatches to **AoS** (each row is one `(x, y, z)` vector).
- **F-order `(3, 3)`** (`np.transpose((gx, gy, gz))`, `strides = (8, 24)` or `(4, 12)`) or a **3-tuple `(gx, gy, gz)`** dispatches to **SoA** (each column/element is a coordinate plane).

## Mixed layouts and precisions

- `compute_geometry` and `compute_gv` allow `xlylzl` and the output buffer (`out` / `gv`) to use independent AoS or SoA layouts (all four AoS/SoA combinations).
- Most geometry and indexing vector routines support both `float64` and `float32` buffers (and `compute_xlylzl` / `compute_xlylzl_xpos_variable` allow `float64` inputs to write `float32` outputs directly). Scalar/matrix parameters such as `ubi`, `ub`, `u`, `p`, `r`, `dist`, and `t` remain `float64`.

## Fixed array shapes

- `3 x 3` matrices (`ubi`, `ub`) and `u` `(9,)` must be C-contiguous `float64`.
- Image buffers (`data`, `labels`, `rgba`, `msk`, etc.) use standard row-major `(slow, fast)` indexing.
