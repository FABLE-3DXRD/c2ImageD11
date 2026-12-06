"""Independent pure-NumPy reference, f32/mixed-dtype precision, and OpenMP 1T-vs-nT tests."""
from __future__ import absolute_import, division, print_function, unicode_literals

import numpy as np
import pytest

import c2ImageD11

try:
    INT_TYPES = (int, long)  # noqa: F821 (Python 2)
except NameError:
    INT_TYPES = (int,)


# ---------------------------------------------------------------------------
# Pure-NumPy reference implementations
# ---------------------------------------------------------------------------

def _np_compute_xlylzl(s, f, p, r, dist, xpos=None):
    s64 = np.asarray(s, dtype=np.float64)
    f64 = np.asarray(f, dtype=np.float64)
    v1 = (f64 - p[1]) * p[3]
    v2 = (s64 - p[0]) * p[2]
    xl = r[1] * v1 + r[2] * v2 + dist[0]
    if xpos is not None:
        xl = xl - np.asarray(xpos, dtype=np.float64)
    yl = r[4] * v1 + r[5] * v2 + dist[1]
    zl = r[7] * v1 + r[8] * v2 + dist[2]
    return np.column_stack((xl, yl, zl)) if len(s64) > 0 else np.empty((0, 3), dtype=np.float64)


def _np_compute_geometry(xlylzl, omega, omegasign, wvln, wedge, chi, t):
    xl = np.asarray(xlylzl, dtype=np.float64)
    om = np.asarray(omega, dtype=np.float64)
    if len(om) == 0:
        return np.empty((0, 6), dtype=np.float64)
    rad = np.pi / 180.0
    deg = 180.0 / np.pi
    sw, cw = np.sin(wedge * rad), np.cos(wedge * rad)
    wmat = np.array([[cw, 0.0, -sw], [0.0, 1.0, 0.0], [sw, 0.0, cw]], dtype=np.float64)
    sc, cc = np.sin(chi * rad), np.cos(chi * rad)
    cmat = np.array([[1.0, 0.0, 0.0], [0.0, cc, -sc], [0.0, sc, cc]], dtype=np.float64)
    mat = np.dot(wmat, cmat)  # matmat(cmat, wmat, mat) in ImageD11_cmath.h

    om_rad = om * omegasign * rad
    so = np.sin(om_rad)
    co = np.cos(om_rad)
    u = np.column_stack((co * t[0] - so * t[1],
                         so * t[0] + co * t[1],
                         np.full_like(om, t[2])))
    o = np.dot(u, mat.T)
    d = xl - o
    r2 = d[:, 1] ** 2 + d[:, 2] ** 2
    norm = np.sqrt(d[:, 0] ** 2 + r2)
    modyz = 1.0 / norm
    tth = deg * np.arctan2(np.sqrt(r2), d[:, 0])
    ds_val = 1.0 / wvln
    k = np.column_stack((
        -ds_val * r2 * modyz / (d[:, 0] + norm),
        ds_val * d[:, 1] * modyz,
        ds_val * d[:, 2] * modyz,
    ))
    eta = deg * np.arctan2(-d[:, 1], d[:, 2])
    ds = np.sqrt(np.sum(k ** 2, axis=1))
    v = np.dot(k, mat)
    gx = co * v[:, 0] + so * v[:, 1]
    gy = -so * v[:, 0] + co * v[:, 1]
    gz = v[:, 2]
    return np.column_stack((tth, eta, ds, gx, gy, gz))


def _np_score_and_refine(ubi, gv, tol):
    gv64 = np.asarray(gv, dtype=np.float64)
    if len(gv64) == 0:
        return 0, 0.0, ubi.copy()
    h = np.dot(gv64, ubi.T)
    ih = np.rint(h)
    diff = h - ih
    sumsq = np.sum(diff ** 2, axis=1)
    mask = sumsq < (tol * tol)
    n = int(np.sum(mask))
    sumdrlv2 = float(np.sum(sumsq[mask]) / n) if n > 0 else 0.0
    if n == 0:
        return n, sumdrlv2, ubi.copy()
    ih_m = ih[mask]
    g_m = gv64[mask]
    h_mat = np.dot(ih_m.T, ih_m)
    r_mat = np.dot(g_m.T, ih_m)
    try:
        ub_new = np.dot(r_mat, np.linalg.inv(h_mat))
        ubi_new = np.linalg.inv(ub_new)
    except np.linalg.LinAlgError:
        ubi_new = ubi.copy()
    return n, sumdrlv2, ubi_new


def _np_score_and_assign(ubi, gv, tol, drlv2, labels, label):
    gv64 = np.asarray(gv, dtype=np.float64)
    out_d = drlv2.copy()
    out_l = labels.copy()
    n = 0
    tolsq = tol * tol
    if len(gv64) > 0:
        h = np.dot(gv64, ubi.T)
        diff = h - np.rint(h)
        sumsq = np.sum(diff ** 2, axis=1)
        assign = (sumsq < tolsq) & (sumsq < out_d)
        reset = (~assign) & (out_l == label)
        out_l[assign] = label
        out_d[assign] = sumsq[assign]
        out_l[reset] = -1
        n = int(np.sum(assign))
    return n, out_d, out_l


def _np_refine_assigned(ubi, gv, labels, label):
    gv64 = np.asarray(gv, dtype=np.float64)
    mask = (labels == label)
    n = int(np.sum(mask))
    if n == 0:
        return 0, 0.0, ubi.copy()
    g_m = gv64[mask]
    h = np.dot(g_m, ubi.T)
    ih = np.rint(h)
    diff = h - ih
    drlv2 = float(np.mean(np.sum(diff ** 2, axis=1)))
    h_mat = np.dot(ih.T, ih)
    r_mat = np.dot(g_m.T, ih)
    try:
        ub_new = np.dot(r_mat, np.linalg.inv(h_mat))
        ubi_new = np.linalg.inv(ub_new)
    except np.linalg.LinAlgError:
        ubi_new = ubi.copy()
    return n, drlv2, ubi_new


def _np_score_gvec_z(ubi, ub, gv, g0_in, g1_in, g2_in, recompute):
    g = np.asarray(gv, dtype=np.float64)
    n = len(g)
    g0 = np.asarray(g0_in, dtype=np.float64).copy()
    g1 = np.asarray(g1_in, dtype=np.float64).copy()
    g2 = np.asarray(g2_in, dtype=np.float64).copy()
    e = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        gx, gy, gz = g[i]
        if recompute:
            t = gx * gx + gy * gy + gz * gz
            if t == 0.0:
                e[i] = 0.0
                continue
            inv_n = 1.0 / np.sqrt(t)
            g0[i] = [gx * inv_n, gy * inv_n, gz * inv_n]
            txy = gx * gx + gy * gy
            inv_xy = 1.0 / np.sqrt(txy)
            g1[i] = [-gy * inv_xy, gx * inv_xy, 0.0]
            inv_z = 1.0 / np.sqrt(gx * gx * gz * gz + gy * gy * gz * gz + txy * txy)
            g2[i] = [gx * gz * inv_z, gy * gz * inv_z, -(gx * gx + gy * gy) * inv_z]
        ih = np.rint(np.dot(ubi, g[i]))
        d = np.dot(ub, ih) - g[i]
        e[i, 0] = np.dot(g0[i], d)
        e[i, 1] = np.dot(g1[i], d)
        e[i, 2] = np.dot(g2[i], d)
    return g0, g1, g2, e


def _np_splat(h, w, gve, u, npx):
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    s = np.empty(9, dtype=np.float64)
    s[:6] = u[:6] * ((w + h) // 4)
    s[6:] = u[6:] * 64.0
    w2, h2 = w // 2, h // 2
    g = np.asarray(gve, dtype=np.float64)
    for i in range(len(g)):
        imx = int(s[0] * g[i, 0] + s[1] * g[i, 1] + s[2] * g[i, 2]) + w2
        imy = int(s[3] * g[i, 0] + s[4] * g[i, 1] + s[5] * g[i, 2]) + h2
        imz = int(s[6] * g[i, 0] + s[7] * g[i, 1] + s[8] * g[i, 2]) + 128
        if (imx > npx) and (imx < w - npx) and (imy > npx) and (imy < h - npx) and (0 <= imz < 256):
            rgba[imy - npx:imy + npx + 1, imx - npx:imx + npx + 1, :3] = 255
            rgba[imy - npx:imy + npx + 1, imx - npx:imx + npx + 1, 3] = imz
    return rgba


# ---------------------------------------------------------------------------
# Data generators
# ---------------------------------------------------------------------------

def _gen_crystal(n, dtype=np.float64, seed=42, tol=0.05):
    rng = np.random.RandomState(seed)
    b_mat = np.eye(3) / 4.06
    u_mat, _ = np.linalg.qr(rng.randn(3, 3))
    ub = np.dot(u_mat, b_mat)
    ubi = np.linalg.inv(ub)
    if n == 0:
        return ubi, ub, np.empty((0, 3), dtype=dtype), np.empty(0, dtype=bool)
    hkls = rng.randint(-6, 7, size=(n, 3)).astype(np.float64)
    hkls[hkls[:, 0] == 0, 0] = 1.0  # ensure non-zero xy projection
    is_inlier = rng.rand(n) < 0.7
    err = np.where(
        is_inlier[:, None],
        rng.uniform(-0.008, 0.008, size=(n, 3)),
        rng.choice([-0.35, 0.35], size=(n, 3)),
    )
    # Double-check margin so f32 rounding cannot flip boundary against tol
    gv_64 = np.dot(hkls + err, ub.T)
    return ubi, ub, np.ascontiguousarray(gv_64, dtype=dtype), is_inlier


def _tuple_view(arr):
    return tuple(np.ascontiguousarray(arr[:, c]) for c in range(arr.shape[1]))


def _from_tuple(cols, dtype):
    return np.column_stack(cols) if len(cols[0]) > 0 else np.empty((0, len(cols)), dtype=dtype)


# ---------------------------------------------------------------------------
# Pure-NumPy reference & f32/mixed-dtype precision tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [0, 1, 200, 6000])
def test_compute_xlylzl_and_xpos_variable_vs_numpy(n):
    rng = np.random.RandomState(11 + n)
    s64 = rng.rand(n) * 2048.0
    f64 = rng.rand(n) * 2048.0
    xpos64 = rng.randn(n) * 50.0
    p = np.array([1024.0, 1024.0, 0.075, 0.075], dtype=np.float64)
    r = np.array([1.0, 0.01, -0.02, 0.02, 0.99, 0.03, -0.01, -0.02, 1.0], dtype=np.float64)
    dist = np.array([150000.0, 20.0, -15.0], dtype=np.float64)

    ref = _np_compute_xlylzl(s64, f64, p, r, dist)
    ref_v = _np_compute_xlylzl(s64, f64, p, r, dist, xpos=xpos64)

    # f64 -> f64 (AoS & 3-tuple)
    out = np.empty((n, 3), dtype=np.float64)
    c2ImageD11.compute_xlylzl(s64, f64, p, r, dist, out)
    np.testing.assert_allclose(out, ref, rtol=1e-13, atol=1e-12)
    tup = tuple(np.empty(n, dtype=np.float64) for _ in range(3))
    c2ImageD11.compute_xlylzl_xpos_variable(s64, f64, p, r, dist, xpos64, tup)
    np.testing.assert_allclose(_from_tuple(tup, np.float64), ref_v, rtol=1e-13, atol=1e-12)

    # f64 -> f32 (AoS & 3-tuple)
    out32 = np.empty((n, 3), dtype=np.float32)
    c2ImageD11.compute_xlylzl(s64, f64, p, r, dist, out32)
    np.testing.assert_allclose(out32, ref, rtol=1e-5, atol=5e-2)
    tup32 = tuple(np.empty(n, dtype=np.float32) for _ in range(3))
    c2ImageD11.compute_xlylzl_xpos_variable(s64, f64, p, r, dist, xpos64, tup32)
    np.testing.assert_allclose(_from_tuple(tup32, np.float32), ref_v, rtol=1e-5, atol=5e-2)

    # f32 -> f32 (AoS & 3-tuple) vs NumPy on rounded f32 inputs
    s32, f32, x32 = s64.astype(np.float32), f64.astype(np.float32), xpos64.astype(np.float32)
    ref32 = _np_compute_xlylzl(s32, f32, p, r, dist)
    ref32_v = _np_compute_xlylzl(s32, f32, p, r, dist, xpos=x32)
    c2ImageD11.compute_xlylzl(s32, f32, p, r, dist, out32)
    np.testing.assert_allclose(out32, ref32, rtol=1e-5, atol=5e-2)
    c2ImageD11.compute_xlylzl_xpos_variable(s32, f32, p, r, dist, x32, tup32)
    np.testing.assert_allclose(_from_tuple(tup32, np.float32), ref32_v, rtol=1e-5, atol=5e-2)

    # f32 -> f64 (AoS & 3-tuple)
    c2ImageD11.compute_xlylzl(s32, f32, p, r, dist, out)
    np.testing.assert_allclose(out, ref32, rtol=1e-13, atol=1e-12)
    c2ImageD11.compute_xlylzl_xpos_variable(s32, f32, p, r, dist, x32, tup)
    np.testing.assert_allclose(_from_tuple(tup, np.float64), ref32_v, rtol=1e-13, atol=1e-12)
    # Also test opposite AoS/tuple split for f32 -> f64
    c2ImageD11.compute_xlylzl(s32, f32, p, r, dist, tup)
    np.testing.assert_allclose(_from_tuple(tup, np.float64), ref32, rtol=1e-13, atol=1e-12)
    c2ImageD11.compute_xlylzl_xpos_variable(s32, f32, p, r, dist, x32, out)
    np.testing.assert_allclose(out, ref32_v, rtol=1e-13, atol=1e-12)


@pytest.mark.parametrize("n", [0, 1, 200, 6000])
def test_compute_geometry_and_gv_vs_numpy_and_mixed(n):
    rng = np.random.RandomState(22 + n)
    xl64 = np.column_stack((
        np.full(n, 150000.0) + rng.randn(n) * 50.0,
        rng.randn(n) * 100.0,
        50.0 + rng.rand(n) * 80.0,  # away from atan2 branch cut
    )) if n > 0 else np.empty((0, 3), dtype=np.float64)
    om64 = rng.rand(n) * 360.0 - 180.0
    t = np.array([12.5, -7.3, 4.1], dtype=np.float64)
    params = (1.0, 0.7, 2.5, -1.25)

    ref_geo = _np_compute_geometry(xl64, om64, params[0], params[1], params[2], params[3], t)
    ref_gv = ref_geo[:, 3:6]

    # (f64, f64, f64)
    out64 = np.empty((n, 6), dtype=np.float64)
    c2ImageD11.compute_geometry(xl64, om64, params[0], params[1], params[2], params[3], t, out64)
    np.testing.assert_allclose(out64, ref_geo, rtol=1e-12, atol=1e-12)

    gv64_tup = tuple(np.empty(n, dtype=np.float64) for _ in range(3))
    c2ImageD11.compute_gv(_tuple_view(xl64), om64, params[0], params[1], params[2], params[3], t, gv64_tup)
    np.testing.assert_allclose(_from_tuple(gv64_tup, np.float64), ref_gv, rtol=1e-12, atol=1e-12)

    # (f32, f32, f32) and mixed (f32 xlylzl, f64 omega, f32 out/gv) across AoS, SoA, tuple, mixed
    xl32 = xl64.astype(np.float32)
    om32 = om64.astype(np.float32)

    for om_arg in (om32, om64):
        out32_aos = np.empty((n, 6), dtype=np.float32)
        c2ImageD11.compute_geometry(xl32, om_arg, params[0], params[1], params[2], params[3], t, out32_aos)
        np.testing.assert_allclose(out32_aos, ref_geo, rtol=1e-4, atol=1e-4)

        out32_tup = tuple(np.empty(n, dtype=np.float32) for _ in range(6))
        c2ImageD11.compute_geometry(_tuple_view(xl32), om_arg, params[0], params[1], params[2], params[3], t, out32_tup)
        np.testing.assert_allclose(_from_tuple(out32_tup, np.float32), ref_geo, rtol=1e-4, atol=1e-4)

        gv32_soa = np.empty((3, n), dtype=np.float32)
        c2ImageD11.compute_gv(xl32, om_arg, params[0], params[1], params[2], params[3], t, gv32_soa)
        np.testing.assert_allclose(gv32_soa.T, ref_gv, rtol=1e-4, atol=1e-4)

        gv32_aos = np.empty((n, 3), dtype=np.float32)
        c2ImageD11.compute_gv(_tuple_view(xl32), om_arg, params[0], params[1], params[2], params[3], t, gv32_aos)
        np.testing.assert_allclose(gv32_aos, ref_gv, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dt", [np.float64, np.float32])
@pytest.mark.parametrize("n", [0, 1, 200, 6000])
def test_score_and_score_and_refine_vs_numpy(n, dt):
    ubi, _, gv, _ = _gen_crystal(n, dtype=dt, seed=33 + n)
    tol = 0.05
    ref_n, ref_s, ref_ubi = _np_score_and_refine(ubi, gv, tol)

    for gv_arg in (gv, _tuple_view(gv)):
        cnt = c2ImageD11.score(ubi, gv_arg, tol)
        assert type(cnt) in INT_TYPES
        assert cnt == ref_n

        u = ubi.copy()
        nn, ss = c2ImageD11.score_and_refine(u, gv_arg, tol)
        assert nn == ref_n
        rt = 1e-4 if dt == np.float32 else 1e-12
        np.testing.assert_allclose(ss, ref_s, rtol=rt, atol=rt)
        np.testing.assert_allclose(u, ref_ubi, rtol=rt, atol=rt)


@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_score_and_assign_vs_numpy_branches(dt):
    n = 150
    ubi, _, gv, _ = _gen_crystal(n, dtype=dt, seed=44)
    tol = 0.05
    rng = np.random.RandomState(45)

    # Seed drlv2 & labels to hit:
    # - new better assignment (drlv2=1e6, label=-1)
    # - competing better grain already assigned (drlv2=1e-9, label=2) -> must NOT overwrite
    # - stale old assignment matching label=5 -> must reset to -1
    drlv2_init = rng.choice([1e6, 1e-9], size=n, p=[0.8, 0.2]).astype(np.float64)
    labels_init = np.where(drlv2_init < 1e-6, 2, 5).astype(np.int32)
    labels_init[:n // 2] = -1
    labels_init[drlv2_init < 1e-6] = 2

    ref_n, ref_d, ref_l = _np_score_and_assign(ubi, gv, tol, drlv2_init, labels_init, 5)
    # Sanity check that all three branches were exercised
    assert np.any(ref_l == 5)
    assert np.any(ref_l == 2)
    assert np.any((labels_init == 5) & (ref_l == -1))

    rt = 1e-4 if dt == np.float32 else 1e-12
    for gv_arg in (gv, _tuple_view(gv)):
        d = drlv2_init.copy()
        l = labels_init.copy()
        nn = c2ImageD11.score_and_assign(ubi, gv_arg, tol, d, l, 5)
        assert nn == ref_n
        np.testing.assert_array_equal(l, ref_l)
        np.testing.assert_allclose(d, ref_d, rtol=rt, atol=rt)


@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_refine_assigned_vs_numpy_and_edge_cases(dt):
    n = 120
    ubi, _, gv, is_inlier = _gen_crystal(n, dtype=dt, seed=55)
    labels = np.where(is_inlier, 4, -1).astype(np.int32)
    ref_n, ref_d, ref_ubi = _np_refine_assigned(ubi, gv, labels, 4)

    rt = 1e-4 if dt == np.float32 else 1e-12
    for gv_arg in (gv, _tuple_view(gv)):
        u = ubi.copy()
        nn, dd = c2ImageD11.refine_assigned(u, gv_arg, labels, 4)
        assert nn == ref_n
        np.testing.assert_allclose(dd, ref_d, rtol=rt, atol=rt)
        np.testing.assert_allclose(u, ref_ubi, rtol=rt, atol=rt)

    # Edge case 1: no peaks match target label -> npk=0, drlv2=0, ubi unchanged
    u_none = ubi.copy()
    npk0, dr0 = c2ImageD11.refine_assigned(u_none, _tuple_view(gv), np.zeros(n, dtype=np.int32), 99)
    assert npk0 == 0
    assert dr0 == 0.0
    np.testing.assert_array_equal(u_none, ubi)

    # Edge case 2: rank-1 collinear peaks -> singular H, ubi unchanged
    gv_collinear = np.tile(np.array([1.0, 0.0, 0.0], dtype=dt), (10, 1))
    labels_col = np.full(10, 1, dtype=np.int32)
    u_col = ubi.copy()
    npk_c, _ = c2ImageD11.refine_assigned(u_col, gv_collinear, labels_col, 1)
    assert npk_c == 10
    np.testing.assert_array_equal(u_col, ubi)


@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_score_gvec_z_vs_numpy(dt):
    n = 40
    ubi, ub, gv, _ = _gen_crystal(n, dtype=dt, seed=66)
    gv = gv.copy()
    gv[5] = [0.0, 0.0, 0.0]  # exercise zero-norm early exit in recompute=1

    g0_init = np.zeros((n, 3), dtype=dt)
    g1_init = np.zeros((n, 3), dtype=dt)
    g2_init = np.zeros((n, 3), dtype=dt)
    ref_g0, ref_g1, ref_g2, ref_e = _np_score_gvec_z(ubi, ub, gv, g0_init, g1_init, g2_init, 1)

    tol = 1e-5 if dt == np.float32 else 1e-12
    # AoS recompute=1
    g0, g1, g2, e = np.zeros((n, 3), dtype=dt), np.zeros((n, 3), dtype=dt), np.zeros((n, 3), dtype=dt), np.empty((n, 3), dtype=dt)
    c2ImageD11.score_gvec_z(ubi, ub, gv, g0, g1, g2, e, 1)
    # Exclude row 5 from g0/g1/g2 comparison since C leaves g0/g1/g2 untouched when norm==0
    mask = np.ones(n, dtype=bool)
    mask[5] = False
    np.testing.assert_allclose(g0[mask], ref_g0[mask], rtol=tol, atol=tol)
    np.testing.assert_allclose(g1[mask], ref_g1[mask], rtol=tol, atol=tol)
    np.testing.assert_allclose(g2[mask], ref_g2[mask], rtol=tol, atol=tol)
    np.testing.assert_allclose(e, ref_e, rtol=tol, atol=tol)

    # Tuple recompute=1 + recompute=0
    t_gv = _tuple_view(gv)
    t_g0 = _tuple_view(np.zeros((n, 3), dtype=dt))
    t_g1 = _tuple_view(np.zeros((n, 3), dtype=dt))
    t_g2 = _tuple_view(np.zeros((n, 3), dtype=dt))
    t_e = _tuple_view(np.empty((n, 3), dtype=dt))
    c2ImageD11.score_gvec_z(ubi, ub, t_gv, t_g0, t_g1, t_g2, t_e, 1)
    np.testing.assert_allclose(_from_tuple(t_e, dt), ref_e, rtol=tol, atol=tol)

    # recompute=0 with modified basis frames
    g0_pre = ref_g0.astype(dt)
    g1_pre = ref_g1.astype(dt)
    g2_pre = (ref_g2 * 0.5).astype(dt)
    _, _, _, ref_e0 = _np_score_gvec_z(ubi, ub, gv, g0_pre, g1_pre, g2_pre, 0)
    t_e0 = _tuple_view(np.empty((n, 3), dtype=dt))
    c2ImageD11.score_gvec_z(ubi, ub, t_gv, _tuple_view(g0_pre), _tuple_view(g1_pre), _tuple_view(g2_pre), t_e0, 0)
    np.testing.assert_allclose(_from_tuple(t_e0, dt), ref_e0, rtol=tol, atol=tol)


@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_splat_vs_numpy_and_f32(dt):
    h, w = 80, 100
    # Construct gve landing cleanly away from .0 integer truncation boundaries and out-of-bounds spots
    u = np.array([0.05, 0.0, 0.0, 0.0, -0.05, 0.0, 0.0, 0.0, 0.1], dtype=np.float64)
    gve = np.array([
        [0.125, -0.125, 0.25],
        [-1.125, 2.375, -0.5],
        [100.0, 0.0, 0.0],    # clipped in x
        [0.0, 0.0, 50.0],     # clipped in imz (>= 256)
        [0.0, 0.0, -50.0],    # clipped in imz (< 0)
    ], dtype=dt)
    ref = _np_splat(h, w, gve, u, 2)
    for gve_arg in (gve, _tuple_view(gve)):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        c2ImageD11.splat(rgba, gve_arg, u, 2)
        np.testing.assert_array_equal(rgba, ref)


# ---------------------------------------------------------------------------
# OpenMP 1T vs nT threading equivalence across all parallelized routines
# ---------------------------------------------------------------------------

def test_omp_1t_vs_nt_all_parallel_routines():
    n = 20000
    nt = c2ImageD11.cimaged11_omp_get_max_threads()
    nt_test = max(nt, 2)

    rng = np.random.RandomState(77)
    s64 = rng.rand(n) * 2048.0
    f64 = rng.rand(n) * 2048.0
    xpos64 = rng.randn(n) * 20.0
    p = np.array([1024.0, 1024.0, 0.075, 0.075], dtype=np.float64)
    r = np.array([1.0, 0.01, 0.0, 0.0, 1.0, 0.02, 0.0, 0.0, 1.0], dtype=np.float64)
    dist = np.array([150000.0, 0.0, 0.0], dtype=np.float64)

    xl64 = _np_compute_xlylzl(s64, f64, p, r, dist)
    om64 = rng.rand(n) * 360.0 - 180.0
    t = np.array([5.0, -3.0, 2.0], dtype=np.float64)
    ubi, ub, gv64, _ = _gen_crystal(n, dtype=np.float64, seed=78)
    gv32 = gv64.astype(np.float32)

    def _run_all(threads):
        c2ImageD11.cimaged11_omp_set_num_threads(threads)
        res = {}
        # compute_xlylzl & xpos_variable
        a = np.empty((n, 3), dtype=np.float64)
        c2ImageD11.compute_xlylzl(s64, f64, p, r, dist, a)
        res["xl_aos"] = a
        b = _tuple_view(np.empty((n, 3), dtype=np.float32))
        c2ImageD11.compute_xlylzl_xpos_variable(s64, f64, p, r, dist, xpos64, b)
        res["xlv_tup32"] = _from_tuple(b, np.float32)

        # compute_geometry & compute_gv
        geo = _tuple_view(np.empty((n, 6), dtype=np.float64))
        c2ImageD11.compute_geometry(_tuple_view(xl64), om64, 1.0, 0.7, 2.0, -1.0, t, geo)
        res["geo_tup"] = _from_tuple(geo, np.float64)
        gv_o = np.empty((n, 3), dtype=np.float32)
        c2ImageD11.compute_gv(xl64.astype(np.float32), om64, 1.0, 0.7, 2.0, -1.0, t, gv_o)
        res["gv_32"] = gv_o

        # score & score_and_refine
        res["score_64"] = c2ImageD11.score(ubi, _tuple_view(gv64), 0.05)
        res["score_32"] = c2ImageD11.score(ubi, _tuple_view(gv32), 0.05)
        u_sar = ubi.copy()
        res["sar_tup"] = c2ImageD11.score_and_refine(u_sar, _tuple_view(gv64), 0.05)
        res["sar_ubi"] = u_sar

        # score_and_assign
        d = np.full(n, 1e6, dtype=np.float64)
        l = np.full(n, -1, dtype=np.int32)
        res["sa_n"] = c2ImageD11.score_and_assign(ubi, _tuple_view(gv32), 0.05, d, l, 4)
        res["sa_d"] = d
        res["sa_l"] = l

        # score_gvec_z
        g0 = np.zeros((n, 3), dtype=np.float64)
        g1 = np.zeros((n, 3), dtype=np.float64)
        g2 = np.zeros((n, 3), dtype=np.float64)
        e1 = np.empty((n, 3), dtype=np.float64)
        c2ImageD11.score_gvec_z(ubi, ub, gv64, g0, g1, g2, e1, 1)
        res["sgz_e1"] = e1
        e0_tup = tuple(np.empty(n, dtype=np.float64) for _ in range(3))
        c2ImageD11.score_gvec_z(ubi, ub, _tuple_view(gv64), _tuple_view(g0), _tuple_view(g1), _tuple_view(g2), e0_tup, 0)
        res["sgz_e0"] = _from_tuple(e0_tup, np.float64)
        return res

    try:
        r1 = _run_all(1)
        rn = _run_all(nt_test)
    finally:
        c2ImageD11.cimaged11_omp_set_num_threads(nt)

    np.testing.assert_allclose(r1["xl_aos"], rn["xl_aos"], rtol=0, atol=0)
    np.testing.assert_allclose(r1["xlv_tup32"], rn["xlv_tup32"], rtol=0, atol=0)
    np.testing.assert_allclose(r1["geo_tup"], rn["geo_tup"], rtol=0, atol=0)
    np.testing.assert_allclose(r1["gv_32"], rn["gv_32"], rtol=0, atol=0)
    assert r1["score_64"] == rn["score_64"]
    assert r1["score_32"] == rn["score_32"]
    assert r1["sar_tup"][0] == rn["sar_tup"][0]
    np.testing.assert_allclose(r1["sar_tup"][1], rn["sar_tup"][1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r1["sar_ubi"], rn["sar_ubi"], rtol=1e-12, atol=1e-12)
    assert r1["sa_n"] == rn["sa_n"]
    np.testing.assert_array_equal(r1["sa_l"], rn["sa_l"])
    np.testing.assert_allclose(r1["sa_d"], rn["sa_d"], rtol=0, atol=0)
    np.testing.assert_allclose(r1["sgz_e1"], rn["sgz_e1"], rtol=0, atol=0)
    np.testing.assert_allclose(r1["sgz_e0"], rn["sgz_e0"], rtol=0, atol=0)
