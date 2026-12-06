"""Tests for unified planes AoS/SoA/tuple/strided zero-copy dispatch across all 10 routines."""
from __future__ import absolute_import, division, print_function, unicode_literals

import struct
import numpy as np
import pytest

import c2ImageD11

try:
    INT_TYPES = (int, long)  # noqa: F821 (Python 2)
except NameError:
    INT_TYPES = (int,)


ALL_N = (0, 1, 3, 17, 100, 12000)
MED_N = (0, 1, 3, 17, 100)


def _make_aos_input(aos, layout_name):
    """Build one of the 6 zero-copy views from an (n, K) AoS reference array."""
    n, k = aos.shape
    dt = aos.dtype
    if layout_name == "aos_c":
        return np.ascontiguousarray(aos, dtype=dt)
    if layout_name == "aos_f":
        # (K, n) F-order: memory is interleaved AoS
        return np.ascontiguousarray(aos, dtype=dt).T
    if layout_name == "soa_c":
        return np.ascontiguousarray(aos.T, dtype=dt)
    if layout_name == "soa_f":
        # Equivalent to np.transpose((c0, c1, ...)) when arrays are 1D C-contiguous
        return np.ascontiguousarray(aos.T, dtype=dt).T
    if layout_name == "tuple_1d":
        return tuple(np.ascontiguousarray(aos[:, c], dtype=dt) for c in range(k))
    if layout_name == "strided_2d":
        pad = np.empty((k, n + 5), dtype=dt)
        pad[:, 2:2 + n] = aos.T
        return pad[:, 2:2 + n]
    raise ValueError("unknown layout: %s" % (layout_name,))


def _make_empty_output(n, k, dt, layout_name, fill_val=0.0):
    """Allocate output buffer in the requested layout and return (arg, reader)."""
    if layout_name == "aos_c":
        buf = np.full((n, k), fill_val, dtype=dt, order="C")
        return buf, lambda: buf
    if layout_name == "aos_f":
        base = np.full((n, k), fill_val, dtype=dt, order="C")
        view = base.T
        return view, lambda: base
    if layout_name == "soa_c":
        buf = np.full((k, n), fill_val, dtype=dt, order="C")
        return buf, lambda: np.ascontiguousarray(buf.T)
    if layout_name == "soa_f":
        base = np.full((k, n), fill_val, dtype=dt, order="C")
        view = base.T
        return view, lambda: np.ascontiguousarray(view)
    if layout_name == "tuple_1d":
        cols = tuple(np.full(n, fill_val, dtype=dt) for _ in range(k))
        return cols, lambda: np.column_stack(cols) if n > 0 else np.empty((0, k), dtype=dt)
    if layout_name == "strided_2d":
        pad = np.full((k, n + 5), fill_val, dtype=dt)
        view = pad[:, 2:2 + n]
        return view, lambda: np.ascontiguousarray(view.T)
    raise ValueError("unknown layout: %s" % (layout_name,))


def _layouts_for(n, k):
    """Layouts that unambiguously represent (n, k) vectors."""
    if n == k:
        # C-order (k, k) is AoS by convention; F-order (k, k) is SoA
        return ("aos_c", "soa_f", "tuple_1d")
    return ("aos_c", "aos_f", "soa_c", "soa_f", "tuple_1d", "strided_2d")


def _make_crystal_data(n, dtype=np.float64, seed=42):
    rng = np.random.RandomState(seed)
    b_mat = np.eye(3) / 4.06
    u_mat, _ = np.linalg.qr(rng.randn(3, 3))
    ub = np.dot(u_mat, b_mat)
    ubi = np.linalg.inv(ub)
    hkls = rng.randint(-6, 7, size=(n, 3)).astype(np.float64)
    if n > 0:
        # Ensure non-zero norms and small noise
        hkls[hkls[:, 0] == 0, 0] = 1.0
        noise = rng.randn(n, 3) * 0.005
        gv_64 = np.dot(hkls, ub.T) + noise
    else:
        gv_64 = np.empty((0, 3), dtype=np.float64)
    return ubi, ub, np.ascontiguousarray(gv_64, dtype=dtype)


def _read_perf_count(mod, ol_symbol):
    ptr = getattr(mod, ol_symbol)
    buf = bytearray(128)
    mod._c2py_perf_read(int(ptr), buf)
    return struct.unpack_from("Q", buf)[0]


def test_soa_functions_removed():
    assert not hasattr(c2ImageD11, "compute_geometry_soa")
    assert not hasattr(c2ImageD11, "compute_gv_soa")
    assert not hasattr(c2ImageD11._cImageD11, "compute_geometry_soa")
    assert not hasattr(c2ImageD11._cImageD11, "compute_gv_soa")


@pytest.mark.parametrize("n", ALL_N)
@pytest.mark.parametrize("dt_in", [np.float64, np.float32])
@pytest.mark.parametrize("dt_out", [np.float64, np.float32])
def test_compute_xlylzl_and_xpos_variable_layouts(n, dt_in, dt_out):
    rng = np.random.RandomState(100 + n)
    s = (rng.rand(n) * 2048.0).astype(dt_in)
    f = (rng.rand(n) * 2048.0).astype(dt_in)
    xpos = (rng.randn(n) * 50.0).astype(dt_in)
    p = np.array([1024.0, 1024.0, 0.075, 0.075], dtype=np.float64)
    r = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    dist = np.array([150000.0, 0.0, 0.0], dtype=np.float64)

    ref_out, read_ref = _make_empty_output(n, 3, dt_out, "aos_c")
    c2ImageD11.compute_xlylzl(s, f, p, r, dist, ref_out)
    ref = read_ref()

    ref_var, read_ref_var = _make_empty_output(n, 3, dt_out, "aos_c")
    c2ImageD11.compute_xlylzl_xpos_variable(s, f, p, r, dist, xpos, ref_var)
    ref_v = read_ref_var()

    for layout in _layouts_for(n, 3):
        out_arg, read_out = _make_empty_output(n, 3, dt_out, layout)
        c2ImageD11.compute_xlylzl(s, f, p, r, dist, out_arg)
        np.testing.assert_allclose(read_out(), ref, rtol=0, atol=0)

        out_var, read_var = _make_empty_output(n, 3, dt_out, layout)
        c2ImageD11.compute_xlylzl_xpos_variable(s, f, p, r, dist, xpos, out_var)
        np.testing.assert_allclose(read_var(), ref_v, rtol=0, atol=0)


@pytest.mark.parametrize("n", ALL_N)
@pytest.mark.parametrize("combo", [
    (np.float64, np.float64, np.float64),
    (np.float32, np.float32, np.float32),
    (np.float32, np.float64, np.float32),
])
def test_compute_geometry_layouts(n, combo):
    dt_x, dt_om, dt_out = combo
    rng = np.random.RandomState(200 + n)
    xl_aos = (rng.randn(n, 3) * 100.0 + np.array([150000.0, 10.0, -5.0])).astype(dt_x)
    omega = (rng.rand(n) * 360.0 - 180.0).astype(dt_om)
    t = np.array([0.05, -0.02, 0.01], dtype=np.float64)

    ref_buf = np.empty((n, 6), dtype=dt_out)
    c2ImageD11.compute_geometry(xl_aos, omega, 1.0, 0.3, 1.2, -0.5, t, ref_buf)

    in_layouts = _layouts_for(n, 3)
    out_layouts = _layouts_for(n, 6)
    for in_lay in in_layouts:
        xl_view = _make_aos_input(xl_aos, in_lay)
        for out_lay in out_layouts:
            out_arg, read_out = _make_empty_output(n, 6, dt_out, out_lay)
            c2ImageD11.compute_geometry(xl_view, omega, 1.0, 0.3, 1.2, -0.5, t, out_arg)
            np.testing.assert_allclose(read_out(), ref_buf, rtol=0, atol=0)


@pytest.mark.parametrize("n", ALL_N)
@pytest.mark.parametrize("combo", [
    (np.float64, np.float64, np.float64),
    (np.float32, np.float32, np.float32),
    (np.float32, np.float64, np.float32),
])
def test_compute_gv_layouts(n, combo):
    dt_x, dt_om, dt_gv = combo
    rng = np.random.RandomState(300 + n)
    xl_aos = (rng.randn(n, 3) * 100.0 + np.array([150000.0, 10.0, -5.0])).astype(dt_x)
    omega = (rng.rand(n) * 360.0 - 180.0).astype(dt_om)
    t = np.array([0.05, -0.02, 0.01], dtype=np.float64)

    ref_buf = np.empty((n, 3), dtype=dt_gv)
    c2ImageD11.compute_gv(xl_aos, omega, -1.0, 0.7, 0.5, 0.25, t, ref_buf)

    layouts = _layouts_for(n, 3)
    for in_lay in layouts:
        xl_view = _make_aos_input(xl_aos, in_lay)
        for out_lay in layouts:
            gv_arg, read_gv = _make_empty_output(n, 3, dt_gv, out_lay)
            c2ImageD11.compute_gv(xl_view, omega, -1.0, 0.7, 0.5, 0.25, t, gv_arg)
            np.testing.assert_allclose(read_gv(), ref_buf, rtol=0, atol=0)


@pytest.mark.parametrize("n", ALL_N)
@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_score_and_refine_and_score_layouts(n, dt):
    ubi, _, gv_aos = _make_crystal_data(n, dtype=dt, seed=400 + n)
    tol = 0.05

    ref_score = c2ImageD11.score(ubi, gv_aos, tol)
    ref_ubi = ubi.copy()
    ref_n, ref_s = c2ImageD11.score_and_refine(ref_ubi, gv_aos, tol)

    for lay in _layouts_for(n, 3):
        gv_view = _make_aos_input(gv_aos, lay)
        cnt = c2ImageD11.score(ubi, gv_view, tol)
        assert type(cnt) in INT_TYPES
        assert cnt == ref_score

        u = ubi.copy()
        nn, ss = c2ImageD11.score_and_refine(u, gv_view, tol)
        assert nn == ref_n
        np.testing.assert_allclose(ss, ref_s, rtol=1e-6 if dt == np.float32 else 1e-12, atol=1e-12)
        np.testing.assert_allclose(u, ref_ubi, rtol=1e-6 if dt == np.float32 else 1e-12, atol=1e-12)


@pytest.mark.parametrize("n", MED_N)
@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_score_and_assign_layouts(n, dt):
    ubi, _, gv_aos = _make_crystal_data(n, dtype=dt, seed=500 + n)
    tol = 0.05
    drlv2_init = np.full(n, 1e6, dtype=np.float64)
    labels_init = np.full(n, -1, dtype=np.int32)

    drlv2_ref = drlv2_init.copy()
    labels_ref = labels_init.copy()
    n_ref = c2ImageD11.score_and_assign(ubi, gv_aos, tol, drlv2_ref, labels_ref, 7)

    for lay in _layouts_for(n, 3):
        gv_view = _make_aos_input(gv_aos, lay)
        drlv2 = drlv2_init.copy()
        labels = labels_init.copy()
        nn = c2ImageD11.score_and_assign(ubi, gv_view, tol, drlv2, labels, 7)
        assert nn == n_ref
        np.testing.assert_array_equal(labels, labels_ref)
        np.testing.assert_allclose(drlv2, drlv2_ref, rtol=0, atol=0)


@pytest.mark.parametrize("n", MED_N)
@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_refine_assigned_layouts(n, dt):
    ubi, _, gv_aos = _make_crystal_data(n, dtype=dt, seed=600 + n)
    labels = np.zeros(n, dtype=np.int32)
    if n > 2:
        labels[::2] = 3
    else:
        labels[:] = 3

    ubi_ref = ubi.copy()
    npk_ref, dr_ref = c2ImageD11.refine_assigned(ubi_ref, gv_aos, labels, 3)

    for lay in _layouts_for(n, 3):
        gv_view = _make_aos_input(gv_aos, lay)
        u = ubi.copy()
        npk, dr = c2ImageD11.refine_assigned(u, gv_view, labels, 3)
        assert npk == npk_ref
        np.testing.assert_allclose(dr, dr_ref, rtol=0, atol=0)
        np.testing.assert_allclose(u, ubi_ref, rtol=0, atol=0)


@pytest.mark.parametrize("n", MED_N)
@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_splat_layouts(n, dt):
    rng = np.random.RandomState(700 + n)
    gve_aos = rng.randn(n, 3).astype(dt)
    u = np.array([0.05, 0.0, 0.0, 0.0, -0.05, 0.0, 0.0, 0.0, 0.1], dtype=np.float64)

    rgba_ref = np.zeros((64, 64, 4), dtype=np.uint8)
    c2ImageD11.splat(rgba_ref, gve_aos, u, 1)

    for lay in _layouts_for(n, 3):
        gve_view = _make_aos_input(gve_aos, lay)
        rgba = np.zeros((64, 64, 4), dtype=np.uint8)
        c2ImageD11.splat(rgba, gve_view, u, 1)
        np.testing.assert_array_equal(rgba, rgba_ref)


@pytest.mark.parametrize("n", MED_N)
@pytest.mark.parametrize("dt", [np.float64, np.float32])
def test_score_gvec_z_layouts(n, dt):
    ubi, ub, gv_aos = _make_crystal_data(n, dtype=dt, seed=800 + n)

    g0_ref = np.empty((n, 3), dtype=dt)
    g1_ref = np.empty((n, 3), dtype=dt)
    g2_ref = np.empty((n, 3), dtype=dt)
    e_ref = np.empty((n, 3), dtype=dt)
    c2ImageD11.score_gvec_z(ubi, ub, gv_aos, g0_ref, g1_ref, g2_ref, e_ref, 1)

    # recompute=0 reference
    e_ref0 = np.empty((n, 3), dtype=dt)
    c2ImageD11.score_gvec_z(ubi, ub, gv_aos, g0_ref, g1_ref, g2_ref, e_ref0, 0)

    for lay in _layouts_for(n, 3):
        gv_view = _make_aos_input(gv_aos, lay)
        g0_a, r_g0 = _make_empty_output(n, 3, dt, lay)
        g1_a, r_g1 = _make_empty_output(n, 3, dt, lay)
        g2_a, r_g2 = _make_empty_output(n, 3, dt, lay)
        e_a, r_e = _make_empty_output(n, 3, dt, lay)
        c2ImageD11.score_gvec_z(ubi, ub, gv_view, g0_a, g1_a, g2_a, e_a, 1)
        np.testing.assert_allclose(r_g0(), g0_ref, rtol=0, atol=0)
        np.testing.assert_allclose(r_g1(), g1_ref, rtol=0, atol=0)
        np.testing.assert_allclose(r_g2(), g2_ref, rtol=0, atol=0)
        np.testing.assert_allclose(r_e(), e_ref, rtol=0, atol=0)

        e_a0, r_e0 = _make_empty_output(n, 3, dt, lay)
        c2ImageD11.score_gvec_z(ubi, ub, gv_view, g0_a, g1_a, g2_a, e_a0, 0)
        np.testing.assert_allclose(r_e0(), e_ref0, rtol=0, atol=0)


def test_disambiguation_3x3_c_vs_f():
    """Verify C-order (3,3) -> AoS and F-order np.transpose((x,y,z)) / tuple -> SoA."""
    b_mat = np.eye(3) / 4.06
    ubi = np.linalg.inv(b_mat)  # 4.06 * I
    # Asymmetric 3 vectors:
    # row 0 = [1/4.06, 0, 0] -> exact integer hkl [1, 0, 0]
    # row 1 = [0, 2/4.06, 0] -> exact integer hkl [0, 2, 0]
    # row 2 = [0, 0, 3/4.06] -> exact integer hkl [0, 0, 3]
    # Note gx = [1, 0, 0]/4.06, gy = [0, 2, 0]/4.06, gz = [0, 0, 3]/4.06
    # Asymmetric perturbation so rows != cols when scaled differently:
    gx = np.array([1.0 / 4.06, 0.5 / 4.06, 0.5 / 4.06], dtype=np.float64)
    gy = np.array([0.0, 2.0 / 4.06, 0.0], dtype=np.float64)
    gz = np.array([0.0, 0.0, 3.0 / 4.06], dtype=np.float64)
    # Row 0 = (1/4.06, 0, 0) -> matches tol=0.05
    # Row 1 = (0.5/4.06, 2/4.06, 0) -> misses (err 0.5)
    # Row 2 = (0.5/4.06, 0, 3/4.06) -> misses (err 0.5)
    # Total indexed = 1.
    # Notice its transpose C-order has col/row mixed: row 1 becomes (0, 2/4.06, 0) -> 2 indexed!
    aos_c = np.ascontiguousarray(np.column_stack((gx, gy, gz)))  # shape (3, 3) C-order
    soa_f = np.transpose((gx, gy, gz))  # shape (3, 3) F-order
    assert aos_c.flags["C_CONTIGUOUS"]
    assert soa_f.flags["F_CONTIGUOUS"]

    # score: both aos_c (row-wise AoS) and soa_f / (gx, gy, gz) (SoA) see the same 3 vectors -> 1
    assert c2ImageD11.score(ubi, aos_c, 0.05) == 1
    assert c2ImageD11.score(ubi, soa_f, 0.05) == 1
    assert c2ImageD11.score(ubi, (gx, gy, gz), 0.05) == 1

    # score_and_refine
    u1, u2, u3 = ubi.copy(), ubi.copy(), ubi.copy()
    assert c2ImageD11.score_and_refine(u1, aos_c, 0.05) == c2ImageD11.score_and_refine(u2, soa_f, 0.05)
    assert c2ImageD11.score_and_refine(u1, aos_c, 0.05) == c2ImageD11.score_and_refine(u3, (gx, gy, gz), 0.05)

    # compute_gv on 3x3
    omega = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    t = np.zeros(3, dtype=np.float64)
    xl_c = aos_c * 1000.0
    xl_f = np.transpose((xl_c[:, 0].copy(), xl_c[:, 1].copy(), xl_c[:, 2].copy()))
    gv_out_c = np.empty((3, 3), dtype=np.float64)
    gv_out_f = np.empty((3, 3), dtype=np.float64, order="F")
    c2ImageD11.compute_gv(xl_c, omega, 1.0, 0.5, 1.0, 0.5, t, gv_out_c)
    c2ImageD11.compute_gv(xl_f, omega, 1.0, 0.5, 1.0, 0.5, t, gv_out_f)
    np.testing.assert_allclose(gv_out_f, gv_out_c, rtol=0, atol=0)

    # compute_xlylzl on 3x3
    p = np.array([10.0, 10.0, 0.1, 0.1], dtype=np.float64)
    r = np.eye(3, dtype=np.float64).ravel()
    dist = np.array([100.0, 0.0, 0.0], dtype=np.float64)
    sf = np.array([11.0, 12.0, 13.0], dtype=np.float64)
    ff = np.array([5.0, 9.0, 14.0], dtype=np.float64)
    res_c = np.empty((3, 3), dtype=np.float64)
    res_f = np.empty((3, 3), dtype=np.float64, order="F")
    c2ImageD11.compute_xlylzl(sf, ff, p, r, dist, res_c)
    c2ImageD11.compute_xlylzl(sf, ff, p, r, dist, res_f)
    np.testing.assert_allclose(res_f, res_c, rtol=0, atol=0)


def test_overload_dispatch_counters_and_fallback_symbols():
    """Verify AoS vs SoA overload counters fire appropriately and scalar SoA symbols exist."""
    mod = c2ImageD11._cImageD11
    for sym in (
        "_c2py_ol_ptr_score__score_f64_soa",
        "_c2py_ol_ptr_score__score_f32_soa",
        "_c2py_ol_ptr_score_and_refine__score_and_refine_f64_soa",
        "_c2py_ol_ptr_score_and_refine__score_and_refine_f32_soa",
    ):
        assert hasattr(mod, sym), "Missing scalar SoA symbol: %s" % (sym,)

    if not mod._c2py_perf_get_enabled():
        mod._c2py_perf_set_enabled(1)

    # compute_gv AoS->SoA mixed dispatch
    xl = np.ones((10, 3), dtype=np.float64) * 100.0
    om = np.zeros(10, dtype=np.float64)
    t = np.zeros(3, dtype=np.float64)
    gx, gy, gz = np.empty(10), np.empty(10), np.empty(10)
    sym_mixed = "_c2py_ol_ptr_compute_gv__compute_gv_aos_soa_f64"
    before = _read_perf_count(mod, sym_mixed)
    c2ImageD11.compute_gv(xl, om, 1.0, 0.5, 0.0, 0.0, t, (gx, gy, gz))
    after = _read_perf_count(mod, sym_mixed)
    assert after == before + 1

    # compute_geometry SoA->AoS mixed dispatch
    out_aos = np.empty((10, 6), dtype=np.float64)
    sym_geom_mixed = "_c2py_ol_ptr_compute_geometry__compute_geometry_soa_aos_f64"
    b2 = _read_perf_count(mod, sym_geom_mixed)
    c2ImageD11.compute_geometry((gx, gy, gz), om, 1.0, 0.5, 0.0, 0.0, t, out_aos)
    a2 = _read_perf_count(mod, sym_geom_mixed)
    assert a2 == b2 + 1


def test_error_rejections():
    """Verify invalid tuples, shapes, strides, dtypes, and aliasing are rejected."""
    ubi = np.eye(3, dtype=np.float64)
    gx = np.ones(10, dtype=np.float64)
    gy = np.ones(10, dtype=np.float64)
    gz = np.ones(10, dtype=np.float64)

    # Wrong tuple arity
    with pytest.raises((ValueError, TypeError)):
        c2ImageD11.score(ubi, (gx, gy), 0.1)
    with pytest.raises((ValueError, TypeError)):
        c2ImageD11.score(ubi, (gx, gy, gz, gx), 0.1)

    # Mismatched plane lengths in tuple
    with pytest.raises((ValueError, TypeError)):
        c2ImageD11.score(ubi, (gx, gy[:-1], gz), 0.1)

    # Non-contiguous inner stride in tuple
    wide = np.ones(20, dtype=np.float64)
    with pytest.raises((ValueError, TypeError)):
        c2ImageD11.score(ubi, (wide[::2], gy, gz), 0.1)

    # Wrong 2D shape
    with pytest.raises((ValueError, TypeError)):
        c2ImageD11.score(ubi, np.ones((10, 4), dtype=np.float64), 0.1)

    # Unsupported dtype in tuple or array
    with pytest.raises((ValueError, TypeError)):
        c2ImageD11.score(ubi, np.ones((10, 3), dtype=np.int32), 0.1)
    with pytest.raises((ValueError, TypeError)):
        c2ImageD11.score(ubi, (gx, gy.astype(np.float32), gz), 0.1)

    # Mismatched n across arguments
    om_bad = np.zeros(8, dtype=np.float64)
    t = np.zeros(3, dtype=np.float64)
    out_good = np.empty((10, 3), dtype=np.float64)
    with pytest.raises((ValueError, TypeError)):
        c2ImageD11.compute_gv((gx, gy, gz), om_bad, 1.0, 0.5, 0.0, 0.0, t, out_good)

    # 1D ubi rejected
    with pytest.raises(ValueError):
        c2ImageD11.score(np.ones(9, dtype=np.float64), (gx, gy, gz), 0.1)

    # Writable aliasing check between xlylzl and writable gv
    om = np.zeros(10, dtype=np.float64)
    with pytest.raises((ValueError, RuntimeError)):
        c2ImageD11.compute_gv((gx, gy, gz), om, 1.0, 0.5, 0.0, 0.0, t, (gx, gy, gz))
