#include "cImageD11.h"
#include "ImageD11_cmath.h"

/* C2PY_BEGIN
 * {
 *     "py_sig": "compute_xlylzl(s: buffer, f: buffer, p: buffer, r: buffer, dist: buffer, xlylzl: buffer) -> void",
 *     "tags": ["Scattering geometry"],
 *     "layout": "xlylzl accepts (n,3) AoS, (3,n) SoA, (n,3) F-order, or 3-tuple (xl,yl,zl)",
 *     "doc": "compute_xlylzl finds spot positions in the laboratory frame using packed parameters.",
 *     "params": {
 *         "s": "Slow-scan pixel positions (float64 or float32).",
 *         "f": "Fast-scan pixel positions (float64 or float32, same size as s).",
 *         "p": "Detector params (4): [s_cen, f_cen, s_size, f_size].",
 *         "r": "Rotation matrix (9): det(rotation)*flip.",
 *         "dist": "Detector distance (3): [dx, dy, dz].",
 *         "xlylzl": "Output spot positions: (n,3) AoS, (3,n) SoA, or 3-tuple (xl,yl,zl).",
 *     },
 *     "planes": {"xlylzl": 3},
 *     "checks": [
 *         "f.n == s.n",
 *         "p.format == 'd'", "p.n == 4",
 *         "r.format == 'd'", "r.n == 9",
 *         "dist.format == 'd'", "dist.n == 3",
 *         "xlylzl.n == 3 * s.n",
 *     ],
 *     "gil_release": true,
 *     "default_raise": "ValueError: expected s, f (float64/float32) and xlylzl as (n,3), (3,n), or 3-tuple of 1D float64/float32 buffers",
 *     "c_overloads": [
 *         {
 *             "when": "s.format == 'd' and f.format == 'd' and xlylzl.format == 'd' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3)",
 *             "sig": "void compute_xlylzl(const double *s, const double *f, const double p[4], const double r[9], const double dist[3], double *xlylzl, intptr_t n)",
 *             "map": {"s": "s.ptr", "f": "f.ptr", "p": "p.ptr", "r": "r.ptr", "dist": "dist.ptr", "xlylzl": "xlylzl.ptr", "n": "s.n"},
 *         },
 *         {
 *             "when": "s.format == 'd' and f.format == 'd' and xlylzl.format == 'd'",
 *             "sig": "void compute_xlylzl_soa(const double *s, const double *f, const double p[4], const double r[9], const double dist[3], double *xl, double *yl, double *zl, intptr_t n)",
 *             "map": {"s": "s.ptr", "f": "f.ptr", "p": "p.ptr", "r": "r.ptr", "dist": "dist.ptr", "xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "n": "s.n"},
 *         },
 *         {
 *             "when": "s.format == 'f' and f.format == 'f' and xlylzl.format == 'f' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3)",
 *             "sig": "void compute_xlylzl_f32(const float *s, const float *f, const double p[4], const double r[9], const double dist[3], float *xlylzl, intptr_t n)",
 *             "map": {"s": "s.ptr", "f": "f.ptr", "p": "p.ptr", "r": "r.ptr", "dist": "dist.ptr", "xlylzl": "xlylzl.ptr", "n": "s.n"},
 *         },
 *         {
 *             "when": "s.format == 'f' and f.format == 'f' and xlylzl.format == 'f'",
 *             "sig": "void compute_xlylzl_f32_soa(const float *s, const float *f, const double p[4], const double r[9], const double dist[3], float *xl, float *yl, float *zl, intptr_t n)",
 *             "map": {"s": "s.ptr", "f": "f.ptr", "p": "p.ptr", "r": "r.ptr", "dist": "dist.ptr", "xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "n": "s.n"},
 *         },
 *         {
 *             "when": "s.format == 'd' and f.format == 'd' and xlylzl.format == 'f' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3)",
 *             "sig": "void compute_xlylzl_f64_f32(const double *s, const double *f, const double p[4], const double r[9], const double dist[3], float *xlylzl, intptr_t n)",
 *             "map": {"s": "s.ptr", "f": "f.ptr", "p": "p.ptr", "r": "r.ptr", "dist": "dist.ptr", "xlylzl": "xlylzl.ptr", "n": "s.n"},
 *         },
 *         {
 *             "when": "s.format == 'd' and f.format == 'd' and xlylzl.format == 'f'",
 *             "sig": "void compute_xlylzl_f64_f32_soa(const double *s, const double *f, const double p[4], const double r[9], const double dist[3], float *xl, float *yl, float *zl, intptr_t n)",
 *             "map": {"s": "s.ptr", "f": "f.ptr", "p": "p.ptr", "r": "r.ptr", "dist": "dist.ptr", "xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "n": "s.n"},
 *         },
 *         {
 *             "when": "s.format == 'f' and f.format == 'f' and xlylzl.format == 'd' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3)",
 *             "sig": "void compute_xlylzl_f32_f64(const float *s, const float *f, const double p[4], const double r[9], const double dist[3], double *xlylzl, intptr_t n)",
 *             "map": {"s": "s.ptr", "f": "f.ptr", "p": "p.ptr", "r": "r.ptr", "dist": "dist.ptr", "xlylzl": "xlylzl.ptr", "n": "s.n"},
 *         },
 *         {
 *             "when": "s.format == 'f' and f.format == 'f' and xlylzl.format == 'd'",
 *             "sig": "void compute_xlylzl_f32_f64_soa(const float *s, const float *f, const double p[4], const double r[9], const double dist[3], double *xl, double *yl, double *zl, intptr_t n)",
 *             "map": {"s": "s.ptr", "f": "f.ptr", "p": "p.ptr", "r": "r.ptr", "dist": "dist.ptr", "xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "n": "s.n"},
 *         },
 *     ],
 * }
 * C2PY_END
 */

template<typename TIn, typename TOut, bool SOA>
static void compute_xlylzl_impl(
    const TIn *__restrict s, const TIn *__restrict f, const double p[4],
    const double r[9], const double dist[3],
    TOut *__restrict x0, TOut *__restrict x1, TOut *__restrict x2, intptr_t n)
{
    double s_cen = p[0], f_cen = p[1], s_size = p[2], f_size = p[3];
    double r01 = r[1], r02 = r[2], d0 = dist[0];
    double r11 = r[4], r12 = r[5], d1 = dist[1];
    double r21 = r[7], r22 = r[8], d2 = dist[2];
    intptr_t i;
#pragma omp parallel for if(n > 5000)
    for (i = 0; i < n; i++) {
        double v1 = ((double)f[i] - f_cen) * f_size;
        double v2 = ((double)s[i] - s_cen) * s_size;
        TOut ox = (TOut)(r01 * v1 + r02 * v2 + d0);
        TOut oy = (TOut)(r11 * v1 + r12 * v2 + d1);
        TOut oz = (TOut)(r21 * v1 + r22 * v2 + d2);
        if (SOA) {
            x0[i] = ox;
            x1[i] = oy;
            x2[i] = oz;
        } else {
            x0[i * 3 + 0] = ox;
            x0[i * 3 + 1] = oy;
            x0[i * 3 + 2] = oz;
        }
    }
}

extern "C" void compute_xlylzl(
    const double *s, const double *f, const double p[4],
    const double r[9], const double dist[3], double *xlylzl, intptr_t n)
{
    compute_xlylzl_impl<double, double, false>(s, f, p, r, dist, xlylzl, NULL, NULL, n);
}

extern "C" void compute_xlylzl_soa(
    const double *s, const double *f, const double p[4],
    const double r[9], const double dist[3],
    double *xl, double *yl, double *zl, intptr_t n)
{
    compute_xlylzl_impl<double, double, true>(s, f, p, r, dist, xl, yl, zl, n);
}

extern "C" void compute_xlylzl_f32(
    const float *s, const float *f, const double p[4],
    const double r[9], const double dist[3], float *xlylzl, intptr_t n)
{
    compute_xlylzl_impl<float, float, false>(s, f, p, r, dist, xlylzl, NULL, NULL, n);
}

extern "C" void compute_xlylzl_f32_soa(
    const float *s, const float *f, const double p[4],
    const double r[9], const double dist[3],
    float *xl, float *yl, float *zl, intptr_t n)
{
    compute_xlylzl_impl<float, float, true>(s, f, p, r, dist, xl, yl, zl, n);
}

extern "C" void compute_xlylzl_f64_f32(
    const double *s, const double *f, const double p[4],
    const double r[9], const double dist[3], float *xlylzl, intptr_t n)
{
    compute_xlylzl_impl<double, float, false>(s, f, p, r, dist, xlylzl, NULL, NULL, n);
}

extern "C" void compute_xlylzl_f64_f32_soa(
    const double *s, const double *f, const double p[4],
    const double r[9], const double dist[3],
    float *xl, float *yl, float *zl, intptr_t n)
{
    compute_xlylzl_impl<double, float, true>(s, f, p, r, dist, xl, yl, zl, n);
}

extern "C" void compute_xlylzl_f32_f64(
    const float *s, const float *f, const double p[4],
    const double r[9], const double dist[3], double *xlylzl, intptr_t n)
{
    compute_xlylzl_impl<float, double, false>(s, f, p, r, dist, xlylzl, NULL, NULL, n);
}

extern "C" void compute_xlylzl_f32_f64_soa(
    const float *s, const float *f, const double p[4],
    const double r[9], const double dist[3],
    double *xl, double *yl, double *zl, intptr_t n)
{
    compute_xlylzl_impl<float, double, true>(s, f, p, r, dist, xl, yl, zl, n);
}
