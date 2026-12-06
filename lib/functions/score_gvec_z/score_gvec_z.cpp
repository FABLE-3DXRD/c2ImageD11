#include "cImageD11.h"
#include "ImageD11_cmath.h"

/* C2PY_BEGIN
 * {
 *     "py_sig": "score_gvec_z(ubi: buffer, ub: buffer, gv: buffer, g0: buffer, g1: buffer, g2: buffer, e: buffer, recompute: int) -> void",
 *     "tags": ["Scattering geometry"],
 *     "layout": "gv, g0, g1, g2, e all accept (ng,3) AoS, (3,ng) SoA, (ng,3) F-order, or 3-tuple (all AoS or all SoA)",
 *     "doc": "reads ubi, ub, gv and recompute\nif (recompute) it fills directions to project errors per peak:\n     g0 = gv / |gv|   = unit vector along g\n     g1 = gxy / |gxy| = unit vector perpendicular to z and g (omega)\n     g2 ... ought to be cross( g0, g1 ) ? (eta)\nFor all peaks it computes h = ubi.g, rounds to nearest ih = int(h)\nand then computes gcalc = ub.ih = dot( ub, ( round( dot( ubi, g) ) ) )\nThe error gv - gcalc is then projected into the co-ordinate system\ng0,g1,g2 for errors along g, z and the rhs\nBeware : work in progress. Is z always the right axis?",
 *     "params": {
 *         "ubi": "UBI matrix (9-element flattened double).",
 *         "ub": "UB matrix (9-element flattened double).",
 *         "gv": "Experimental g-vectors: (ng,3) AoS, (3,ng) SoA, or 3-tuple.",
 *         "g0": "Error along g component: (ng,3) AoS, (3,ng) SoA, or 3-tuple.",
 *         "g1": "Error along z component: (ng,3) AoS, (3,ng) SoA, or 3-tuple.",
 *         "g2": "Error along rhs component: (ng,3) AoS, (3,ng) SoA, or 3-tuple.",
 *         "e": "Output error array: (ng,3) AoS, (3,ng) SoA, or 3-tuple.",
 *         "recompute": "If non-zero, recompute g0/g1/g2 directions.",
 *     },
 *     "planes": {"gv": 3, "g0": 3, "g1": 3, "g2": 3, "e": 3},
 *     "checks": [
 *         "ubi.format == 'd'",
 *         "ubi.n == 9",
 *         "ub.format == 'd'",
 *         "ub.n == 9",
 *         "g0.n == gv.n",
 *         "g1.n == gv.n",
 *         "g2.n == gv.n",
 *         "e.n == gv.n",
 *     ],
 *     "gil_release": true,
 *     "default_raise": "ValueError: expected ubi/ub (3,3) float64 and matching gv/g0/g1/g2/e as all AoS or all SoA float64/float32",
 *     "c_overloads": [
 *         {
 *             "when": "ubi.format == 'd' and ub.format == 'd' and gv.format == 'd' and g0.format == 'd' and g1.format == 'd' and g2.format == 'd' and e.format == 'd' and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3) and g0.ndim == 2 and g0.fast_dim == 3 and (g0.slow_axis == 0 or g0.slow_dim != 3) and g1.ndim == 2 and g1.fast_dim == 3 and (g1.slow_axis == 0 or g1.slow_dim != 3) and g2.ndim == 2 and g2.fast_dim == 3 and (g2.slow_axis == 0 or g2.slow_dim != 3) and e.ndim == 2 and e.fast_dim == 3 and (e.slow_axis == 0 or e.slow_dim != 3)",
 *             "sig": "void score_gvec_z(const double ubi[3][3], const double ub[3][3], const double *gv, double *g0, double *g1, double *g2, double *e, int recompute, intptr_t n)",
 *             "map": {"ubi": "ubi.ptr", "ub": "ub.ptr", "gv": "gv.ptr", "g0": "g0.ptr", "g1": "g1.ptr", "g2": "g2.ptr", "e": "e.ptr", "recompute": "recompute", "n": "gv.slow_dim"},
 *         },
 *         {
 *             "when": "ubi.format == 'd' and ub.format == 'd' and gv.format == 'f' and g0.format == 'f' and g1.format == 'f' and g2.format == 'f' and e.format == 'f' and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3) and g0.ndim == 2 and g0.fast_dim == 3 and (g0.slow_axis == 0 or g0.slow_dim != 3) and g1.ndim == 2 and g1.fast_dim == 3 and (g1.slow_axis == 0 or g1.slow_dim != 3) and g2.ndim == 2 and g2.fast_dim == 3 and (g2.slow_axis == 0 or g2.slow_dim != 3) and e.ndim == 2 and e.fast_dim == 3 and (e.slow_axis == 0 or e.slow_dim != 3)",
 *             "sig": "void score_gvec_z_f32(const double ubi[3][3], const double ub[3][3], const float *gv, float *g0, float *g1, float *g2, float *e, int recompute, intptr_t n)",
 *             "map": {"ubi": "ubi.ptr", "ub": "ub.ptr", "gv": "gv.ptr", "g0": "g0.ptr", "g1": "g1.ptr", "g2": "g2.ptr", "e": "e.ptr", "recompute": "recompute", "n": "gv.slow_dim"},
 *         },
 *         {
 *             "when": "ubi.format == 'd' and ub.format == 'd' and gv.format == 'd' and g0.format == 'd' and g1.format == 'd' and g2.format == 'd' and e.format == 'd'",
 *             "sig": "void score_gvec_z_soa_f64(const double ubi[3][3], const double ub[3][3], const double *gvx, const double *gvy, const double *gvz, double *g0x, double *g0y, double *g0z, double *g1x, double *g1y, double *g1z, double *g2x, double *g2y, double *g2z, double *ex, double *ey, double *ez, int recompute, intptr_t n)",
 *             "map": {"ubi": "ubi.ptr", "ub": "ub.ptr", "gvx": "gv.plane[0]", "gvy": "gv.plane[1]", "gvz": "gv.plane[2]", "g0x": "g0.plane[0]", "g0y": "g0.plane[1]", "g0z": "g0.plane[2]", "g1x": "g1.plane[0]", "g1y": "g1.plane[1]", "g1z": "g1.plane[2]", "g2x": "g2.plane[0]", "g2y": "g2.plane[1]", "g2z": "g2.plane[2]", "ex": "e.plane[0]", "ey": "e.plane[1]", "ez": "e.plane[2]", "recompute": "recompute", "n": "gv.plane_n"},
 *         },
 *         {
 *             "when": "ubi.format == 'd' and ub.format == 'd' and gv.format == 'f' and g0.format == 'f' and g1.format == 'f' and g2.format == 'f' and e.format == 'f'",
 *             "sig": "void score_gvec_z_soa_f32(const double ubi[3][3], const double ub[3][3], const float *gvx, const float *gvy, const float *gvz, float *g0x, float *g0y, float *g0z, float *g1x, float *g1y, float *g1z, float *g2x, float *g2y, float *g2z, float *ex, float *ey, float *ez, int recompute, intptr_t n)",
 *             "map": {"ubi": "ubi.ptr", "ub": "ub.ptr", "gvx": "gv.plane[0]", "gvy": "gv.plane[1]", "gvz": "gv.plane[2]", "g0x": "g0.plane[0]", "g0y": "g0.plane[1]", "g0z": "g0.plane[2]", "g1x": "g1.plane[0]", "g1y": "g1.plane[1]", "g1z": "g1.plane[2]", "g2x": "g2.plane[0]", "g2y": "g2.plane[1]", "g2z": "g2.plane[2]", "ex": "e.plane[0]", "ey": "e.plane[1]", "ez": "e.plane[2]", "recompute": "recompute", "n": "gv.plane_n"},
 *         }
 *     ],
 * }
 * C2PY_END
 */

template<typename T, bool SOA>
static void score_gvec_z_impl(
    const double ubi[3][3], const double ub[3][3],
    const T *__restrict gvx, const T *__restrict gvy, const T *__restrict gvz,
    T *__restrict g0x, T *__restrict g0y, T *__restrict g0z,
    T *__restrict g1x, T *__restrict g1y, T *__restrict g1z,
    T *__restrict g2x, T *__restrict g2y, T *__restrict g2z,
    T *__restrict ex, T *__restrict ey, T *__restrict ez,
    int recompute, intptr_t n)
{
    intptr_t i;
#pragma omp parallel for private(i)
    for (i = 0; i < n; i++) {
        double g[3], h[3], d[3], v0[3], v1[3], v2[3];
        if (SOA) {
            g[0] = (double)gvx[i];
            g[1] = (double)gvy[i];
            g[2] = (double)gvz[i];
        } else {
            g[0] = (double)gvx[i * 3];
            g[1] = (double)gvx[i * 3 + 1];
            g[2] = (double)gvx[i * 3 + 2];
        }
        if (recompute) {
            double t = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            if (t == 0.0) {
                if (SOA) {
                    ex[i] = T(0); ey[i] = T(0); ez[i] = T(0);
                } else {
                    ex[i * 3] = ex[i * 3 + 1] = ex[i * 3 + 2] = T(0);
                }
                continue;
            }
            t = 1. / sqrt(t);
            v0[0] = g[0] * t;
            v0[1] = g[1] * t;
            v0[2] = g[2] * t;
            double txy = g[0] * g[0] + g[1] * g[1];
            t = 1. / sqrt(txy);
            v1[0] = -g[1] * t;
            v1[1] = g[0] * t;
            v1[2] = 0.;
            t = 1. / sqrt(g[0] * g[0] * g[2] * g[2] +
                          g[1] * g[1] * g[2] * g[2] + txy * txy);
            v2[0] = g[0] * g[2] * t;
            v2[1] = g[1] * g[2] * t;
            v2[2] = -(g[0] * g[0] + g[1] * g[1]) * t;
            if (SOA) {
                g0x[i] = (T)v0[0]; g0y[i] = (T)v0[1]; g0z[i] = (T)v0[2];
                g1x[i] = (T)v1[0]; g1y[i] = (T)v1[1]; g1z[i] = (T)v1[2];
                g2x[i] = (T)v2[0]; g2y[i] = (T)v2[1]; g2z[i] = (T)v2[2];
            } else {
                g0x[i * 3] = (T)v0[0]; g0x[i * 3 + 1] = (T)v0[1]; g0x[i * 3 + 2] = (T)v0[2];
                g1x[i * 3] = (T)v1[0]; g1x[i * 3 + 1] = (T)v1[1]; g1x[i * 3 + 2] = (T)v1[2];
                g2x[i * 3] = (T)v2[0]; g2x[i * 3 + 1] = (T)v2[1]; g2x[i * 3 + 2] = (T)v2[2];
            }
        } else {
            if (SOA) {
                v0[0] = (double)g0x[i]; v0[1] = (double)g0y[i]; v0[2] = (double)g0z[i];
                v1[0] = (double)g1x[i]; v1[1] = (double)g1y[i]; v1[2] = (double)g1z[i];
                v2[0] = (double)g2x[i]; v2[1] = (double)g2y[i]; v2[2] = (double)g2z[i];
            } else {
                v0[0] = (double)g0x[i * 3]; v0[1] = (double)g0x[i * 3 + 1]; v0[2] = (double)g0x[i * 3 + 2];
                v1[0] = (double)g1x[i * 3]; v1[1] = (double)g1x[i * 3 + 1]; v1[2] = (double)g1x[i * 3 + 2];
                v2[0] = (double)g2x[i * 3]; v2[1] = (double)g2x[i * 3 + 1]; v2[2] = (double)g2x[i * 3 + 2];
            }
        }

        h[0] = (double)conv_double_to_int_fast(
            ubi[0][0] * g[0] + ubi[0][1] * g[1] + ubi[0][2] * g[2]);
        h[1] = (double)conv_double_to_int_fast(
            ubi[1][0] * g[0] + ubi[1][1] * g[1] + ubi[1][2] * g[2]);
        h[2] = (double)conv_double_to_int_fast(
            ubi[2][0] * g[0] + ubi[2][1] * g[1] + ubi[2][2] * g[2]);

        d[0] = ub[0][0] * h[0] + ub[0][1] * h[1] + ub[0][2] * h[2] - g[0];
        d[1] = ub[1][0] * h[0] + ub[1][1] * h[1] + ub[1][2] * h[2] - g[1];
        d[2] = ub[2][0] * h[0] + ub[2][1] * h[1] + ub[2][2] * h[2] - g[2];

        double e0 = v0[0] * d[0] + v0[1] * d[1] + v0[2] * d[2];
        double e1 = v1[0] * d[0] + v1[1] * d[1] + v1[2] * d[2];
        double e2 = v2[0] * d[0] + v2[1] * d[1] + v2[2] * d[2];
        if (SOA) {
            ex[i] = (T)e0;
            ey[i] = (T)e1;
            ez[i] = (T)e2;
        } else {
            ex[i * 3] = (T)e0;
            ex[i * 3 + 1] = (T)e1;
            ex[i * 3 + 2] = (T)e2;
        }
    }
}

extern "C" void score_gvec_z(
    const double ubi[3][3], const double ub[3][3], const double *gv,
    double *g0, double *g1, double *g2, double *e, int recompute, intptr_t n)
{
    score_gvec_z_impl<double, false>(
        ubi, ub, gv, nullptr, nullptr,
        g0, nullptr, nullptr, g1, nullptr, nullptr,
        g2, nullptr, nullptr, e, nullptr, nullptr, recompute, n);
}

extern "C" void score_gvec_z_f32(
    const double ubi[3][3], const double ub[3][3], const float *gv,
    float *g0, float *g1, float *g2, float *e, int recompute, intptr_t n)
{
    score_gvec_z_impl<float, false>(
        ubi, ub, gv, nullptr, nullptr,
        g0, nullptr, nullptr, g1, nullptr, nullptr,
        g2, nullptr, nullptr, e, nullptr, nullptr, recompute, n);
}

extern "C" void score_gvec_z_soa_f64(
    const double ubi[3][3], const double ub[3][3],
    const double *gvx, const double *gvy, const double *gvz,
    double *g0x, double *g0y, double *g0z,
    double *g1x, double *g1y, double *g1z,
    double *g2x, double *g2y, double *g2z,
    double *ex, double *ey, double *ez,
    int recompute, intptr_t n)
{
    score_gvec_z_impl<double, true>(
        ubi, ub, gvx, gvy, gvz,
        g0x, g0y, g0z, g1x, g1y, g1z,
        g2x, g2y, g2z, ex, ey, ez, recompute, n);
}

extern "C" void score_gvec_z_soa_f32(
    const double ubi[3][3], const double ub[3][3],
    const float *gvx, const float *gvy, const float *gvz,
    float *g0x, float *g0y, float *g0z,
    float *g1x, float *g1y, float *g1z,
    float *g2x, float *g2y, float *g2z,
    float *ex, float *ey, float *ez,
    int recompute, intptr_t n)
{
    score_gvec_z_impl<float, true>(
        ubi, ub, gvx, gvy, gvz,
        g0x, g0y, g0z, g1x, g1y, g1z,
        g2x, g2y, g2z, ex, ey, ez, recompute, n);
}
