#include "cImageD11.h"
#include "ImageD11_cmath.h"

/* C2PY_BEGIN
 * {
 *     "py_sig": "score_and_assign(ubi: buffer, gv: buffer, tol: float, drlv2: buffer, labels: buffer, label: int) -> int",
 *     "tags": ["Indexing", "Scattering geometry"],
 *     "layout": "gv accepts (ng,3) AoS, (3,ng) SoA, (ng,3) F-order, or 3-tuple (gx,gy,gz)",
 *     "doc": "is similar to score but it assigns peaks to this\nubi only if they fit the data better than the current UBI.\nIt updates drlv2 and labels to use best fitting grain for each peak.\n ... perhaps this is not what you want for overlapping peaks in twins!",
 *     "params": {
 *         "ubi": "Orientation matrix (9-element flattened double).",
 *         "gv": "G-vectors: (ng,3) AoS, (3,ng) SoA, or 3-tuple (gx,gy,gz).",
 *         "tol": "Matching tolerance.",
 *         "drlv2": "Input/output array (ng). Current best squared residuals per peak.",
 *         "labels": "Input/output array (ng). Current grain labels per peak.",
 *         "label": "Grain label assigned to peaks that match this UBI.",
 *     },
 *     "planes": {"gv": 3},
 *     "checks": [
 *         "ubi.format == 'd'",
 *         "ubi.n == 9",
 *         "drlv2.format == 'd'",
 *         "drlv2.n * 3 == gv.n",
 *         "( labels.format == 'i' or labels.format == 'l' )",
 *         "labels.n * 3 == gv.n",
 *     ],
 *     "gil_release": true,
 *     "default_raise": "ValueError: expected ubi (3,3) float64, gv (ng,3)/(3,ng)/3-tuple float64/float32, drlv2 (ng,) float64, labels (ng,) int32",
 *     "c_overloads": [
 *         {
 *             "when": "ubi.format == 'd' and gv.format == 'd' and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3)",
 *             "sig": "int score_and_assign(const double ubi[3][3], const double *gv, double tol, double *drlv2, int *labels, int label, intptr_t ng) -> int",
 *             "map": {"ubi": "ubi.ptr", "gv": "gv.ptr", "tol": "tol", "drlv2": "drlv2.ptr", "labels": "labels.ptr", "label": "label", "ng": "gv.slow_dim"},
 *         },
 *         {
 *             "when": "ubi.format == 'd' and gv.format == 'f' and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3)",
 *             "sig": "int score_and_assign_f32(const double ubi[3][3], const float *gv, double tol, double *drlv2, int *labels, int label, intptr_t ng) -> int",
 *             "map": {"ubi": "ubi.ptr", "gv": "gv.ptr", "tol": "tol", "drlv2": "drlv2.ptr", "labels": "labels.ptr", "label": "label", "ng": "gv.slow_dim"},
 *         },
 *         {
 *             "when": "ubi.format == 'd' and gv.format == 'd'",
 *             "sig": "int score_and_assign_soa_f64(const double ubi[3][3], const double *gvx, const double *gvy, const double *gvz, double tol, double *drlv2, int *labels, int label, intptr_t ng) -> int",
 *             "map": {"ubi": "ubi.ptr", "gvx": "gv.plane[0]", "gvy": "gv.plane[1]", "gvz": "gv.plane[2]", "tol": "tol", "drlv2": "drlv2.ptr", "labels": "labels.ptr", "label": "label", "ng": "gv.plane_n"},
 *         },
 *         {
 *             "when": "ubi.format == 'd' and gv.format == 'f'",
 *             "sig": "int score_and_assign_soa_f32(const double ubi[3][3], const float *gvx, const float *gvy, const float *gvz, double tol, double *drlv2, int *labels, int label, intptr_t ng) -> int",
 *             "map": {"ubi": "ubi.ptr", "gvx": "gv.plane[0]", "gvy": "gv.plane[1]", "gvz": "gv.plane[2]", "tol": "tol", "drlv2": "drlv2.ptr", "labels": "labels.ptr", "label": "label", "ng": "gv.plane_n"},
 *         }
 *     ],
 * }
 * C2PY_END
 */

template<typename T, bool SOA>
static int score_and_assign_impl(
    const double ubi[3][3],
    const T *__restrict gx_ptr, const T *__restrict gy_ptr, const T *__restrict gz_ptr,
    double tol, double *__restrict drlv2, int *__restrict labels, int label, intptr_t ng)
{
    double tolsq = tol * tol;
    int n = 0;
#pragma omp parallel for reduction(+ : n) schedule(static, 4096)
    for (intptr_t k = 0; k < ng; k++) {
        double g0, g1, g2;
        if (SOA) {
            g0 = (double)gx_ptr[k];
            g1 = (double)gy_ptr[k];
            g2 = (double)gz_ptr[k];
        } else {
            g0 = (double)gx_ptr[k * 3];
            g1 = (double)gx_ptr[k * 3 + 1];
            g2 = (double)gx_ptr[k * 3 + 2];
        }
        double h0 = ubi[0][0] * g0 + ubi[0][1] * g1 + ubi[0][2] * g2;
        double h1 = ubi[1][0] * g0 + ubi[1][1] * g1 + ubi[1][2] * g2;
        double h2 = ubi[2][0] * g0 + ubi[2][1] * g1 + ubi[2][2] * g2;
        double t0 = h0 - conv_double_to_int_fast(h0);
        double t1 = h1 - conv_double_to_int_fast(h1);
        double t2 = h2 - conv_double_to_int_fast(h2);
        double sumsq = t0 * t0 + t1 * t1 + t2 * t2;
        /* If this peak fits better than the one in drlv2 then we assign it */
        if ((sumsq < tolsq) && (sumsq < drlv2[k])) {
            labels[k] = label;
            drlv2[k] = sumsq;
            n++;
        } else if (labels[k] == label) {
            /* We thought it belonged but it does not */
            labels[k] = -1;
        }
    }
    return n;
}

extern "C" int score_and_assign(
    const double ubi[3][3], const double *gv, double tol,
    double *drlv2, int *labels, int label, intptr_t ng)
{
    return score_and_assign_impl<double, false>(
        ubi, gv, nullptr, nullptr, tol, drlv2, labels, label, ng);
}

extern "C" int score_and_assign_f32(
    const double ubi[3][3], const float *gv, double tol,
    double *drlv2, int *labels, int label, intptr_t ng)
{
    return score_and_assign_impl<float, false>(
        ubi, gv, nullptr, nullptr, tol, drlv2, labels, label, ng);
}

extern "C" int score_and_assign_soa_f64(
    const double ubi[3][3], const double *gvx, const double *gvy, const double *gvz,
    double tol, double *drlv2, int *labels, int label, intptr_t ng)
{
    return score_and_assign_impl<double, true>(
        ubi, gvx, gvy, gvz, tol, drlv2, labels, label, ng);
}

extern "C" int score_and_assign_soa_f32(
    const double ubi[3][3], const float *gvx, const float *gvy, const float *gvz,
    double tol, double *drlv2, int *labels, int label, intptr_t ng)
{
    return score_and_assign_impl<float, true>(
        ubi, gvx, gvy, gvz, tol, drlv2, labels, label, ng);
}
