#include "cImageD11.h"
#include "ImageD11_cmath.h"
extern "C" {
#include "cimaged11utils.h"
}

/* C2PY_BEGIN
 * {
 *     "py_sig": "refine_assigned(ubi: buffer, gv: buffer, labels: buffer, label: int) -> void",
 *     "tags": ["Indexing"],
 *     "layout": "gv accepts (ng,3) AoS, (3,ng) SoA, (ng,3) F-order, or 3-tuple (gx,gy,gz)",
 *     "doc": "fits a ubi matrix to a set of g-vectors and assignments\nin labels. e.g. where(labels==label) it uses the peaks.\n  ... perhaps this is not what you want for overlapping peaks in twins!",
 *     "params": {
 *         "ubi": "Orientation matrix (9-element flattened double).",
 *         "gv": "G-vectors: (ng,3) AoS, (3,ng) SoA, or 3-tuple (gx,gy,gz).",
 *         "labels": "Peak-to-grain assignments (ng ints).",
 *         "label": "Grain label to refine.",
 *     },
 *     "planes": {"gv": 3},
 *     "checks": [
 *         "ubi.format == 'd'",
 *         "ubi.n == 9",
 *         "( labels.format == 'i' or labels.format == 'l' )",
 *         "labels.n * 3 == gv.n",
 *     ],
 *     "gil_release": true,
 *     "default_raise": "ValueError: expected ubi (3,3) float64, gv (ng,3)/(3,ng)/3-tuple float64/float32, labels (ng,) int32",
 *     "c_overloads": [
 *         {
 *             "when": "ubi.format == 'd' and gv.format == 'd' and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3)",
 *             "sig": "void refine_assigned(double ubi[3][3], const double *gv, const int *labels, int label, int *npk, double *drlv2, intptr_t ng)",
 *             "outputs": {"npk": "int", "drlv2": "double"},
 *             "map": {"ubi": "ubi.ptr", "gv": "gv.ptr", "labels": "labels.ptr", "label": "label", "ng": "gv.slow_dim"},
 *         },
 *         {
 *             "when": "ubi.format == 'd' and gv.format == 'f' and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3)",
 *             "sig": "void refine_assigned_f32(double ubi[3][3], const float *gv, const int *labels, int label, int *npk, double *drlv2, intptr_t ng)",
 *             "outputs": {"npk": "int", "drlv2": "double"},
 *             "map": {"ubi": "ubi.ptr", "gv": "gv.ptr", "labels": "labels.ptr", "label": "label", "ng": "gv.slow_dim"},
 *         },
 *         {
 *             "when": "ubi.format == 'd' and gv.format == 'd'",
 *             "sig": "void refine_assigned_soa_f64(double ubi[3][3], const double *gvx, const double *gvy, const double *gvz, const int *labels, int label, int *npk, double *drlv2, intptr_t ng)",
 *             "outputs": {"npk": "int", "drlv2": "double"},
 *             "map": {"ubi": "ubi.ptr", "gvx": "gv.plane[0]", "gvy": "gv.plane[1]", "gvz": "gv.plane[2]", "labels": "labels.ptr", "label": "label", "ng": "gv.plane_n"},
 *         },
 *         {
 *             "when": "ubi.format == 'd' and gv.format == 'f'",
 *             "sig": "void refine_assigned_soa_f32(double ubi[3][3], const float *gvx, const float *gvy, const float *gvz, const int *labels, int label, int *npk, double *drlv2, intptr_t ng)",
 *             "outputs": {"npk": "int", "drlv2": "double"},
 *             "map": {"ubi": "ubi.ptr", "gvx": "gv.plane[0]", "gvy": "gv.plane[1]", "gvz": "gv.plane[2]", "labels": "labels.ptr", "label": "label", "ng": "gv.plane_n"},
 *         }
 *     ],
 * }
 * C2PY_END
 */

template<typename T, bool SOA>
static void refine_assigned_impl(
    double ubi[3][3], const T *gx_ptr, const T *gy_ptr, const T *gz_ptr,
    const int labels[], int label, int *npk, double *sumdrlv2, intptr_t ng)
{
    double sumsqtot = 0.0, h[3], t[3], ih[3], g[3];
    double R[3][3], H[3][3], UB[3][3];
    int i, j, l, n = 0;
    intptr_t k;

    for (i = 0; i < 3; i++) {
        for (j = 0; j < 3; j++) {
            R[i][j] = 0.0;
            H[i][j] = 0.0;
            UB[i][j] = 0.0;
        }
    }
    for (k = 0; k < ng; k++) {
        if (label != labels[k]) {
            continue;
        }
        n++;
        if (SOA) {
            g[0] = (double)gx_ptr[k];
            g[1] = (double)gy_ptr[k];
            g[2] = (double)gz_ptr[k];
        } else {
            g[0] = (double)gx_ptr[k * 3];
            g[1] = (double)gx_ptr[k * 3 + 1];
            g[2] = (double)gx_ptr[k * 3 + 2];
        }
        for (j = 0; j < 3; j++) {
            h[j] = ubi[j][0] * g[0] + ubi[j][1] * g[1] + ubi[j][2] * g[2];
            ih[j] = conv_double_to_int_fast(h[j]);
            t[j] = h[j] - ih[j];
        }
        sumsqtot += t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
        for (i = 0; i < 3; i++) {
            for (j = 0; j < 3; j++) {
                R[i][j] += ih[j] * g[i];
                H[i][j] += ih[j] * ih[i];
            }
        }
    }
    *npk = n;
    *sumdrlv2 = (n > 0) ? (sumsqtot / n) : 0.0;

    k = inverse3x3(H);
    if (k == 0) {
        for (i = 0; i < 3; i++)
            for (j = 0; j < 3; j++)
                for (l = 0; l < 3; l++)
                    UB[i][j] += R[i][l] * H[l][j];
    }
    if (k == 0 && inverse3x3(UB) == 0) {
        for (i = 0; i < 3; i++)
            for (j = 0; j < 3; j++)
                ubi[i][j] = UB[i][j];
    }
}

extern "C" void refine_assigned(
    double ubi[3][3], const double *gv, const int *labels, int label,
    int *npk, double *drlv2, intptr_t ng)
{
    refine_assigned_impl<double, false>(
        ubi, gv, nullptr, nullptr, labels, label, npk, drlv2, ng);
}

extern "C" void refine_assigned_f32(
    double ubi[3][3], const float *gv, const int *labels, int label,
    int *npk, double *drlv2, intptr_t ng)
{
    refine_assigned_impl<float, false>(
        ubi, gv, nullptr, nullptr, labels, label, npk, drlv2, ng);
}

extern "C" void refine_assigned_soa_f64(
    double ubi[3][3], const double *gvx, const double *gvy, const double *gvz,
    const int *labels, int label, int *npk, double *drlv2, intptr_t ng)
{
    refine_assigned_impl<double, true>(
        ubi, gvx, gvy, gvz, labels, label, npk, drlv2, ng);
}

extern "C" void refine_assigned_soa_f32(
    double ubi[3][3], const float *gvx, const float *gvy, const float *gvz,
    const int *labels, int label, int *npk, double *drlv2, intptr_t ng)
{
    refine_assigned_impl<float, true>(
        ubi, gvx, gvy, gvz, labels, label, npk, drlv2, ng);
}
