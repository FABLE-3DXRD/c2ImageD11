#include "cImageD11.h"

/* C2PY_BEGIN
 * {
 *     "py_sig": "splat(rgba: buffer, gve: buffer, u: buffer, npx: int) -> void",
 *     "tags": ["Scattering geometry"],
 *     "layout": "gve accepts (ng,3) AoS, (3,ng) SoA, (ng,3) F-order, or 3-tuple (gx,gy,gz)",
 *     "doc": "draws gvectors into an rgba image. The horror of maintaining plot3d\nover the years motivated this code. See test/demo/tksplat\n* set the color and markersize per peak\n* perhaps also a draw order (back to front, top to bottom) ?",
 *     "params": {
 *         "rgba": "Output uint8 RGBA (h, w, 4).",
 *         "gve": "G-vectors: (ng,3) AoS, (3,ng) SoA, or 3-tuple (gx,gy,gz).",
 *         "u": "Projection matrix (9).",
 *         "npx": "Marker half-size.",
 *     },
 *     "planes": {"gve": 3},
 *     "checks": [
 *         "rgba.format == 'B' or rgba.format == 'b'",
 *         "rgba.ndim == 3",
 *         "rgba.shape[2] == 4",
 *         "rgba.slow_axis == 0",
 *         "u.format == 'd'",
 *         "u.n == 9",
 *     ],
 *     "gil_release": true,
 *     "default_raise": "ValueError: expected rgba (h,w,4) uint8, gve (ng,3)/(3,ng)/3-tuple float64/float32, u (9,) float64",
 *     "c_overloads": [
 *         {
 *             "when": "gve.format == 'd' and gve.ndim == 2 and gve.fast_dim == 3 and (gve.slow_axis == 0 or gve.slow_dim != 3)",
 *             "sig": "void splat(uint8_t *rgba, intptr_t w, intptr_t h, const double *gve, intptr_t ng, const double *u, intptr_t npx)",
 *             "map": {"rgba": "rgba.ptr", "w": "rgba.shape[1]", "h": "rgba.shape[0]", "gve": "gve.ptr", "ng": "gve.slow_dim", "u": "u.ptr", "npx": "npx"},
 *         },
 *         {
 *             "when": "gve.format == 'f' and gve.ndim == 2 and gve.fast_dim == 3 and (gve.slow_axis == 0 or gve.slow_dim != 3)",
 *             "sig": "void splat_f32(uint8_t *rgba, intptr_t w, intptr_t h, const float *gve, intptr_t ng, const double *u, intptr_t npx)",
 *             "map": {"rgba": "rgba.ptr", "w": "rgba.shape[1]", "h": "rgba.shape[0]", "gve": "gve.ptr", "ng": "gve.slow_dim", "u": "u.ptr", "npx": "npx"},
 *         },
 *         {
 *             "when": "gve.format == 'd'",
 *             "sig": "void splat_soa_f64(uint8_t *rgba, intptr_t w, intptr_t h, const double *gvx, const double *gvy, const double *gvz, intptr_t ng, const double *u, intptr_t npx)",
 *             "map": {"rgba": "rgba.ptr", "w": "rgba.shape[1]", "h": "rgba.shape[0]", "gvx": "gve.plane[0]", "gvy": "gve.plane[1]", "gvz": "gve.plane[2]", "ng": "gve.plane_n", "u": "u.ptr", "npx": "npx"},
 *         },
 *         {
 *             "when": "gve.format == 'f'",
 *             "sig": "void splat_soa_f32(uint8_t *rgba, intptr_t w, intptr_t h, const float *gvx, const float *gvy, const float *gvz, intptr_t ng, const double *u, intptr_t npx)",
 *             "map": {"rgba": "rgba.ptr", "w": "rgba.shape[1]", "h": "rgba.shape[0]", "gvx": "gve.plane[0]", "gvy": "gve.plane[1]", "gvz": "gve.plane[2]", "ng": "gve.plane_n", "u": "u.ptr", "npx": "npx"},
 *         }
 *     ],
 * }
 * C2PY_END
 */

template<typename T, bool SOA>
static void splat_impl(
    uint8_t *rgba, intptr_t w, intptr_t h,
    const T *gx_ptr, const T *gy_ptr, const T *gz_ptr,
    intptr_t ng, const double u[9], intptr_t npx)
{
    intptr_t i, j, k;
    int32_t imx, imy, imz, w2, h2;
    double s[9];

    h2 = (int32_t)(h / 2);
    w2 = (int32_t)(w / 2);
    for (i = 0; i < 6; i++) {
        s[i] = u[i] * ((w + h) / 4);
    }
    s[6] = u[6] * 64;
    s[7] = u[7] * 64;
    s[8] = u[8] * 64;

    /* Not parallel - seems to be fast anyway and rgba is shared on write */
    for (i = 0; i < w * h * 4; i = i + 4) {
        rgba[i] = 0;
        rgba[i + 1] = 0;
        rgba[i + 2] = 0;
        rgba[i + 3] = 255;
    }
    for (i = 0; i < ng; i++) {
        double gx, gy, gz;
        if (SOA) {
            gx = (double)gx_ptr[i];
            gy = (double)gy_ptr[i];
            gz = (double)gz_ptr[i];
        } else {
            gx = (double)gx_ptr[i * 3];
            gy = (double)gx_ptr[i * 3 + 1];
            gz = (double)gx_ptr[i * 3 + 2];
        }
        imx = (int)(s[0] * gx + s[1] * gy + s[2] * gz) + w2;
        imy = (int)(s[3] * gx + s[4] * gy + s[5] * gz) + h2;
        imz = (int)(s[6] * gx + s[7] * gy + s[8] * gz) + 128;
        if ((imx > npx) && (imx < w - npx) && (imy > npx) && (imy < h - npx) &&
            (imz >= 0) && (imz < 256)) {
            for (j = -npx; j <= npx; j++) {
                for (k = -npx; k <= npx; k++) {
                    rgba[w * (imy + j) * 4 + (imx + k) * 4 + 0] = 255;
                    rgba[w * (imy + j) * 4 + (imx + k) * 4 + 1] = 255;
                    rgba[w * (imy + j) * 4 + (imx + k) * 4 + 2] = 255;
                    rgba[w * (imy + j) * 4 + (imx + k) * 4 + 3] = (uint8_t)imz;
                }
            }
        }
    }
}

extern "C" void splat(
    uint8_t *rgba, intptr_t w, intptr_t h, const double *gve, intptr_t ng,
    const double *u, intptr_t npx)
{
    splat_impl<double, false>(rgba, w, h, gve, nullptr, nullptr, ng, u, npx);
}

extern "C" void splat_f32(
    uint8_t *rgba, intptr_t w, intptr_t h, const float *gve, intptr_t ng,
    const double *u, intptr_t npx)
{
    splat_impl<float, false>(rgba, w, h, gve, nullptr, nullptr, ng, u, npx);
}

extern "C" void splat_soa_f64(
    uint8_t *rgba, intptr_t w, intptr_t h,
    const double *gvx, const double *gvy, const double *gvz,
    intptr_t ng, const double *u, intptr_t npx)
{
    splat_impl<double, true>(rgba, w, h, gvx, gvy, gvz, ng, u, npx);
}

extern "C" void splat_soa_f32(
    uint8_t *rgba, intptr_t w, intptr_t h,
    const float *gvx, const float *gvy, const float *gvz,
    intptr_t ng, const double *u, intptr_t npx)
{
    splat_impl<float, true>(rgba, w, h, gvx, gvy, gvz, ng, u, npx);
}
