#include "compute_gv.hpp"

/* C2PY_BEGIN
 * {
 *     "py_sig": "compute_gv(xlylzl: buffer, omega: buffer, omegasign: float, wvln: float, wedge: float, chi: float, t: buffer, gv: buffer) -> void",
 *     "tags": ["Scattering geometry"],
 *     "layout": "xlylzl and gv accept (n,3) AoS, (3,n) SoA, (n,3) F-order, or 3-tuple",
 *     "doc": "computes scattering vectors given the positions of the spot\nin the laboratory in xlylzl[npks], the omega rotation[npks], and\nthe rest of the parameters (wedge,wvln,chi,t[3] and omegasign)",
 *     "params": {
 *         "xlylzl": "Spot positions in lab frame: (n,3) AoS, (3,n) SoA, or 3-tuple (xl,yl,zl).",
 *         "omega": "Omega rotation per spot (degrees), shape (n,).",
 *         "omegasign": "Omega rotation sign.",
 *         "wvln": "Wavelength (angstroms).",
 *         "wedge": "Wedge angle (degrees).",
 *         "chi": "Chi angle (degrees).",
 *         "t": "Translation vector (3 elements, float64).",
 *         "gv": "Output g-vectors: (n,3) AoS, (3,n) SoA, or 3-tuple (gx,gy,gz).",
 *     },
 *     "planes": {"xlylzl": 3, "gv": 3},
 *     "checks": [
 *         "t.format == 'd'",
 *         "t.n == 3",
 *         "xlylzl.n == 3 * omega.n",
 *         "gv.n == 3 * omega.n",
 *     ],
 *     "gil_release": true,
 *     "default_raise": "ValueError: expected xlylzl and gv as (n,3)/(3,n)/3-tuple, omega (n,), t (3,) float64",
 *     "c_overloads": [
 *         {
 *             "when": "xlylzl.format == 'd' and omega.format == 'd' and gv.format == 'd' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3) and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3)",
 *             "sig": "void compute_gv(const double *xlylzl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], double *gv, intptr_t n)",
 *             "map": {"xlylzl": "xlylzl.ptr", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "gv": "gv.ptr", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'd' and omega.format == 'd' and gv.format == 'd' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3)",
 *             "sig": "void compute_gv_aos_soa_f64(const double *xlylzl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], double *gx, double *gy, double *gz, intptr_t n)",
 *             "map": {"xlylzl": "xlylzl.ptr", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "gx": "gv.plane[0]", "gy": "gv.plane[1]", "gz": "gv.plane[2]", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'd' and omega.format == 'd' and gv.format == 'd' and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3)",
 *             "sig": "void compute_gv_soa_aos_f64(const double *xl, const double *yl, const double *zl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], double *gv, intptr_t n)",
 *             "map": {"xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "gv": "gv.ptr", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'd' and omega.format == 'd' and gv.format == 'd'",
 *             "sig": "void compute_gv_soa_f64(const double *xl, const double *yl, const double *zl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], double *gx, double *gy, double *gz, intptr_t n)",
 *             "map": {"xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "gx": "gv.plane[0]", "gy": "gv.plane[1]", "gz": "gv.plane[2]", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'f' and gv.format == 'f' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3) and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3)",
 *             "sig": "void compute_gv_f32(const float *xlylzl, const float *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *gv, intptr_t n)",
 *             "map": {"xlylzl": "xlylzl.ptr", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "gv": "gv.ptr", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'f' and gv.format == 'f' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3)",
 *             "sig": "void compute_gv_aos_soa_f32(const float *xlylzl, const float *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *gx, float *gy, float *gz, intptr_t n)",
 *             "map": {"xlylzl": "xlylzl.ptr", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "gx": "gv.plane[0]", "gy": "gv.plane[1]", "gz": "gv.plane[2]", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'f' and gv.format == 'f' and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3)",
 *             "sig": "void compute_gv_soa_aos_f32(const float *xl, const float *yl, const float *zl, const float *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *gv, intptr_t n)",
 *             "map": {"xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "gv": "gv.ptr", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'f' and gv.format == 'f'",
 *             "sig": "void compute_gv_soa_f32(const float *xl, const float *yl, const float *zl, const float *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *gx, float *gy, float *gz, intptr_t n)",
 *             "map": {"xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "gx": "gv.plane[0]", "gy": "gv.plane[1]", "gz": "gv.plane[2]", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'd' and gv.format == 'f' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3) and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3)",
 *             "sig": "void compute_gv_f32_om64(const float *xlylzl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *gv, intptr_t n)",
 *             "map": {"xlylzl": "xlylzl.ptr", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "gv": "gv.ptr", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'd' and gv.format == 'f' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3)",
 *             "sig": "void compute_gv_aos_soa_f32_om64(const float *xlylzl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *gx, float *gy, float *gz, intptr_t n)",
 *             "map": {"xlylzl": "xlylzl.ptr", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "gx": "gv.plane[0]", "gy": "gv.plane[1]", "gz": "gv.plane[2]", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'd' and gv.format == 'f' and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3)",
 *             "sig": "void compute_gv_soa_aos_f32_om64(const float *xl, const float *yl, const float *zl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *gv, intptr_t n)",
 *             "map": {"xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "gv": "gv.ptr", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'd' and gv.format == 'f'",
 *             "sig": "void compute_gv_soa_f32_om64(const float *xl, const float *yl, const float *zl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *gx, float *gy, float *gz, intptr_t n)",
 *             "map": {"xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "gx": "gv.plane[0]", "gy": "gv.plane[1]", "gz": "gv.plane[2]", "n": "omega.n"},
 *         },
 *     ],
 * }
 * C2PY_END
 */

extern "C" void compute_gv(
    const double *xlylzl, const double *omega,
    double omegasign, double wvln, double wedge, double chi,
    const double t[3], double *gv, intptr_t n)
{
    compute_gv_impl<double, double, false, false>(
        xlylzl, NULL, NULL, omega, omegasign, wvln, wedge, chi, t,
        gv, NULL, NULL, n);
}

extern "C" void compute_gv_aos_soa_f64(
    const double *xlylzl, const double *omega,
    double omegasign, double wvln, double wedge, double chi,
    const double t[3], double *gx, double *gy, double *gz, intptr_t n)
{
    compute_gv_impl<double, double, false, true>(
        xlylzl, NULL, NULL, omega, omegasign, wvln, wedge, chi, t,
        gx, gy, gz, n);
}

extern "C" void compute_gv_soa_aos_f64(
    const double *xl, const double *yl, const double *zl,
    const double *omega, double omegasign, double wvln, double wedge, double chi,
    const double t[3], double *gv, intptr_t n)
{
    compute_gv_impl<double, double, true, false>(
        xl, yl, zl, omega, omegasign, wvln, wedge, chi, t,
        gv, NULL, NULL, n);
}

extern "C" void compute_gv_soa_f64(
    const double *xl, const double *yl, const double *zl,
    const double *omega, double omegasign, double wvln, double wedge, double chi,
    const double t[3], double *gx, double *gy, double *gz, intptr_t n)
{
    compute_gv_impl<double, double, true, true>(
        xl, yl, zl, omega, omegasign, wvln, wedge, chi, t,
        gx, gy, gz, n);
}

extern "C" void compute_gv_f32(
    const float *xlylzl, const float *omega,
    double omegasign, double wvln, double wedge, double chi,
    const double t[3], float *gv, intptr_t n)
{
    compute_gv_impl<float, float, false, false>(
        xlylzl, NULL, NULL, omega, omegasign, wvln, wedge, chi, t,
        gv, NULL, NULL, n);
}

extern "C" void compute_gv_aos_soa_f32(
    const float *xlylzl, const float *omega,
    double omegasign, double wvln, double wedge, double chi,
    const double t[3], float *gx, float *gy, float *gz, intptr_t n)
{
    compute_gv_impl<float, float, false, true>(
        xlylzl, NULL, NULL, omega, omegasign, wvln, wedge, chi, t,
        gx, gy, gz, n);
}

extern "C" void compute_gv_soa_aos_f32(
    const float *xl, const float *yl, const float *zl,
    const float *omega, double omegasign, double wvln, double wedge, double chi,
    const double t[3], float *gv, intptr_t n)
{
    compute_gv_impl<float, float, true, false>(
        xl, yl, zl, omega, omegasign, wvln, wedge, chi, t,
        gv, NULL, NULL, n);
}

extern "C" void compute_gv_soa_f32(
    const float *xl, const float *yl, const float *zl,
    const float *omega, double omegasign, double wvln, double wedge, double chi,
    const double t[3], float *gx, float *gy, float *gz, intptr_t n)
{
    compute_gv_impl<float, float, true, true>(
        xl, yl, zl, omega, omegasign, wvln, wedge, chi, t,
        gx, gy, gz, n);
}

extern "C" void compute_gv_f32_om64(
    const float *xlylzl, const double *omega,
    double omegasign, double wvln, double wedge, double chi,
    const double t[3], float *gv, intptr_t n)
{
    compute_gv_impl<float, double, false, false>(
        xlylzl, NULL, NULL, omega, omegasign, wvln, wedge, chi, t,
        gv, NULL, NULL, n);
}

extern "C" void compute_gv_aos_soa_f32_om64(
    const float *xlylzl, const double *omega,
    double omegasign, double wvln, double wedge, double chi,
    const double t[3], float *gx, float *gy, float *gz, intptr_t n)
{
    compute_gv_impl<float, double, false, true>(
        xlylzl, NULL, NULL, omega, omegasign, wvln, wedge, chi, t,
        gx, gy, gz, n);
}

extern "C" void compute_gv_soa_aos_f32_om64(
    const float *xl, const float *yl, const float *zl,
    const double *omega, double omegasign, double wvln, double wedge, double chi,
    const double t[3], float *gv, intptr_t n)
{
    compute_gv_impl<float, double, true, false>(
        xl, yl, zl, omega, omegasign, wvln, wedge, chi, t,
        gv, NULL, NULL, n);
}

extern "C" void compute_gv_soa_f32_om64(
    const float *xl, const float *yl, const float *zl,
    const double *omega, double omegasign, double wvln, double wedge, double chi,
    const double t[3], float *gx, float *gy, float *gz, intptr_t n)
{
    compute_gv_impl<float, double, true, true>(
        xl, yl, zl, omega, omegasign, wvln, wedge, chi, t,
        gx, gy, gz, n);
}
