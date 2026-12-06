#include "compute_geometry.hpp"

/* C2PY_BEGIN
 * {
 *     "py_sig": "compute_geometry(xlylzl: buffer, omega: buffer, omegasign: float, wvln: float, wedge: float, chi: float, t: buffer, out: buffer) -> void",
 *     "tags": ["Scattering geometry"],
 *     "layout": "xlylzl accepts (n,3) AoS, (3,n) SoA, (n,3) F-order, or 3-tuple (xl,yl,zl); out accepts (n,6) AoS, (6,n) SoA, (n,6) F-order, or 6-tuple (tth,eta,ds,gx,gy,gz)",
 *     "doc": "is for the \"updateGeometry\" method of columnfiles\nfrom xlylzl it will compute tth, eta, ds, gve into out\nin the laboratory in xlylzl[npks], the omega rotation[npks], and\nthe rest of the parameters (wedge,wvln,chi,t[3] and omegasign)\nout should contain : (tth, eta, ds, gx, gy, gz)",
 *     "params": {
 *         "xlylzl": "Spot positions in lab frame: (n,3) AoS, (3,n) SoA, or 3-tuple (xl,yl,zl).",
 *         "omega": "Omega rotation per spot (degrees), shape (n,).",
 *         "omegasign": "Omega rotation sign (+1 or -1).",
 *         "wvln": "Wavelength (angstroms).",
 *         "wedge": "Wedge angle (detector tilt, degrees).",
 *         "chi": "Chi angle (degrees).",
 *         "t": "Translation vector (3 elements, float64).",
 *         "out": "Output (tth, eta, ds, gx, gy, gz): (n,6) AoS, (6,n) SoA, or 6-tuple.",
 *     },
 *     "planes": {"xlylzl": 3, "out": 6},
 *     "checks": [
 *         "t.format == 'd'",
 *         "t.n == 3",
 *         "xlylzl.n == 3 * omega.n",
 *         "out.n == 6 * omega.n",
 *     ],
 *     "gil_release": true,
 *     "default_raise": "ValueError: expected xlylzl (n,3)/(3,n)/3-tuple, omega (n,), t (3,) float64, out (n,6)/(6,n)/6-tuple",
 *     "c_overloads": [
 *         {
 *             "when": "xlylzl.format == 'd' and omega.format == 'd' and out.format == 'd' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3) and out.ndim == 2 and out.fast_dim == 6 and (out.slow_axis == 0 or out.slow_dim != 6)",
 *             "sig": "void compute_geometry(const double *xlylzl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], double *out, intptr_t n)",
 *             "map": {"xlylzl": "xlylzl.ptr", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "out": "out.ptr", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'd' and omega.format == 'd' and out.format == 'd' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3)",
 *             "sig": "void compute_geometry_aos_soa_f64(const double *xlylzl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], double *tth, double *eta, double *ds, double *gx, double *gy, double *gz, intptr_t n)",
 *             "map": {"xlylzl": "xlylzl.ptr", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "tth": "out.plane[0]", "eta": "out.plane[1]", "ds": "out.plane[2]", "gx": "out.plane[3]", "gy": "out.plane[4]", "gz": "out.plane[5]", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'd' and omega.format == 'd' and out.format == 'd' and out.ndim == 2 and out.fast_dim == 6 and (out.slow_axis == 0 or out.slow_dim != 6)",
 *             "sig": "void compute_geometry_soa_aos_f64(const double *xl, const double *yl, const double *zl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], double *out, intptr_t n)",
 *             "map": {"xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "out": "out.ptr", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'd' and omega.format == 'd' and out.format == 'd'",
 *             "sig": "void compute_geometry_soa_f64(const double *xl, const double *yl, const double *zl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], double *tth, double *eta, double *ds, double *gx, double *gy, double *gz, intptr_t n)",
 *             "map": {"xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "tth": "out.plane[0]", "eta": "out.plane[1]", "ds": "out.plane[2]", "gx": "out.plane[3]", "gy": "out.plane[4]", "gz": "out.plane[5]", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'f' and out.format == 'f' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3) and out.ndim == 2 and out.fast_dim == 6 and (out.slow_axis == 0 or out.slow_dim != 6)",
 *             "sig": "void compute_geometry_f32(const float *xlylzl, const float *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *out, intptr_t n)",
 *             "map": {"xlylzl": "xlylzl.ptr", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "out": "out.ptr", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'f' and out.format == 'f' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3)",
 *             "sig": "void compute_geometry_aos_soa_f32(const float *xlylzl, const float *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *tth, float *eta, float *ds, float *gx, float *gy, float *gz, intptr_t n)",
 *             "map": {"xlylzl": "xlylzl.ptr", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "tth": "out.plane[0]", "eta": "out.plane[1]", "ds": "out.plane[2]", "gx": "out.plane[3]", "gy": "out.plane[4]", "gz": "out.plane[5]", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'f' and out.format == 'f' and out.ndim == 2 and out.fast_dim == 6 and (out.slow_axis == 0 or out.slow_dim != 6)",
 *             "sig": "void compute_geometry_soa_aos_f32(const float *xl, const float *yl, const float *zl, const float *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *out, intptr_t n)",
 *             "map": {"xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "out": "out.ptr", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'f' and out.format == 'f'",
 *             "sig": "void compute_geometry_soa_f32(const float *xl, const float *yl, const float *zl, const float *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *tth, float *eta, float *ds, float *gx, float *gy, float *gz, intptr_t n)",
 *             "map": {"xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "tth": "out.plane[0]", "eta": "out.plane[1]", "ds": "out.plane[2]", "gx": "out.plane[3]", "gy": "out.plane[4]", "gz": "out.plane[5]", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'd' and out.format == 'f' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3) and out.ndim == 2 and out.fast_dim == 6 and (out.slow_axis == 0 or out.slow_dim != 6)",
 *             "sig": "void compute_geometry_f32_om64(const float *xlylzl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *out, intptr_t n)",
 *             "map": {"xlylzl": "xlylzl.ptr", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "out": "out.ptr", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'd' and out.format == 'f' and xlylzl.ndim == 2 and xlylzl.fast_dim == 3 and (xlylzl.slow_axis == 0 or xlylzl.slow_dim != 3)",
 *             "sig": "void compute_geometry_aos_soa_f32_om64(const float *xlylzl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *tth, float *eta, float *ds, float *gx, float *gy, float *gz, intptr_t n)",
 *             "map": {"xlylzl": "xlylzl.ptr", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "tth": "out.plane[0]", "eta": "out.plane[1]", "ds": "out.plane[2]", "gx": "out.plane[3]", "gy": "out.plane[4]", "gz": "out.plane[5]", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'd' and out.format == 'f' and out.ndim == 2 and out.fast_dim == 6 and (out.slow_axis == 0 or out.slow_dim != 6)",
 *             "sig": "void compute_geometry_soa_aos_f32_om64(const float *xl, const float *yl, const float *zl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *out, intptr_t n)",
 *             "map": {"xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "out": "out.ptr", "n": "omega.n"},
 *         },
 *         {
 *             "when": "xlylzl.format == 'f' and omega.format == 'd' and out.format == 'f'",
 *             "sig": "void compute_geometry_soa_f32_om64(const float *xl, const float *yl, const float *zl, const double *omega, double omegasign, double wvln, double wedge, double chi, const double t[3], float *tth, float *eta, float *ds, float *gx, float *gy, float *gz, intptr_t n)",
 *             "map": {"xl": "xlylzl.plane[0]", "yl": "xlylzl.plane[1]", "zl": "xlylzl.plane[2]", "omega": "omega.ptr", "omegasign": "omegasign", "wvln": "wvln", "wedge": "wedge", "chi": "chi", "t": "t.ptr", "tth": "out.plane[0]", "eta": "out.plane[1]", "ds": "out.plane[2]", "gx": "out.plane[3]", "gy": "out.plane[4]", "gz": "out.plane[5]", "n": "omega.n"},
 *         },
 *     ],
 * }
 * C2PY_END
 */

extern "C" void compute_geometry(
    const double *xlylzl, const double *omega, double omegasign,
    double wvln, double wedge, double chi, const double t[3],
    double *out, intptr_t n)
{
    compute_geometry_impl<double, double, false, false>(
        xlylzl, NULL, NULL, omega, omegasign, wvln, wedge, chi, t,
        out, NULL, NULL, NULL, NULL, NULL, n);
}

extern "C" void compute_geometry_aos_soa_f64(
    const double *xlylzl, const double *omega, double omegasign,
    double wvln, double wedge, double chi, const double t[3],
    double *tth, double *eta, double *ds, double *gx, double *gy, double *gz, intptr_t n)
{
    compute_geometry_impl<double, double, false, true>(
        xlylzl, NULL, NULL, omega, omegasign, wvln, wedge, chi, t,
        tth, eta, ds, gx, gy, gz, n);
}

extern "C" void compute_geometry_soa_aos_f64(
    const double *xl, const double *yl, const double *zl,
    const double *omega, double omegasign,
    double wvln, double wedge, double chi, const double t[3],
    double *out, intptr_t n)
{
    compute_geometry_impl<double, double, true, false>(
        xl, yl, zl, omega, omegasign, wvln, wedge, chi, t,
        out, NULL, NULL, NULL, NULL, NULL, n);
}

extern "C" void compute_geometry_soa_f64(
    const double *xl, const double *yl, const double *zl,
    const double *omega, double omegasign,
    double wvln, double wedge, double chi, const double t[3],
    double *tth, double *eta, double *ds, double *gx, double *gy, double *gz, intptr_t n)
{
    compute_geometry_impl<double, double, true, true>(
        xl, yl, zl, omega, omegasign, wvln, wedge, chi, t,
        tth, eta, ds, gx, gy, gz, n);
}

extern "C" void compute_geometry_f32(
    const float *xlylzl, const float *omega, double omegasign,
    double wvln, double wedge, double chi, const double t[3],
    float *out, intptr_t n)
{
    compute_geometry_impl<float, float, false, false>(
        xlylzl, NULL, NULL, omega, omegasign, wvln, wedge, chi, t,
        out, NULL, NULL, NULL, NULL, NULL, n);
}

extern "C" void compute_geometry_aos_soa_f32(
    const float *xlylzl, const float *omega, double omegasign,
    double wvln, double wedge, double chi, const double t[3],
    float *tth, float *eta, float *ds, float *gx, float *gy, float *gz, intptr_t n)
{
    compute_geometry_impl<float, float, false, true>(
        xlylzl, NULL, NULL, omega, omegasign, wvln, wedge, chi, t,
        tth, eta, ds, gx, gy, gz, n);
}

extern "C" void compute_geometry_soa_aos_f32(
    const float *xl, const float *yl, const float *zl,
    const float *omega, double omegasign,
    double wvln, double wedge, double chi, const double t[3],
    float *out, intptr_t n)
{
    compute_geometry_impl<float, float, true, false>(
        xl, yl, zl, omega, omegasign, wvln, wedge, chi, t,
        out, NULL, NULL, NULL, NULL, NULL, n);
}

extern "C" void compute_geometry_soa_f32(
    const float *xl, const float *yl, const float *zl,
    const float *omega, double omegasign,
    double wvln, double wedge, double chi, const double t[3],
    float *tth, float *eta, float *ds, float *gx, float *gy, float *gz, intptr_t n)
{
    compute_geometry_impl<float, float, true, true>(
        xl, yl, zl, omega, omegasign, wvln, wedge, chi, t,
        tth, eta, ds, gx, gy, gz, n);
}

extern "C" void compute_geometry_f32_om64(
    const float *xlylzl, const double *omega, double omegasign,
    double wvln, double wedge, double chi, const double t[3],
    float *out, intptr_t n)
{
    compute_geometry_impl<float, double, false, false>(
        xlylzl, NULL, NULL, omega, omegasign, wvln, wedge, chi, t,
        out, NULL, NULL, NULL, NULL, NULL, n);
}

extern "C" void compute_geometry_aos_soa_f32_om64(
    const float *xlylzl, const double *omega, double omegasign,
    double wvln, double wedge, double chi, const double t[3],
    float *tth, float *eta, float *ds, float *gx, float *gy, float *gz, intptr_t n)
{
    compute_geometry_impl<float, double, false, true>(
        xlylzl, NULL, NULL, omega, omegasign, wvln, wedge, chi, t,
        tth, eta, ds, gx, gy, gz, n);
}

extern "C" void compute_geometry_soa_aos_f32_om64(
    const float *xl, const float *yl, const float *zl,
    const double *omega, double omegasign,
    double wvln, double wedge, double chi, const double t[3],
    float *out, intptr_t n)
{
    compute_geometry_impl<float, double, true, false>(
        xl, yl, zl, omega, omegasign, wvln, wedge, chi, t,
        out, NULL, NULL, NULL, NULL, NULL, n);
}

extern "C" void compute_geometry_soa_f32_om64(
    const float *xl, const float *yl, const float *zl,
    const double *omega, double omegasign,
    double wvln, double wedge, double chi, const double t[3],
    float *tth, float *eta, float *ds, float *gx, float *gy, float *gz, intptr_t n)
{
    compute_geometry_impl<float, double, true, true>(
        xl, yl, zl, omega, omegasign, wvln, wedge, chi, t,
        tth, eta, ds, gx, gy, gz, n);
}
