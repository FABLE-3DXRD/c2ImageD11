#ifndef COMPUTE_GEOMETRY_HPP
#define COMPUTE_GEOMETRY_HPP

#include <cmath>
#include <cstdint>
#include "ImageD11_cmath.h"

template<typename T, typename TOmega, bool X_SOA, bool OUT_SOA>
static void compute_geometry_impl(
    const T *__restrict x0, const T *__restrict x1, const T *__restrict x2,
    const TOmega *__restrict omega, double omegasign, double wvln,
    double wedge, double chi, const double t[3],
    T *__restrict o0, T *__restrict o1, T *__restrict o2,
    T *__restrict o3, T *__restrict o4, T *__restrict o5, intptr_t n)
{
    T sw, cw, wmat[9], cmat[9], mat[9], u[3], d[3], v[3];
    T modyz, o[3], co, so, k[3];
    const T ds = T(1.0 / wvln);
    const TOmega om_scale = TOmega(omegasign * RAD);
    T tx = T(t[0]), ty = T(t[1]), tz = T(t[2]);
    intptr_t i;
    sw = std::sin(T(wedge * RAD));
    cw = std::cos(T(wedge * RAD));
    wmat[0] = cw;  wmat[1] = 0; wmat[2] = -sw;
    wmat[3] = 0;   wmat[4] = 1; wmat[5] = 0;
    wmat[6] = sw;  wmat[7] = 0; wmat[8] = cw;
    { T sc = std::sin(T(chi * RAD));
      T cc = std::cos(T(chi * RAD));
      cmat[0] = 1; cmat[1] = 0; cmat[2] = 0;
      cmat[3] = 0; cmat[4] = cc; cmat[5] = -sc;
      cmat[6] = 0; cmat[7] = sc; cmat[8] = cc; }
    matmat(cmat, wmat, mat);
#pragma omp parallel for if(n > 5000) private(so, co, u, o, d, modyz, v, k)
    for (i = 0; i < n; i++) {
        TOmega om_rad = omega[i] * om_scale;
        so = T(std::sin(om_rad));
        co = T(std::cos(om_rad));
        u[0] = co * tx - so * ty;
        u[1] = so * tx + co * ty;
        u[2] = tz;
        matvec(mat, u, o);
        if (X_SOA) {
            d[0] = x0[i] - o[0];
            d[1] = x1[i] - o[1];
            d[2] = x2[i] - o[2];
        } else {
            d[0] = x0[i * 3 + 0] - o[0];
            d[1] = x0[i * 3 + 1] - o[1];
            d[2] = x0[i * 3 + 2] - o[2];
        }
        T R = d[1] * d[1] + d[2] * d[2];
        T norm = std::sqrt(d[0] * d[0] + R);
        modyz = T(1) / norm;
        T tth_v = T(DEG) * std::atan2(std::sqrt(R), d[0]);
        k[0] = -ds * R * modyz / (d[0] + norm);
        k[1] = ds * d[1] * modyz;
        k[2] = ds * d[2] * modyz;
        T eta_v = T(DEG) * std::atan2(-d[1], d[2]);
        T ds_v = std::sqrt(k[0] * k[0] + k[1] * k[1] + k[2] * k[2]);
        matTvec(mat, k, v);
        T gx_v =  co * v[0] + so * v[1];
        T gy_v = -so * v[0] + co * v[1];
        T gz_v = v[2];
        if (OUT_SOA) {
            o0[i] = tth_v;
            o1[i] = eta_v;
            o2[i] = ds_v;
            o3[i] = gx_v;
            o4[i] = gy_v;
            o5[i] = gz_v;
        } else {
            o0[i * 6 + 0] = tth_v;
            o0[i * 6 + 1] = eta_v;
            o0[i * 6 + 2] = ds_v;
            o0[i * 6 + 3] = gx_v;
            o0[i * 6 + 4] = gy_v;
            o0[i * 6 + 5] = gz_v;
        }
    }
}

#endif
