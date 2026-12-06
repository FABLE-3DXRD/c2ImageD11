#ifndef COMPUTE_GV_HPP
#define COMPUTE_GV_HPP

#include <cmath>
#include <cstdint>
#include "ImageD11_cmath.h"

template<typename T, typename TOmega, bool X_SOA, bool GV_SOA>
static void compute_gv_impl(
    const T *__restrict x0, const T *__restrict x1, const T *__restrict x2,
    const TOmega *__restrict omega, double omegasign, double wvln,
    double wedge, double chi, const double t[3],
    T *__restrict g0, T *__restrict g1, T *__restrict g2, intptr_t n)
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
        k[0] = -ds * R * modyz / (d[0] + norm);
        k[1] = ds * d[1] * modyz;
        k[2] = ds * d[2] * modyz;
        matTvec(mat, k, v);
        T gx_v =  co * v[0] + so * v[1];
        T gy_v = -so * v[0] + co * v[1];
        T gz_v = v[2];
        if (GV_SOA) {
            g0[i] = gx_v;
            g1[i] = gy_v;
            g2[i] = gz_v;
        } else {
            g0[i * 3 + 0] = gx_v;
            g0[i * 3 + 1] = gy_v;
            g0[i * 3 + 2] = gz_v;
        }
    }
}

#endif
