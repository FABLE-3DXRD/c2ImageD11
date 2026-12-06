/* sar_f64_aos_avx2.c -- f64 AoS AVX2 intrinsics variant */
/* Scalar-gather approach for AoS: _mm256_set_pd with 4 explicit loads.
 * Simpler than the 3-overlapping-load + shuffle approach, portable,
 * and the 12 scalar loads per 4-gv iteration are dwarfed by 36 FMAs.
 *
 * C2PY_BEGIN
 * {
 *     "py_sig": "score_and_refine(ubi: buffer, gv: buffer, tol: float) -> int",
 *     "c_overloads": [{
 *         "when": "ubi.format == 'd' and gv.format == 'd' and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3) and c2py_amd64_avx2",
 *         "sig": "void score_and_refine_f64_avx2(double ubi[3][3], const double *gv, double tol, int *n_arg, double *sumdrlv2_arg, intptr_t ng)",
 *         "outputs": {"n_arg": "int", "sumdrlv2_arg": "double"},
 *         "map": {"ubi": "ubi.ptr", "gv": "gv.ptr", "tol": "tol", "ng": "gv.slow_dim"},
 *     }],
 * }
 * C2PY_END
 */

#include <immintrin.h>
#include "sar_popcnt.h"
#include <stdint.h>
#include "../common/omp_dispatch.hpp"
#include "../common/score_tail.hpp"

extern "C" int inverse3x3(double A[3][3]);

static void sar_f64_aos_avx2_kernel(
    const double ubi[9], const double *__restrict gv,
    double tol, intptr_t ng, double *__restrict H, double *__restrict R,
    int *__restrict n_out, double *__restrict sumdrlv2_out)
{
    __m256d u00=_mm256_set1_pd(ubi[0]),u01=_mm256_set1_pd(ubi[1]),u02=_mm256_set1_pd(ubi[2]);
    __m256d u10=_mm256_set1_pd(ubi[3]),u11=_mm256_set1_pd(ubi[4]),u12=_mm256_set1_pd(ubi[5]);
    __m256d u20=_mm256_set1_pd(ubi[6]),u21=_mm256_set1_pd(ubi[7]),u22=_mm256_set1_pd(ubi[8]);
    __m256d tvec=_mm256_set1_pd(tol*tol);
    __m256d H00=_mm256_setzero_pd(),H01=_mm256_setzero_pd(),H02=_mm256_setzero_pd(),
            H10=_mm256_setzero_pd(),H11=_mm256_setzero_pd(),H12=_mm256_setzero_pd(),
            H20=_mm256_setzero_pd(),H21=_mm256_setzero_pd(),H22=_mm256_setzero_pd();
    __m256d R00=_mm256_setzero_pd(),R01=_mm256_setzero_pd(),R02=_mm256_setzero_pd(),
            R10=_mm256_setzero_pd(),R11=_mm256_setzero_pd(),R12=_mm256_setzero_pd(),
            R20=_mm256_setzero_pd(),R21=_mm256_setzero_pd(),R22=_mm256_setzero_pd();
    __m256d s_vec=_mm256_setzero_pd(); int ns=0; intptr_t k;
    for(k=0;k+4<=ng;k+=4){
        __m256d gvx=_mm256_set_pd(gv[k*3+9],gv[k*3+6],gv[k*3+3],gv[k*3+0]);
        __m256d gvy=_mm256_set_pd(gv[k*3+10],gv[k*3+7],gv[k*3+4],gv[k*3+1]);
        __m256d gvz=_mm256_set_pd(gv[k*3+11],gv[k*3+8],gv[k*3+5],gv[k*3+2]);

        __m256d hx=_mm256_fmadd_pd(u00,gvx,_mm256_fmadd_pd(u01,gvy,_mm256_mul_pd(u02,gvz)));
        __m256d hy=_mm256_fmadd_pd(u10,gvx,_mm256_fmadd_pd(u11,gvy,_mm256_mul_pd(u12,gvz)));
        __m256d hz=_mm256_fmadd_pd(u20,gvx,_mm256_fmadd_pd(u21,gvy,_mm256_mul_pd(u22,gvz)));

        __m256d ihx=_mm256_round_pd(hx,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
        __m256d ihy=_mm256_round_pd(hy,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
        __m256d ihz=_mm256_round_pd(hz,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);

        __m256d tx=_mm256_sub_pd(hx,ihx),ty=_mm256_sub_pd(hy,ihy),tz=_mm256_sub_pd(hz,ihz);
        __m256d sumsq=_mm256_fmadd_pd(tx,tx,_mm256_fmadd_pd(ty,ty,_mm256_mul_pd(tz,tz)));
        __m256d mask=_mm256_cmp_pd(sumsq,tvec,_CMP_LT_OS);
        int mm=_mm256_movemask_pd(mask); if(!mm)continue;
        ns+=popcnt32(mm); s_vec=_mm256_add_pd(s_vec,_mm256_and_pd(sumsq,mask));
#define MA(a,v) a=_mm256_add_pd(a,_mm256_and_pd(v,mask))
        MA(H00,_mm256_mul_pd(ihx,ihx));MA(H01,_mm256_mul_pd(ihx,ihy));MA(H02,_mm256_mul_pd(ihx,ihz));
        MA(H10,_mm256_mul_pd(ihy,ihx));MA(H11,_mm256_mul_pd(ihy,ihy));MA(H12,_mm256_mul_pd(ihy,ihz));
        MA(H20,_mm256_mul_pd(ihz,ihx));MA(H21,_mm256_mul_pd(ihz,ihy));MA(H22,_mm256_mul_pd(ihz,ihz));
        MA(R00,_mm256_mul_pd(ihx,gvx));MA(R01,_mm256_mul_pd(ihy,gvx));MA(R02,_mm256_mul_pd(ihz,gvx));
        MA(R10,_mm256_mul_pd(ihx,gvy));MA(R11,_mm256_mul_pd(ihy,gvy));MA(R12,_mm256_mul_pd(ihz,gvy));
        MA(R20,_mm256_mul_pd(ihx,gvz));MA(R21,_mm256_mul_pd(ihy,gvz));MA(R22,_mm256_mul_pd(ihz,gvz));
#undef MA
    }
    H[0]=hsum4(H00);H[1]=hsum4(H01);H[2]=hsum4(H02);H[3]=hsum4(H10);H[4]=hsum4(H11);H[5]=hsum4(H12);
    H[6]=hsum4(H20);H[7]=hsum4(H21);H[8]=hsum4(H22);
    R[0]=hsum4(R00);R[1]=hsum4(R01);R[2]=hsum4(R02);R[3]=hsum4(R10);R[4]=hsum4(R11);R[5]=hsum4(R12);
    R[6]=hsum4(R20);R[7]=hsum4(R21);R[8]=hsum4(R22);
    *n_out=ns; *sumdrlv2_out=hsum4(s_vec);
    sar_tail_aos(ubi, gv + k*3, tol, ng - k, H, R, n_out, sumdrlv2_out);
}

extern "C" void score_and_refine_f64_avx2(double ubi[3][3], const double *gv, double tol, int *n_arg, double *sumdrlv2_arg, intptr_t ng)
{
    double H[3][3]={{0}},R[3][3]={{0}},UB[3][3]={{0}}; int n; double sd;
    dispatch_sar_aos(sar_f64_aos_avx2_kernel, (const double *)ubi, gv, ng, tol, H, R, &n, &sd);
    if(n>0)sd/=n;
    if(inverse3x3(H)==0){int i,j,l;for(i=0;i<3;i++)for(j=0;j<3;j++)for(l=0;l<3;l++)UB[i][j]+=R[i][l]*H[l][j];}
    if(inverse3x3(UB)==0){int i,j;for(i=0;i<3;i++)for(j=0;j<3;j++)ubi[i][j]=UB[i][j];}
    *n_arg=n;*sumdrlv2_arg=sd;
}
