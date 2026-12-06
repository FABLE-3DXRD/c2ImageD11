/* score_and_refine_f64.cpp  -- f64 AoS baseline variant */
#include "score_and_refine.hpp"

/* C2PY_BEGIN
 * {
 *     "py_sig": "score_and_refine(ubi: buffer, gv: buffer, tol: float) -> int",
 *     "c_overloads": [{
 *         "when": "ubi.format == 'd' and gv.format == 'd' and gv.ndim == 2 and gv.fast_dim == 3 and (gv.slow_axis == 0 or gv.slow_dim != 3)",
 *         "sig": "void score_and_refine_f64(double ubi[3][3], const double *gv, double tol, int *n_arg, double *sumdrlv2_arg, intptr_t ng)",
 *         "outputs": {"n_arg": "int", "sumdrlv2_arg": "double"},
 *         "map": {"ubi": "ubi.ptr", "gv": "gv.ptr", "tol": "tol", "ng": "gv.slow_dim"},
 *     }],
 * }
C2PY_END */

extern "C" void score_and_refine_f64(
    double ubi[3][3], const double *gv, double tol,
    int *n_arg, double *sumdrlv2_arg, intptr_t ng)
{
    SAR_IMPL_NAME<double, double>(ubi, (const double *)gv, tol,
                                  n_arg, sumdrlv2_arg, ng);
}
