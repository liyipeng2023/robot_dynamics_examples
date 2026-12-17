#ifndef MATH_UTILS_H
#define MATH_UTILS_H
#include <dll_export.h>
#include <definitions.h>

namespace RDL{
    /**
     * @brief Calculate the transformation matrix from modified Denavit-Hartenberg (in accordance with Craig's notation and with Hayati's model) parameters.
     * 
     * @param[in] mdh           Modified Denavit-Hartenberg parameters.
     * @param[in] joint_type    Joint type (only support for revolute and prismatic).
     * @param[in] q             Joint position.
     * @param[out] data         Homogeneous transformation matrix.
     * @param[in] dim           The dimension must be 16.
     */
    RDL_EXPORT void mdh_to_transformation(const MDH& mdh, const JointType& joint_type, double q, double* data, size_t dim=16);

    /**
     * @brief Build a right-handed orthonormal contact frame R_c = [t1, t2, n] (column-major, 9 doubles) from a normal vector using Duff's singularity-free method.
     *
     * @param[in] normal  3D contact normal vector.
     * @param[out] R_out  3x3 rotation matrix in column-major order (size 9).
     */
    RDL_EXPORT void build_contact_frame(const double* normal, double* R_out);

    /**
     * @brief Exact Euclidean projection of a 3D force/impulse [ft1, ft2, fn] onto the Coulomb friction cone { ||ft||_2 <= mu * fn, fn >= 0 }.
     *
     * @param[in] f_in    Input 3D vector [ft1, ft2, fn].
     * @param[in] mu      Coulomb friction coefficient (>= 0).
     * @param[out] f_out  Projected 3D vector [ft1, ft2, fn].
     */
    RDL_EXPORT void project_coulomb_cone(const double* f_in, double mu, double* f_out);

}

#endif
