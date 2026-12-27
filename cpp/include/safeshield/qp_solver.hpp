#pragma once

#include "safeshield/types.hpp"
#include <array>
#include <vector>

namespace safeshield {

/**
 * Exact 4-variable Hildreth Dual Coordinate-Descent QP Solver for Layered CBF-QP:
 *   min_{ax, ay, d_obs, d_hard}  0.5 * (w_x (ax - ax0)^2 + w_y (ay - ay0)^2
 *                                       + p_obs d_obs^2 + p_hard d_hard^2)
 *   s.t.  hard_A * u + d_hard >= hard_b
 *         soft_A * u + d_obs  >= soft_b
 *         ax_min <= ax <= ax_max, ay_min <= ay <= ay_max, d_obs >= 0, d_hard >= 0
 *
 * Typical runtime on x86_64/Orin-X: < 0.02 ms (20 microseconds).
 */
QPResult solve_layered_cbf_qp(
    const std::array<double, 2>& u_nom,
    const std::vector<std::array<double, 2>>& hard_A,
    const std::vector<double>& hard_b,
    const std::vector<std::array<double, 2>>& soft_A,
    const std::vector<double>& soft_b,
    const std::array<double, 2>& ax_bounds = {-6.5, 3.2},
    const std::array<double, 2>& ay_bounds = {-3.5, 3.5},
    const std::array<double, 2>& u_weights = {1.0, 3.8},
    double slack_obs_weight = 4500.0,
    double slack_hard_weight = 1e6,
    int max_iter = 80,
    double tol = 1e-6);

}  // namespace safeshield
