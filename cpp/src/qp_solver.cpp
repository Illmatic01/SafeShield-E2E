#include "safeshield/qp_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace safeshield {

QPResult solve_layered_cbf_qp(
    const std::array<double, 2>& u_nom,
    const std::vector<std::array<double, 2>>& hard_A,
    const std::vector<double>& hard_b,
    const std::vector<std::array<double, 2>>& soft_A,
    const std::vector<double>& soft_b,
    const std::array<double, 2>& ax_bounds,
    const std::array<double, 2>& ay_bounds,
    const std::array<double, 2>& u_weights,
    double slack_obs_weight,
    double slack_hard_weight,
    int max_iter,
    double tol) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    QPResult res;
    const double u0x = std::clamp(u_nom[0], ax_bounds[0], ax_bounds[1]);
    const double u0y = std::clamp(u_nom[1], ay_bounds[0], ay_bounds[1]);

    // 1. Zero-intervention fast path
    bool all_safe = true;
    for (size_t i = 0; i < hard_A.size(); ++i) {
        if (hard_A[i][0] * u0x + hard_A[i][1] * u0y - hard_b[i] < -1e-7) {
            all_safe = false;
            break;
        }
    }
    if (all_safe) {
        for (size_t i = 0; i < soft_A.size(); ++i) {
            if (soft_A[i][0] * u0x + soft_A[i][1] * u0y - soft_b[i] < -1e-7) {
                all_safe = false;
                break;
            }
        }
    }
    if (all_safe) {
        res.u_safe = {u0x, u0y};
        res.triggered = false;
        res.solve_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }

    // 2. Build 4D diagonal Hessian H and linear term g
    const double wx = u_weights[0];
    const double wy = u_weights[1];
    const std::array<double, 4> h_inv = {
        1.0 / wx, 1.0 / wy, 1.0 / slack_obs_weight, 1.0 / slack_hard_weight
    };
    const std::array<double, 4> g = {-wx * u0x, -wy * u0y, 0.0, 0.0};

    // 3. Assemble inequality matrix C z >= d
    const size_t m = 6 + hard_A.size() + soft_A.size();
    std::vector<std::array<double, 4>> C;
    std::vector<double> d;
    C.reserve(m);
    d.reserve(m);

    C.push_back({1.0, 0.0, 0.0, 0.0});   d.push_back(ax_bounds[0]);
    C.push_back({-1.0, 0.0, 0.0, 0.0});  d.push_back(-ax_bounds[1]);
    C.push_back({0.0, 1.0, 0.0, 0.0});   d.push_back(ay_bounds[0]);
    C.push_back({0.0, -1.0, 0.0, 0.0});  d.push_back(-ay_bounds[1]);
    C.push_back({0.0, 0.0, 1.0, 0.0});   d.push_back(0.0);
    C.push_back({0.0, 0.0, 0.0, 1.0});   d.push_back(0.0);

    for (size_t i = 0; i < hard_A.size(); ++i) {
        C.push_back({hard_A[i][0], hard_A[i][1], 0.0, 1.0});
        d.push_back(hard_b[i]);
    }
    for (size_t i = 0; i < soft_A.size(); ++i) {
        C.push_back({soft_A[i][0], soft_A[i][1], 1.0, 0.0});
        d.push_back(soft_b[i]);
    }

    // 4. Dual QP matrices Q = C H^{-1} C^T, r = d + C H^{-1} g
    std::vector<double> Q(m * m, 0.0);
    std::vector<double> r(m, 0.0);
    for (size_t i = 0; i < m; ++i) {
        double ri = d[i];
        for (int k = 0; k < 4; ++k) {
            ri += C[i][k] * h_inv[k] * g[k];
        }
        r[i] = ri;
        for (size_t j = 0; j < m; ++j) {
            double qij = 0.0;
            for (int k = 0; k < 4; ++k) {
                qij += C[i][k] * h_inv[k] * C[j][k];
            }
            Q[i * m + j] = qij;
        }
    }

    // 5. Hildreth Gauss-Seidel iterations over lam >= 0
    std::vector<double> lam(m, 0.0);
    int it = 0;
    for (it = 1; it <= max_iter; ++it) {
        double max_diff = 0.0;
        for (size_t i = 0; i < m; ++i) {
            const double qii = std::max(Q[i * m + i], 1e-12);
            double dot = 0.0;
            const double* row_ptr = &Q[i * m];
            for (size_t j = 0; j < m; ++j) {
                dot += row_ptr[j] * lam[j];
            }
            const double old_l = lam[i];
            double new_l = old_l + (r[i] - dot) / qii;
            if (new_l < 0.0) new_l = 0.0;
            const double diff = std::abs(new_l - old_l);
            if (diff > max_diff) max_diff = diff;
            lam[i] = new_l;
        }
        if (max_diff < tol) break;
    }

    // 6. Primal recovery z* = H^{-1} (C^T lam* - g)
    std::array<double, 4> z = {0.0, 0.0, 0.0, 0.0};
    for (int k = 0; k < 4; ++k) {
        double ct_lam = 0.0;
        for (size_t i = 0; i < m; ++i) {
            ct_lam += C[i][k] * lam[i];
        }
        z[k] = h_inv[k] * (ct_lam - g[k]);
    }

    res.u_safe = {
        std::clamp(z[0], ax_bounds[0], ax_bounds[1]),
        std::clamp(z[1], ay_bounds[0], ay_bounds[1])
    };
    res.slack_obs = std::max(0.0, z[2]);
    res.slack_hard = std::max(0.0, z[3]);
    res.intervention = std::hypot(res.u_safe[0] - u0x, res.u_safe[1] - u0y);
    res.triggered = (res.intervention > 1e-3);
    res.iterations = it;
    res.solve_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
}

}  // namespace safeshield
