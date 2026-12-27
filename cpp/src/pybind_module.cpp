#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "safeshield/qp_solver.hpp"
#include "safeshield/robust_cbf_shield.hpp"

namespace py = pybind11;

PYBIND11_MODULE(safeshield_cpp, m) {
    m.doc() = "SafeShield-E2E C++17 Sub-Millisecond Robust HOCBF-QP Core";

    m.def(
        "solve_layered_qp",
        [](const std::array<double, 2>& u_nom,
           const std::vector<std::array<double, 2>>& hard_A,
           const std::vector<double>& hard_b,
           const std::vector<std::array<double, 2>>& soft_A,
           const std::vector<double>& soft_b,
           const std::array<double, 2>& ax_bounds,
           const std::array<double, 2>& ay_bounds,
           const std::array<double, 2>& u_weights,
           double slack_obs_weight,
           double slack_hard_weight) {
            auto r = safeshield::solve_layered_cbf_qp(
                u_nom, hard_A, hard_b, soft_A, soft_b,
                ax_bounds, ay_bounds, u_weights,
                slack_obs_weight, slack_hard_weight);
            return py::make_tuple(r.u_safe, r.slack_obs, r.slack_hard, r.intervention, r.triggered);
        },
        "Solve layered hard/soft CBF-QP in C++17 (<0.05ms)");
}
