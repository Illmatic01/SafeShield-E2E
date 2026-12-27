#include "safeshield/robust_cbf_shield.hpp"
#include "safeshield/qp_solver.hpp"

#include <algorithm>
#include <cmath>

namespace safeshield {

RobustCBFShield::RobustCBFShield(const RobustCBFConfig& cfg) : cfg_(cfg) {}

ShieldOutput RobustCBFShield::filter(
    const EgoState& ego,
    const std::vector<AgentState>& raw_agents,
    const RoadBounds& road,
    const std::array<double, 2>& u_nom,
    double delay_sec) const {

    std::vector<std::array<double, 2>> hard_A;
    std::vector<double> hard_b;

    // 1. 路缘可行核 (Viability Kernel) 硬约束（与 Python 版 100% 数学一致）
    const double half_w = 0.5 * ego.width;
    const double y_low = road.y_min + half_w + 0.14;
    const double y_high = road.y_max - half_w - 0.14;
    const double v_eff = std::max(std::abs(ego.vx), 0.5);
    const double ay_curv = v_eff * v_eff * (std::tan(0.55) / 2.85);
    double ay_lo = -std::min(cfg_.ay_bounds[1], std::max(0.8, ay_curv));
    double ay_hi =  std::min(cfg_.ay_bounds[1], std::max(0.8, ay_curv));
    const double ay_safe = 2.0;

    const double dist_r = ego.y - y_low;
    const double stop_r = std::pow(std::max(0.0, -ego.vy), 2) / (2.0 * ay_safe);
    const double margin_r = dist_r - stop_r;
    if (dist_r < 2.2) {
        hard_A.push_back({0.0, 1.0});
        hard_b.push_back(-(cfg_.road_k1 + cfg_.road_k2) * ego.vy - cfg_.road_k1 * cfg_.road_k2 * dist_r);
        if (margin_r < 0.35) {
            const double req_ay = std::max(0.0, -ego.vy * 3.5 + std::max(0.0, -margin_r) * 6.0);
            ay_lo = std::max(ay_lo, std::min(ay_hi - 0.2, req_ay));
        } else if (dist_r < 0.55) {
            ay_lo = std::max(ay_lo, -0.3);
        }
    }
    const double dist_l = y_high - ego.y;
    const double stop_l = std::pow(std::max(0.0, ego.vy), 2) / (2.0 * ay_safe);
    const double margin_l = dist_l - stop_l;
    if (dist_l < 2.2) {
        hard_A.push_back({0.0, -1.0});
        hard_b.push_back((cfg_.road_k1 + cfg_.road_k2) * ego.vy - cfg_.road_k1 * cfg_.road_k2 * dist_l);
        if (margin_l < 0.35) {
            const double req_ay = std::max(0.0, ego.vy * 3.5 + std::max(0.0, -margin_l) * 6.0);
            ay_hi = std::min(ay_hi, std::max(ay_lo + 0.2, -req_ay));
        } else if (dist_l < 0.55) {
            ay_hi = std::min(ay_hi, 0.3);
        }
    }

    std::vector<std::array<double, 2>> soft_A;
    std::vector<double> soft_b;
    double min_h = 10.0;
    int32_t active_id = -1;
    const double tau = std::max(0.0, delay_sec);

    for (const auto& ag : raw_agents) {
        // 时延前向状态推演
        const double ax_est = ag.x + ag.vx * tau + 0.5 * ag.ax * tau * tau;
        const double ay_est = ag.y + ag.vy * tau + 0.5 * ag.ay * tau * tau;
        const double avx_est = ag.vx + ag.ax * tau;
        const double avy_est = ag.vy + ag.ay * tau;
        const double pos_std = 0.7 * ag.pos_std + 0.55 * tau * std::max(0.4, ag.vel_std) + 0.8 * tau * tau;

        const double px = ego.x - ax_est;
        const double py = ego.y - ay_est;
        const double vx = ego.vx - avx_est;
        const double vy = ego.vy - avy_est;

        // 2. 严格常半轴空间椭圆 HOCBF（a0, b0 不依赖速度，李导数 100% 精确！）
        const double sig_x = cfg_.uncertainty_sigma_scale * pos_std;
        const double sig_y = cfg_.uncertainty_sigma_scale * pos_std * 0.75;
        const double extra_pad = (ag.is_pedestrian || ag.is_virtual_occlusion) ? 0.50 : 0.0;

        const double a0 = 0.5 * (ego.length + ag.length) + cfg_.lon_safe_pad + extra_pad + sig_x;
        const double b0 = 0.5 * (ego.width + ag.width) + cfg_.lat_safe_pad + 0.5 * extra_pad + sig_y;
        const double inv_a2 = 1.0 / (a0 * a0);
        const double inv_b2 = 1.0 / (b0 * b0);

        const double h = px * px * inv_a2 + py * py * inv_b2 - 1.0;
        if (h < min_h) {
            min_h = h;
            active_id = ag.id;
        }
        const double h_dot = 2.0 * px * vx * inv_a2 + 2.0 * py * vy * inv_b2;
        if (h < cfg_.trigger_h_static || (h < cfg_.trigger_h_approach && h_dot < -0.30)) {
            const double lf2_h = 2.0 * (vx * vx * inv_a2 + vy * vy * inv_b2);
            const double lg_ax = 2.0 * px * inv_a2;
            const double lg_ay = 2.0 * py * inv_b2;  // 严格精确李导数，不做启发式缩放
            const double ax_dist = ag.is_pedestrian ? 1.2 : cfg_.adv_max_ax;
            const double ay_dist = ag.is_pedestrian ? 1.5 : cfg_.adv_max_ay;
            double disturb = std::abs(lg_ax) * ax_dist + std::abs(lg_ay) * ay_dist +
                             cfg_.robust_delay_margin * (tau / 0.15);
            if (ag.is_virtual_occlusion) disturb *= 0.72;

            const double rhs = -(lf2_h - disturb + (cfg_.k1 + cfg_.k2) * h_dot + cfg_.k1 * cfg_.k2 * h);
            soft_A.push_back({lg_ax, lg_ay});
            soft_b.push_back(rhs);
        }

        // 3. 精确 1 阶物理制动距离 CBF（防追尾 / 防切入追尾）
        const double dx = ax_est - ego.x;
        const double dy = ay_est - ego.y;
        const double lat_clear = 0.5 * (ego.width + ag.width) + 0.55;
        const bool approaching_lat = (dy * avy_est < -0.25) && (std::abs(dy) < 3.6);
        const double v_rel = ego.vx - avx_est;
        if (dx > 0.0 && dx < 42.0 && (std::abs(dy) <= lat_clear || approaching_lat) && v_rel > 0.25) {
            const double d_min = 0.5 * (ego.length + ag.length) + cfg_.lon_safe_pad + sig_x + v_rel * tau;
            const double h_b = (dx - d_min) - (v_rel * v_rel) / (2.0 * cfg_.comfort_brake_ref);
            if (h_b <= 14.0) {
                if (h_b / 8.0 < min_h) {
                    min_h = h_b / 8.0;
                    active_id = ag.id;
                }
                const double ax_w = cfg_.adv_max_ax * (approaching_lat ? 0.7 : 1.0);
                const double lg_ax_b = -(tau + v_rel / cfg_.comfort_brake_ref);
                soft_A.push_back({lg_ax_b, 0.0});
                soft_b.push_back(v_rel - 1.65 * h_b + std::abs(lg_ax_b) * ax_w);
            }
        }

        // 4. 精确 1 阶世界线冲突点预测让行 CBF（无信号交叉口 / 盲区鬼探头）
        const double py_cross = ay_est - ego.y;
        if (std::abs(avy_est) >= 0.8 && (py_cross * avy_est < 0.0)) {
            const double vy_eff = std::abs(avy_est) + std::abs(ag.ay) * 0.45;
            const double vy_mag = std::max(vy_eff, ag.is_pedestrian ? 2.2 : 2.8);
            const double t_cross = std::abs(py_cross) / vy_mag;
            if (t_cross > 0.0 && t_cross < 4.8) {
                const double half_clear_y = 0.5 * (ego.width + ag.width) + 0.8;
                const double t_enter = std::max(0.0, (std::abs(py_cross) - half_clear_y) / vy_mag);
                const double t_clear = (std::abs(py_cross) + half_clear_y) / std::max(std::abs(avy_est), 1.8) + 0.35;
                const double half_x = 0.5 * (ego.length + ag.length) + 1.35 + sig_x + ego.vx * tau;
                const double dist_stop = (ax_est - half_x) - ego.x;
                if (dist_stop > -1.5 && dist_stop < 42.0 && ego.x < ax_est + 0.5 * ag.length) {
                    const double v_e = std::max(ego.vx, 0.5);
                    const double t_arr = std::max(0.0, dist_stop / v_e);
                    const double t_clr = (ax_est + half_x - ego.x) / v_e;
                    if (t_arr <= t_clear + 0.50 && t_clr >= t_enter - 0.50) {
                        const double a_yield = 3.5;
                        const double hc = dist_stop - (ego.vx * ego.vx) / (2.0 * a_yield);
                        if (hc / 8.0 < min_h) {
                            min_h = hc / 8.0;
                            active_id = ag.id;
                        }
                        soft_A.push_back({-(tau + std::max(ego.vx, 1.0) / a_yield), 0.0});
                        soft_b.push_back(ego.vx - 1.95 * hc + 0.45 * (tau / 0.15));
                    }
                }
            }
        }
    }

    const std::array<double, 2> dyn_ay = {ay_lo, ay_hi};
    const QPResult qpres = solve_layered_cbf_qp(
        u_nom, hard_A, hard_b, soft_A, soft_b,
        cfg_.ax_bounds, dyn_ay, cfg_.u_weights,
        cfg_.slack_obs_weight, cfg_.slack_hard_weight);

    ShieldOutput out;
    out.u_safe = qpres.u_safe;
    out.min_barrier_h = min_h;
    out.intervention = qpres.intervention;
    out.slack_obs = qpres.slack_obs;
    out.slack_hard = qpres.slack_hard;
    out.triggered = qpres.triggered;
    out.solve_ms = qpres.solve_ms;
    out.active_agent_id = active_id;
    return out;
}

}  // namespace safeshield
