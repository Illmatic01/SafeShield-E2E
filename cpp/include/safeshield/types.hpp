#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace safeshield {

struct EgoState {
    double x{0.0};
    double y{0.0};
    double vx{0.0};
    double vy{0.0};
    double length{4.6};
    double width{1.9};
};

struct AgentState {
    int32_t id{0};
    double x{0.0};
    double y{0.0};
    double vx{0.0};
    double vy{0.0};
    double ax{0.0};
    double ay{0.0};
    double length{4.6};
    double width{1.9};
    double pos_std{0.25};
    double vel_std{0.25};
    bool is_pedestrian{false};
    bool is_virtual_occlusion{false};
};

struct RoadBounds {
    double y_min{-1.75};
    double y_max{5.25};
};

struct RobustCBFConfig {
    double k1{1.45};
    double k2{2.15};
    double road_k1{2.4};
    double road_k2{3.0};
    double lon_safe_pad{0.85};
    double lat_safe_pad{0.35};
    double comfort_brake_ref{4.2};
    double uncertainty_sigma_scale{2.0};
    double adv_max_ax{1.8};
    double adv_max_ay{1.6};
    double robust_delay_margin{0.18};
    double trigger_h_static{2.4};
    double trigger_h_approach{6.5};
    std::array<double, 2> ax_bounds{-6.5, 3.2};
    std::array<double, 2> ay_bounds{-3.5, 3.5};
    std::array<double, 2> u_weights{1.0, 3.8};
    double slack_obs_weight{4500.0};
    double slack_hard_weight{1e6};
};

struct QPResult {
    std::array<double, 2> u_safe{0.0, 0.0};
    double slack_obs{0.0};
    double slack_hard{0.0};
    double intervention{0.0};
    bool triggered{false};
    int iterations{0};
    double solve_ms{0.0};
};

struct ShieldOutput {
    std::array<double, 2> u_safe{0.0, 0.0};
    double min_barrier_h{10.0};
    double intervention{0.0};
    double slack_obs{0.0};
    double slack_hard{0.0};
    bool triggered{false};
    double solve_ms{0.0};
    int32_t active_agent_id{-1};
};

}  // namespace safeshield
