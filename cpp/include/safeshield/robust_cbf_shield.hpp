#pragma once

#include "safeshield/types.hpp"
#include <array>
#include <vector>

namespace safeshield {

class RobustCBFShield {
public:
    explicit RobustCBFShield(const RobustCBFConfig& cfg = RobustCBFConfig());

    ShieldOutput filter(
        const EgoState& ego,
        const std::vector<AgentState>& raw_agents,
        const RoadBounds& road,
        const std::array<double, 2>& u_nom,
        double delay_sec = 0.0) const;

    const RobustCBFConfig& config() const { return cfg_; }

private:
    RobustCBFConfig cfg_;
};

}  // namespace safeshield
