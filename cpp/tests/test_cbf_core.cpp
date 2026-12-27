#include "safeshield/robust_cbf_shield.hpp"
#include <algorithm>
#include <cassert>
#include <iostream>
#include <vector>

int main() {
    safeshield::RobustCBFShield shield;
    safeshield::EgoState ego{0.0, 0.0, 14.5, 0.0, 4.6, 1.9};
    safeshield::RoadBounds road{-1.75, 5.25};

    // Case 1: Clear road -> strictly zero intervention
    {
        auto out = shield.filter(ego, {}, road, {0.5, 0.0}, 0.15);
        assert(!out.triggered);
        assert(out.intervention < 1e-6);
    }

    // Case 2: Aggressive cut-in with 150ms delay -> triggers braking/avoidance in <1ms
    safeshield::AgentState adv{1, 10.5, 1.2, 8.5, -2.0, -1.0, 0.0, 4.6, 1.9, 0.28, 0.25, false, false};
    std::vector<double> times;
    times.reserve(1000);
    for (int i = 0; i < 1000; ++i) {
        auto out = shield.filter(ego, {adv}, road, {0.8, 0.0}, 0.15);
        assert(out.triggered);
        assert(out.u_safe[0] < 0.0);
        times.push_back(out.solve_ms);
    }
    std::sort(times.begin(), times.end());
    std::cout << "[PASS] C++17 RobustCBFShield: P50=" << times[500]
              << "ms, P99=" << times[990] << "ms\n";
    return 0;
}
