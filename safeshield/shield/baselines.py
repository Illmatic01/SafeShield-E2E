"""
safeshield/shield/baselines.py —— 工业现役规则兜底 & 学术经典传统 CBF 基线（用于公平对比）

1. RuleAEBFallback：模拟传统量产车 C++ TTC/距离规则急刹兜底（无法横向柔和避险、易触发急刹抖动）；
2. VanillaHardCBF：经典圆形无时延补偿 HOCBF（对比我们的时延/不确定性鲁棒椭圆 HOCBF）。
"""

import time
import numpy as np

from safeshield.core.types import ShieldReport, WorldSnapshot
from safeshield.core.dynamics import BicycleParams, dynamic_ay_bounds
from safeshield.core.qp_solver import solve_layered_cbf_qp


class RuleAEBFallback:
    """工业现役规则安全兜底基线（TTC + 纵向距离硬阈值触发紧急制动）。"""

    def __init__(self, ttc_thresh: float = 1.65, dist_thresh: float = 6.8, dyn: BicycleParams = None):
        self.ttc_thresh = ttc_thresh
        self.dist_thresh = dist_thresh
        self.dyn = dyn or BicycleParams()

    def reset(self):
        pass

    def filter(self, snapshot: WorldSnapshot, u_nom: np.ndarray) -> ShieldReport:
        t0 = time.perf_counter()
        u_nom_arr = np.asarray(u_nom, dtype=np.float64)
        u_safe = u_nom_arr.copy()
        ego = snapshot.ego
        min_ttc = 10.0
        min_h = 5.0
        triggered = False
        active_id = -1

        for ag in snapshot.agents:
            dx = ag.x - ego.x
            dy = abs(ag.y - ego.y)
            # 规则 AEB 仅看本车道前方走廊（含部分压线目标）
            if -1.0 < dx < 32.0 and dy < 2.25:
                rel_v = ego.vx - ag.vx
                gap = dx - 0.5 * (ego.length + ag.length)
                ttc = (gap / rel_v) if rel_v > 0.3 else 10.0
                min_ttc = min(min_ttc, max(0.0, ttc))
                h_est = gap / 6.0
                if h_est < min_h:
                    min_h = h_est
                    active_id = ag.agent_id
                if gap < self.dist_thresh or (0.0 <= ttc < self.ttc_thresh):
                    # 典型规则 AEB：强行拉满制动，缺乏最小侵入与横向协同
                    brake = -6.0 if (ttc < 1.0 or gap < 3.5) else -4.2
                    u_safe[0] = min(u_safe[0], brake)
                    triggered = True

        # 简单路缘防压线
        half_w = 0.5 * ego.width
        if ego.y - half_w < snapshot.road.y_min + 0.25 and u_safe[1] < 0:
            u_safe[1] = 1.5
            triggered = True
        if ego.y + half_w > snapshot.road.y_max - 0.25 and u_safe[1] > 0:
            u_safe[1] = -1.5
            triggered = True

        interv = float(np.linalg.norm(u_safe - u_nom_arr))
        return ShieldReport(
            u_nom=u_nom_arr,
            u_safe=u_safe,
            min_barrier_h=float(min_h),
            min_ttc=float(min_ttc),
            intervention_norm=interv,
            triggered=bool(triggered and interv > 1e-3),
            slack_obs=0.0,
            slack_hard=0.0,
            solve_ms=(time.perf_counter() - t0) * 1000.0,
            active_agent_id=active_id,
        )


class VanillaHardCBF:
    """学术经典圆形 HOCBF 基线（不做延迟补偿、不做感知噪声扩张、不做 V2X/盲区融合）。"""

    def __init__(self, radius: float = 6.2, k1: float = 1.8, k2: float = 2.4, dyn: BicycleParams = None):
        self.radius = radius
        self.k1 = k1
        self.k2 = k2
        self.dyn = dyn or BicycleParams()

    def reset(self):
        pass

    def filter(self, snapshot: WorldSnapshot, u_nom: np.ndarray) -> ShieldReport:
        t0 = time.perf_counter()
        u_nom_arr = np.asarray(u_nom, dtype=np.float64)
        ego = snapshot.ego

        hard_A, hard_b = [], []
        half_w = 0.5 * ego.width
        h_r = ego.y - (snapshot.road.y_min + half_w + 0.1)
        if h_r < 2.0:
            hard_A.append([0.0, 1.0])
            hard_b.append(-5.0 * ego.vy - 6.0 * h_r)
        h_l = (snapshot.road.y_max - half_w - 0.1) - ego.y
        if h_l < 2.0:
            hard_A.append([0.0, -1.0])
            hard_b.append(5.0 * ego.vy - 6.0 * h_l)

        soft_A, soft_b = [], []
        min_h = 10.0
        active_id = -1
        for ag in snapshot.agents:
            px, py = ego.x - ag.x, ego.y - ag.y
            vx, vy = ego.vx - ag.vx, ego.vy - ag.vy
            h = (px * px + py * py) / (self.radius ** 2) - 1.0
            if h < min_h:
                min_h = h
                active_id = ag.agent_id
            if h < 2.5:
                inv_r2 = 1.0 / (self.radius ** 2)
                h_dot = 2.0 * (px * vx + py * vy) * inv_r2
                lf2_h = 2.0 * (vx * vx + vy * vy) * inv_r2
                lg_ax = 2.0 * px * inv_r2
                lg_ay = 2.0 * py * inv_r2
                rhs = -(lf2_h + (self.k1 + self.k2) * h_dot + self.k1 * self.k2 * h)
                soft_A.append([lg_ax, lg_ay])
                soft_b.append(rhs)

        qpres = solve_layered_cbf_qp(
            u_nom=u_nom_arr,
            hard_A=hard_A,
            hard_b=hard_b,
            soft_A=soft_A,
            soft_b=soft_b,
            ax_bounds=(self.dyn.ax_min, self.dyn.ax_max),
            ay_bounds=dynamic_ay_bounds(ego.vx, self.dyn),
            u_weights=(1.0, 2.0),
            slack_obs_weight=6000.0,
        )
        return ShieldReport(
            u_nom=u_nom_arr,
            u_safe=qpres.u_safe,
            min_barrier_h=float(min_h),
            min_ttc=10.0,
            intervention_norm=qpres.intervention,
            triggered=qpres.triggered,
            slack_obs=qpres.slack_obs,
            slack_hard=qpres.slack_hard,
            solve_ms=(time.perf_counter() - t0) * 1000.0,
            active_agent_id=active_id,
        )
