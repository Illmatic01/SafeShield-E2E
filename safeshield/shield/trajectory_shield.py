"""
safeshield/shield/trajectory_shield.py —— 引擎第一层（轨迹级）：多模态世界线优选 + 滚动时域 CBF 轨迹投影

直接对接工业界端到端 / 扩散 / VLA 规划器（如 DiffusionDrive、Hydra-MDP、UniAD、AutoVLA）：
- 输入：上游模型输出的 K 条多模态候选未来轨迹 (H, 3/4) + 当前世界快照；
- 步骤 1（世界线预知重评分）：对每条候选轨迹沿未来 2~4 秒做平行推演，过滤掉存在碰撞、越界或低安全裕度的幻觉模态；
- 步骤 2（滚动时域 CBF 轨迹投影）：若所有候选模态均存在边缘风险，将最优模态反解为控制序列，
  逐拍穿过 RobustCBFShield 生成【动力学可行 + 数学安全兜底】的新轨迹与即时安全控制量。
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import time
import numpy as np

from safeshield.core.types import (
    AgentState,
    CandidateTrajectory,
    EgoState,
    RoadBounds,
    TrajectoryShieldReport,
    WorldSnapshot,
)
from safeshield.core.dynamics import (
    BicycleParams,
    step_vehicle_state,
    trajectory_to_accel_sequence,
)
from safeshield.core.curved_corridor import BEVDrivableSDF, CurvedRoadCorridor
from safeshield.shield.robust_cbf import RobustCBFShield


@dataclass
class TrajectoryShieldConfig:
    w_upstream_score: float = 1.0       # 上游端到端/扩散置信度权重
    w_safety_barrier: float = 4.5       # 世界线安全裕度权重（强力淘汰碰撞幻觉模态）
    w_drivable_area: float = 6.0        # 可行驶区域合规权重
    w_smoothness: float = 0.25          # 轨迹平顺度权重
    projection_horizon: int = 8         # 滚动时域安全投影步数（如 8 步 × 0.25s = 2.0s 或 0.5s = 4.0s）
    exact_safe_passthrough: bool = False  # True 时对已完全安全的上游 Top-1 轨迹零失真直通
    safe_h_passthrough: float = 0.15      # 直通安全裕度阈值（大于0表示空间+制动双重严格安全）
    safe_curb_margin: float = 0.05        # 直通最小路缘净余量 (m)
    normalize_mode_scores: bool = False   # True 时对上游原始 logits 做 softmax 归一化
    horizon_sigma_growth: float = 0.04    # 预测时域位置不确定性增长率 (m/s)，避免相邻车道误报
    substep_dt: float = 0.10              # CBF 滚动投影积分步长 (0.1s 匹配 NAVSIM 10Hz 物理)
    min_mode_prob: float = 0.03           # 多模态切换最低置信度门限（严禁切到极低概率的反向/转向幻觉锚点！）
    braking_horizon_steps: int = 5        # 物理制动距离 CBF 有效近距时域步数（避免对 3.5~4.0s 外加速前车过保守）


class TrajectorySafetyShield:
    """面向多模态端到端规划器的轨迹级安全护栏（兼容 NAVSIM / DiffusionDrive）。"""

    def __init__(
        self,
        control_shield: Optional[RobustCBFShield] = None,
        config: Optional[TrajectoryShieldConfig] = None,
        dynamics: Optional[BicycleParams] = None,
    ):
        self.control_shield = control_shield or RobustCBFShield()
        self.cfg = config or TrajectoryShieldConfig()
        self.dyn = dynamics or self.control_shield.dyn

    def reset(self):
        self.control_shield.reset()

    def _evaluate_candidate_metrics_fast(
        self,
        cand: CandidateTrajectory,
        ego: EgoState,
        agent_worldlines: np.ndarray,
        agents: List[AgentState],
        snapshot: WorldSnapshot,
        corridor: Optional["CurvedRoadCorridor"] = None,
        bev_sdf: Optional["BEVDrivableSDF"] = None,
    ):
        """
        向量化世界线安全评估（与 compute_agent_barrier 空间椭圆+制动距离严格一致，耗时 < 0.08 ms/候选）：
        支持精确 2D BEV SDF、弯道走廊与全时域障碍物碰撞检测。
        """
        wp = cand.waypoints
        H = min(wp.shape[0], agent_worldlines.shape[1]) if agent_worldlines.shape[0] > 0 else wp.shape[0]
        half_w = 0.5 * ego.width
        road = snapshot.road
        cfg_cbf = self.control_shield.cfg

        ex = wp[:H, 0]
        ey = wp[:H, 1]
        if wp.shape[1] >= 4:
            evx = wp[:H, 2]
            evy = wp[:H, 3]
        else:
            prev_x = np.concatenate([[ego.x], ex[:-1]])
            prev_y = np.concatenate([[ego.y], ey[:-1]])
            evx = (ex - prev_x) / cand.dt
            evy = (ey - prev_y) / cand.dt

        # 1. 可行驶区域合规检查
        min_curb_dist = 5.0
        offroad_pen = 0.0
        for k in range(H):
            xk, yk = float(ex[k]), float(ey[k])
            if bev_sdf is not None:
                if bev_sdf.in_bounds(xk, yk):
                    d_curb, _ = bev_sdf.query(xk, yk)
                    clearance = d_curb - half_w
                    if clearance < min_curb_dist:
                        min_curb_dist = clearance
                    # 仅当明显侵入路外 (clearance < safe_curb_margin) 才计入越界惩罚，避免 BEV 边界 1 像素锯齿误切换模态
                    if clearance < self.cfg.safe_curb_margin:
                        pen_d = self.cfg.safe_curb_margin - clearance
                        offroad_pen += (pen_d ** 2) + 0.5 * pen_d
            elif corridor is not None:
                proj = corridor.project(xk, yk)
                c_min = min(proj.dist_right - half_w, proj.dist_left - half_w)
                if c_min < min_curb_dist:
                    min_curb_dist = c_min
                if proj.dist_right < half_w:
                    offroad_pen += (half_w - proj.dist_right) ** 2
                if proj.dist_left < half_w:
                    offroad_pen += (half_w - proj.dist_left) ** 2
            else:
                c_min = min((yk - half_w) - road.y_min, road.y_max - (yk + half_w))
                if c_min < min_curb_dist:
                    min_curb_dist = c_min
                if yk - half_w < road.y_min:
                    offroad_pen += (road.y_min - (yk - half_w)) ** 2
                if yk + half_w > road.y_max:
                    offroad_pen += ((yk + half_w) - road.y_max) ** 2

        # 2. 全向量化障碍物空间椭圆 + 制动距离安全裕度评估 (N_agents, H)
        min_h_traj = 5.0
        N = len(agents)
        if N > 0 and H > 0:
            aw = agent_worldlines[:, :H, :]  # (N, H, 4): [x, y, vx, vy]
            ag_x0 = np.array([a.x for a in agents], dtype=np.float64)[:, None]
            ag_len_raw = np.array([a.length for a in agents], dtype=np.float64)[:, None]
            ag_wid_raw = np.array([a.width for a in agents], dtype=np.float64)[:, None]
            ag_yaw = np.array([a.yaw for a in agents], dtype=np.float64)[:, None]
            # 精确有向包围盒 (OBB) 轴向投影：避免交叉口横向公交/卡车被误按 8m 车长沿 x 轴放大！
            ag_len = ag_len_raw * np.abs(np.cos(ag_yaw)) + ag_wid_raw * np.abs(np.sin(ag_yaw))
            ag_wid = ag_len_raw * np.abs(np.sin(ag_yaw)) + ag_wid_raw * np.abs(np.cos(ag_yaw))
            ag_sig = np.array([a.pos_std for a in agents], dtype=np.float64)[:, None]
            t_steps = (np.arange(H, dtype=np.float64) * cand.dt)[None, :]  # (1, H)

            # 因果性过滤：位于自车后方超过 2.5m 的后向跟车不参与前向主动避障（遵守交通因果律，严禁因后车逼近而前冲闯红灯！）
            rear_causal_ignore = ag_x0 < -2.5

            dx = ex[None, :] - aw[:, :, 0]   # (N, H), ego - agent
            dy = ey[None, :] - aw[:, :, 1]
            behind_far = rear_causal_ignore | ((dx > 0.5 * (ego.length + ag_len) + 1.5) & (aw[:, :, 2] <= evx[None, :] + 1.5))

            sigma_lon = cfg_cbf.uncertainty_sigma_scale * (ag_sig + self.cfg.horizon_sigma_growth * t_steps)
            sigma_lat = cfg_cbf.uncertainty_sigma_scale * (ag_sig * 0.65 + 0.35 * self.cfg.horizon_sigma_growth * t_steps)
            a0 = 0.5 * (ego.length + ag_len) + cfg_cbf.lon_safe_pad + sigma_lon
            b0 = 0.5 * (ego.width + ag_wid) + cfg_cbf.lat_safe_pad + sigma_lat

            h_space = (dx / a0) ** 2 + (dy / b0) ** 2 - 1.0
            h_space = np.where(behind_far, 5.0, h_space)

            # 1 阶物理制动距离 CBF：
            # 对运动中自车 (v0>=1.2) 或静止/低速障碍物 (v_ag<0.6) 全 4.0s 时域生效；
            # 仅对自车静止起步 (v0<1.2) 且前车已启动离去 (v_ag>=0.6) 的远端 k>=braking_horizon_steps 放宽，避免起步误刹
            d_lon = aw[:, :, 0] - ex[None, :]  # >0 表示他车在前
            v_close = np.maximum(0.0, evx[None, :] - aw[:, :, 2])
            d_min_b = 0.5 * (ego.length + ag_len) + cfg_cbf.lon_safe_pad + sigma_lon
            stop_req = (v_close ** 2) / (2.0 * cfg_cbf.comfort_brake_ref) + v_close * snapshot.delay_sec
            h_brake = (d_lon - d_min_b - stop_req) / np.maximum(a0, 2.0)
            ag_moving_away = (aw[:, :, 2] >= 0.6) & (ego.vx < 1.2) & (v_close < 4.5)
            step_mask = (np.arange(H)[None, :] < self.cfg.braking_horizon_steps) | (~ag_moving_away)
            in_lane_ahead = step_mask & (d_lon > 0.0) & (np.abs(dy) < b0 * 0.90) & (v_close > 0.5)
            h_eff = np.where(in_lane_ahead, np.minimum(h_space, h_brake), h_space)
            min_h_traj = float(np.min(h_eff))

        # 安全惩罚：h < 0.25 施加强惩罚，h < 0 施加致命惩罚
        safety_pen = 0.0
        if min_h_traj < 0.0:
            safety_pen = 4.0 + 6.0 * abs(min_h_traj)
        elif min_h_traj < 0.25:
            safety_pen = 2.0 * ((0.25 - min_h_traj) ** 2)

        acc_seq = trajectory_to_accel_sequence(ego.as_array(), wp[:H], cand.dt, self.dyn)
        jerk_cost = float(np.mean(np.linalg.norm(np.diff(acc_seq, axis=0), axis=1))) if H >= 2 else 0.0
        return min_h_traj, min_curb_dist, offroad_pen, safety_pen, jerk_cost

    def _evaluate_candidate_metrics(
        self,
        cand: CandidateTrajectory,
        ego: EgoState,
        agent_worldlines: np.ndarray,
        agents: List[AgentState],
        snapshot: WorldSnapshot,
        corridor: Optional["CurvedRoadCorridor"] = None,
        bev_sdf: Optional["BEVDrivableSDF"] = None,
    ):
        return self._evaluate_candidate_metrics_fast(
            cand, ego, agent_worldlines, agents, snapshot, corridor=corridor, bev_sdf=bev_sdf
        )

    def _score_candidate(
        self,
        cand: CandidateTrajectory,
        ego: EgoState,
        agent_worldlines: np.ndarray,
        agents: List[AgentState],
        snapshot: WorldSnapshot,
        corridor: Optional["CurvedRoadCorridor"] = None,
        bev_sdf: Optional["BEVDrivableSDF"] = None,
        upstream_score_override: Optional[float] = None,
    ) -> float:
        """在平行世界线里评估单条候选轨迹的综合安全与平顺得分（兼容弯道走廊与 BEV SDF）。"""
        _, _, offroad_pen, safety_pen, jerk_cost = self._evaluate_candidate_metrics(
            cand, ego, agent_worldlines, agents, snapshot, corridor=corridor, bev_sdf=bev_sdf
        )
        u_score = cand.score if upstream_score_override is None else upstream_score_override
        return (
            self.cfg.w_upstream_score * u_score
            - self.cfg.w_safety_barrier * safety_pen
            - self.cfg.w_drivable_area * offroad_pen
            - self.cfg.w_smoothness * jerk_cost
        )

    def shield_trajectories(
        self,
        snapshot: WorldSnapshot,
        candidates: List[CandidateTrajectory],
        corridor: Optional["CurvedRoadCorridor"] = None,
        bev_sdf: Optional["BEVDrivableSDF"] = None,
        risk_margin_scale: float = 1.0,
    ) -> TrajectoryShieldReport:
        """
        轨迹级安全护栏主入口（支持任意弯道走廊 CurvedRoadCorridor、BEV SDF 与本地风险记忆增益）：
        1. 融合时延/V2X/盲区目标并推演未来世界线；
        2. 若启用 exact_safe_passthrough 且上游 Top-1 轨迹全程严格安全，零失真直通；
        3. 否则从 K 条多模态候选轨迹中优选最安全一致的模态；
        4. 若选中模态仍存在边缘风险，按 10Hz (0.1s) 子步执行精确 C++17 CBF-QP 滚动安全投影。
        """
        t0 = time.perf_counter()
        merged, virtuals, pred_err = self.control_shield.predictor.fuse_and_compensate(snapshot)
        all_agents = merged + virtuals
        min_ttc = self.control_shield.predictor.compute_min_ttc(snapshot, merged)

        dt = candidates[0].dt
        H_full = candidates[0].waypoints.shape[0]
        H_proj = min(H_full, self.cfg.projection_horizon)
        agent_worldlines = self.control_shield.predictor.rollout_agent_worldlines(all_agents, H_full, dt)

        raw_scores = np.array([c.score for c in candidates], dtype=np.float64)
        top1_idx = int(np.argmax(raw_scores))
        if self.cfg.normalize_mode_scores and len(candidates) > 1:
            shifted = raw_scores - np.max(raw_scores)
            probs = np.exp(np.clip(shifted, -30.0, 0.0))
            norm_scores = probs / max(float(np.sum(probs)), 1e-12)
        else:
            norm_scores = raw_scores

        # 0. 零干预安全直通检查：若上游 Top-1 轨迹已满足全时域安全裕度与路缘合规，直接原样输出
        if self.cfg.exact_safe_passthrough:
            min_h_top1, min_curb_top1, offroad_top1, _, _ = self._evaluate_candidate_metrics(
                candidates[top1_idx], snapshot.ego, agent_worldlines, all_agents, snapshot,
                corridor=corridor, bev_sdf=bev_sdf,
            )
            if (
                min_h_top1 >= self.cfg.safe_h_passthrough
                and offroad_top1 <= 1e-6
                and min_curb_top1 >= self.cfg.safe_curb_margin
            ):
                chosen = candidates[top1_idx]
                wp_xy = chosen.waypoints[:, :2]
                raw_accels = trajectory_to_accel_sequence(snapshot.ego.as_array(), wp_xy, dt, self.dyn)
                pass_traj = np.zeros((H_full, 4), dtype=np.float64)
                pass_traj[:, :2] = wp_xy
                for k in range(H_full):
                    px = snapshot.ego.x if k == 0 else wp_xy[k - 1, 0]
                    py = snapshot.ego.y if k == 0 else wp_xy[k - 1, 1]
                    pass_traj[k, 2] = (wp_xy[k, 0] - px) / dt
                    pass_traj[k, 3] = (wp_xy[k, 1] - py) / dt
                total_ms = (time.perf_counter() - t0) * 1000.0
                return TrajectoryShieldReport(
                    selected_mode=chosen.mode_id,
                    raw_trajectory=pass_traj,
                    safe_trajectory=pass_traj.copy(),
                    control_sequence=raw_accels,
                    first_step_report=None,
                    total_intervention=0.0,
                    min_horizon_h=float(min_h_top1),
                    total_solve_ms=float(total_ms),
                )

        # 1. 多世界线重评分，仅在合理置信度门限内的多模态候选中优选（严禁跳入极低概率幻觉转向模态！）
        best_idx = top1_idx
        best_val = -1e18
        best_metrics = None
        for idx, cand in enumerate(candidates):
            if self.cfg.normalize_mode_scores and len(candidates) > 1 and idx != top1_idx:
                if float(norm_scores[idx]) < self.cfg.min_mode_prob:
                    continue
            m = self._evaluate_candidate_metrics(
                cand, snapshot.ego, agent_worldlines, all_agents, snapshot,
                corridor=corridor, bev_sdf=bev_sdf,
            )
            _, _, offroad_pen, safety_pen, jerk_cost = m
            val = (
                self.cfg.w_upstream_score * float(norm_scores[idx])
                - self.cfg.w_safety_barrier * safety_pen
                - self.cfg.w_drivable_area * offroad_pen
                - self.cfg.w_smoothness * jerk_cost
            )
            if val > best_val:
                best_val = val
                best_idx = idx
                best_metrics = m

        chosen = candidates[best_idx]
        # 若切换后的多模态候选已完全安全，且启用零失真直通，则直接输出该扩散模态（无离散化失真）
        if (
            self.cfg.exact_safe_passthrough
            and best_metrics is not None
            and best_metrics[0] >= self.cfg.safe_h_passthrough
            and best_metrics[2] <= 1e-6
            and best_metrics[1] >= self.cfg.safe_curb_margin
        ):
            wp_xy = chosen.waypoints[:, :2]
            raw_accels = trajectory_to_accel_sequence(snapshot.ego.as_array(), wp_xy, dt, self.dyn)
            pass_traj = np.zeros((H_full, 4), dtype=np.float64)
            pass_traj[:, :2] = wp_xy
            for k in range(H_full):
                px = snapshot.ego.x if k == 0 else wp_xy[k - 1, 0]
                py = snapshot.ego.y if k == 0 else wp_xy[k - 1, 1]
                pass_traj[k, 2] = (wp_xy[k, 0] - px) / dt
                pass_traj[k, 3] = (wp_xy[k, 1] - py) / dt
            mode_shift = float(np.mean(np.linalg.norm(wp_xy - candidates[top1_idx].waypoints[:, :2], axis=1)))
            total_ms = (time.perf_counter() - t0) * 1000.0
            return TrajectoryShieldReport(
                selected_mode=chosen.mode_id,
                raw_trajectory=pass_traj,
                safe_trajectory=pass_traj.copy(),
                control_sequence=raw_accels,
                first_step_report=None,
                total_intervention=mode_shift,
                min_horizon_h=float(best_metrics[0]),
                total_solve_ms=float(total_ms),
            )

        raw_accels = trajectory_to_accel_sequence(snapshot.ego.as_array(), chosen.waypoints, dt, self.dyn)

        raw_traj = np.zeros((H_full, 4), dtype=np.float64)
        s_raw = snapshot.ego.as_array().copy()
        for k in range(H_full):
            s_raw, _ = step_vehicle_state(s_raw, raw_accels[k], dt, self.dyn)
            raw_traj[k] = s_raw

        # 2. 10Hz 路径锁定 Frenet 弧长 + 冲击度受限 C++17 CBF-QP 安全投影：
        #    - 当选中模态本身位于路面内 (chosen_offroad == 0) 时，保持 (x(t), y(t)) = P(s(t)) 严格锁定原曲线路径，
        #      仅沿切向执行 C++17 精确 HOCBF/制动距离 CBF 平滑减速（从数学构造上杜绝弯道切角导致 DAC 下降！）；
        #    - 仅当所有合理扩散模态均已偏离路面 (chosen_offroad > 0) 时，叠加入路 BEV SDF 法向拉回修正。
        safe_traj = np.zeros((H_full, 4), dtype=np.float64)
        safe_accels = np.zeros((H_full, 2), dtype=np.float64)
        first_report = None
        total_interv = 0.0
        min_horizon_h = 10.0

        n_sub = max(1, int(round(dt / max(self.cfg.substep_dt, 0.05))))
        sub_dt = dt / float(n_sub)

        ref_pts = np.vstack([[[snapshot.ego.x, snapshot.ego.y]], chosen.waypoints[:, :2]])
        ref_diffs = np.diff(ref_pts, axis=0)
        ref_seg_lens = np.maximum(np.linalg.norm(ref_diffs, axis=1), 1e-6)
        ref_cum_s = np.concatenate([[0.0], np.cumsum(ref_seg_lens)])
        ref_total_s = float(ref_cum_s[-1])

        def _sample_ref_at_s(s_query: float) -> Tuple[np.ndarray, np.ndarray]:
            if ref_total_s < 1e-3:
                return np.array([snapshot.ego.x, snapshot.ego.y], dtype=np.float64), np.array([1.0, 0.0], dtype=np.float64)
            sq = float(np.clip(s_query, 0.0, ref_total_s))
            seg = int(np.clip(np.searchsorted(ref_cum_s, sq, side="right") - 1, 0, len(ref_seg_lens) - 1))
            frac = (sq - ref_cum_s[seg]) / ref_seg_lens[seg]
            pt = ref_pts[seg] + frac * ref_diffs[seg]
            tang = ref_diffs[seg] / ref_seg_lens[seg]
            return pt, tang

        active_indices = [
            i for i, ag in enumerate(all_agents)
            if ag.x >= -2.5 and np.hypot(ag.x, ag.y) < 42.0
        ]

        chosen_offroad = (best_metrics is not None and best_metrics[2] > 1e-4)
        chosen_min_h = float(best_metrics[0]) if best_metrics is not None else 5.0
        s_arc = 0.0
        v_lon_cur = float(np.hypot(snapshot.ego.vx, snapshot.ego.vy))
        a_lon_prev = float(snapshot.ego.ax)
        lat_offset = np.zeros(2, dtype=np.float64)
        # 世界线预知分层前瞻：
        # - 仅当平行推演预见到明确深侵入碰撞 (chosen_min_h < -0.35) 时启动早期主动平滑早刹，
        #   在极端退化场景下提前建立制动裕度；
        # - 轻微边界预警 (-0.35 <= chosen_min_h < 0.05) 交由 10Hz C++17 实时 CBF-QP 最小干预调节，
        #   确保正常路况近零侵入、不损失通行效率。
        severe_forecast = (chosen_min_h < -0.35)
        has_braked = severe_forecast
        proactive_decel = 0.0
        if severe_forecast:
            # 将深碰撞风险 [-1.5, -0.35] 平滑映射到提前舒适减速度 [-4.6, -2.0] m/s^2
            proactive_decel = float(np.clip(-2.0 + 2.2 * (chosen_min_h + 0.35), -4.6, -2.0))
        max_da_comfort = 7.2 * sub_dt

        for k in range(H_full):
            u_acc_sum = np.zeros(2, dtype=np.float64)
            v_ref_k = float(ref_seg_lens[k] / dt)
            for sub in range(n_sub):
                t_now = (k + sub / float(n_sub)) * dt
                pt_ref, tang = _sample_ref_at_s(s_arc)
                tx, ty = float(tang[0]), float(tang[1])
                pos_cur = pt_ref + lat_offset
                vx_cur = v_lon_cur * tx
                vy_cur = v_lon_cur * ty

                v_des = min(v_ref_k, v_lon_cur) if has_braked else v_ref_k
                a_lon_orig = float(np.clip((v_ref_k - v_lon_cur) / 0.45, -3.5, 2.5))
                a_lon_nom = float(np.clip((v_des - v_lon_cur) / 0.45, -3.5, 2.5))
                if proactive_decel < 0.0 and v_lon_cur > 0.2:
                    a_lon_nom = min(a_lon_nom, proactive_decel)
                if abs(a_lon_nom - a_lon_orig) > 0.05:
                    total_interv += abs(a_lon_nom - a_lon_orig) * (sub_dt / dt)
                u_nom_2d = np.array([a_lon_nom * tx, a_lon_nom * ty], dtype=np.float64)

                a_lon_cmd = a_lon_nom
                if k < H_proj:
                    sim_ego = EgoState(
                        x=float(pos_cur[0]),
                        y=float(pos_cur[1]),
                        vx=float(vx_cur),
                        vy=float(vy_cur),
                        ax=float(a_lon_prev * tx),
                        ay=float(a_lon_prev * ty),
                        length=snapshot.ego.length,
                        width=snapshot.ego.width,
                    )
                    step_agents: List[AgentState] = []
                    for i in active_indices:
                        ag = all_agents[i]
                        c_y, s_y = abs(float(np.cos(ag.yaw))), abs(float(np.sin(ag.yaw)))
                        l_eff = ag.length * c_y + ag.width * s_y
                        w_eff = ag.length * s_y + ag.width * c_y
                        step_agents.append(AgentState(
                            agent_id=ag.agent_id,
                            x=float(ag.x + ag.vx * t_now),
                            y=float(ag.y + ag.vy * t_now),
                            vx=float(ag.vx),
                            vy=float(ag.vy),
                            yaw=ag.yaw,
                            length=float(l_eff),
                            width=float(w_eff),
                            pos_std=ag.pos_std + self.cfg.horizon_sigma_growth * t_now,
                            agent_type=ag.agent_type,
                        ))
                    # 路径锁定模式下严格沿原安全曲线减速，不叠加无界横向偏移（防 BEV 边界噪声把自车推向对侧路缘）；
                    # 仅在显式传入 1D 弯道走廊 (corridor) 时启用走廊可行核约束。
                    step_corridor = corridor

                    rep = self.control_shield.filter_with_agents(
                        ego=sim_ego,
                        agents=step_agents,
                        road=RoadBounds(y_min=-50.0, y_max=50.0) if self.cfg.exact_safe_passthrough else snapshot.road,
                        u_nom=u_nom_2d,
                        delay_sec=snapshot.delay_sec if (k == 0 and sub == 0) else 0.0,
                        min_ttc=min_ttc,
                        pred_error=pred_err if (k == 0 and sub == 0) else 0.0,
                        corridor=step_corridor,
                        risk_margin_scale=risk_margin_scale,
                    )
                    if k == 0 and sub == 0:
                        first_report = rep
                    if rep.triggered:
                        a_safe_proj = float(rep.u_safe[0] * tx + rep.u_safe[1] * ty)
                        # 仅允许安全减速（严禁 CBF 因后向或侧向障碍把自车推向前方碰撞！）
                        a_lon_cmd = min(a_lon_nom, a_safe_proj)
                        if a_lon_cmd < a_lon_nom - 0.10:
                            has_braked = True
                        # 仅当非曲线路径锁定模式 (exact_safe_passthrough=False) 时允许由 CBF 叠加横向偏置
                        if not self.cfg.exact_safe_passthrough:
                            nx, ny = -ty, tx
                            a_lat_safe = float(rep.u_safe[0] * nx + rep.u_safe[1] * ny)
                            lat_offset = lat_offset + np.array([nx, ny]) * (0.5 * np.clip(a_lat_safe, -2.5, 2.5) * sub_dt * sub_dt)
                        total_interv += abs(a_lon_cmd - a_lon_nom) * (sub_dt / dt)
                    min_horizon_h = min(min_horizon_h, rep.min_barrier_h)

                # 冲击度受限平滑（兼顾 NAVSIM Comfort <= 8.37 m/s^3 与紧急制动安全性）
                if min_horizon_h > 0.0:
                    a_lon_cmd = float(np.clip(a_lon_cmd, a_lon_prev - max_da_comfort, a_lon_prev + max_da_comfort))
                else:
                    a_lon_cmd = float(np.clip(a_lon_cmd, a_lon_prev - 18.0 * sub_dt, a_lon_prev + max_da_comfort))
                a_lon_cmd = float(np.clip(a_lon_cmd, self.dyn.ax_min, self.dyn.ax_max))

                v_next = max(0.0, v_lon_cur + a_lon_cmd * sub_dt)
                ds = 0.5 * (v_lon_cur + v_next) * sub_dt
                s_arc = min(ref_total_s, s_arc + ds)
                v_lon_cur = v_next
                a_lon_prev = a_lon_cmd
                u_acc_sum += np.array([a_lon_cmd * tx, a_lon_cmd * ty], dtype=np.float64) / float(n_sub)

            pt_end, tang_end = _sample_ref_at_s(s_arc)
            pos_end = pt_end + lat_offset
            safe_traj[k] = np.array([
                float(pos_end[0]),
                float(pos_end[1]),
                float(v_lon_cur * tang_end[0]),
                float(v_lon_cur * tang_end[1]),
            ], dtype=np.float64)
            safe_accels[k] = u_acc_sum

        if self.cfg.exact_safe_passthrough and total_interv < 1e-4:
            safe_traj[:, :2] = chosen.waypoints[:, :2]

        total_ms = (time.perf_counter() - t0) * 1000.0
        return TrajectoryShieldReport(
            selected_mode=chosen.mode_id,
            raw_trajectory=raw_traj,
            safe_trajectory=safe_traj,
            control_sequence=safe_accels,
            first_step_report=first_report,
            total_intervention=float(total_interv),
            min_horizon_h=float(min_horizon_h),
            total_solve_ms=float(total_ms),
        )
