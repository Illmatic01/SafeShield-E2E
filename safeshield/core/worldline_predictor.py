"""
safeshield/core/worldline_predictor.py —— 快系统：世界线风险预知与盲区/V2X 融合引擎

对应《命运石之门》“世界线预知”核心理念：
1. 时延补偿外推：把经过 tau 秒感知/通信延迟的他车状态按恒定速度/转向趋势外推回当前物理时刻；
2. 平行世界线推演（未来 2~4 秒）：融合本车传感 + 低带宽 V2X 协同包 + 遮挡盲区虚拟风险点，
   前向推演他车与盲区鬼探头的可能演化分支，量化每条候选轨迹的 TTC、最小安全裕度与惊奇度；
3. 预测误差跟踪（Prediction Error / Surprise）：比较上一拍预测的他车未来位置与本拍实测位置，
   自动识别打破预期的“惊奇事件”，为第二层“错题本自我进化”提供精准触发信号！
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from safeshield.core.types import AgentState, WorldSnapshot


@dataclass
class WorldlineRisk:
    min_ttc: float
    min_dist: float
    prediction_error: float
    merged_agents: List[AgentState]
    occlusion_virtual_agents: List[AgentState]


class WorldlinePredictor:
    """快系统世界线风险预知与预测误差跟踪器。"""

    def __init__(self, horizon_sec: float = 3.0, step_dt: float = 0.25, alpha: float = 0.45, beta: float = 0.25):
        self.horizon_sec = horizon_sec
        self.step_dt = step_dt
        self.alpha = alpha   # Alpha-Beta 滤波位置平滑系数（抑制 20Hz 感知噪声）
        self.beta = beta     # Alpha-Beta 滤波速度平滑系数
        self._tracks: Dict[int, Tuple[float, np.ndarray]] = {}
        self._last_predictions: Dict[int, Tuple[float, np.ndarray]] = {}

    def reset(self):
        self._tracks.clear()
        self._last_predictions.clear()

    def _smooth_agent(self, ag: AgentState, now: float) -> Tuple[float, float, float, float, float]:
        """对高频带噪感知目标做 Alpha-Beta 运动学滤波，返回 (x, y, vx, vy, pred_error)。"""
        meas = np.array([ag.x, ag.y, ag.vx, ag.vy], dtype=np.float64)
        pred_err = 0.0
        if ag.agent_id in self._tracks:
            t_prev, prev = self._tracks[ag.agent_id]
            dt = now - t_prev
            if 0.005 < dt < 0.4:
                pred_x = prev[0] + prev[2] * dt
                pred_y = prev[1] + prev[3] * dt
                pred_vx = prev[2]
                pred_vy = prev[3]
                res_x = meas[0] - pred_x
                res_y = meas[1] - pred_y
                pred_err = float(np.hypot(res_x, res_y))
                # 当观测位置噪声极小时直接信任测量，高噪声时平滑抑噪
                a = 0.85 if ag.pos_std < 0.08 else self.alpha
                b = 0.85 if ag.vel_std < 0.08 else self.beta
                fx = pred_x + a * res_x
                fy = pred_y + a * res_y
                fvx = (1.0 - b) * pred_vx + b * meas[2]
                fvy = (1.0 - b) * pred_vy + b * meas[3]
                filtered = np.array([fx, fy, fvx, fvy], dtype=np.float64)
                self._tracks[ag.agent_id] = (now, filtered)
                return fx, fy, fvx, fvy, pred_err

        self._tracks[ag.agent_id] = (now, meas)
        return float(meas[0]), float(meas[1]), float(meas[2]), float(meas[3]), 0.0

    def fuse_and_compensate(self, snapshot: WorldSnapshot) -> Tuple[List[AgentState], List[AgentState], float]:
        """
        融合【Alpha-Beta 平滑后的本车延迟感知 + 低带宽 V2X 协同感知 + 盲区鬼探头先验】，
        并计算本拍的【世界线预测误差（Surprise）】。
        """
        compensated: Dict[int, AgentState] = {}
        tau = max(0.0, snapshot.delay_sec)
        now = snapshot.timestamp
        pred_errors: List[float] = []

        # 1. 本车传感器目标：先做运动学平滑抑噪，再执行时延前向补偿与不确定性扩张
        for ag in snapshot.agents:
            fx, fy, fvx, fvy, p_err = self._smooth_agent(ag, now)
            if p_err > 0.0:
                pred_errors.append(p_err)
            est_x = fx + fvx * tau + 0.5 * ag.ax * (tau ** 2)
            est_y = fy + fvy * tau + 0.5 * ag.ay * (tau ** 2)
            est_vx = fvx + ag.ax * tau
            est_vy = fvy + ag.ay * tau
            inflated_pos_std = 0.7 * ag.pos_std + 0.55 * tau * max(0.4, ag.vel_std) + 0.5 * 1.6 * (tau ** 2)
            compensated[ag.agent_id] = AgentState(
                agent_id=ag.agent_id,
                x=est_x,
                y=est_y,
                vx=est_vx,
                vy=est_vy,
                ax=ag.ax,
                ay=ag.ay,
                yaw=ag.yaw,
                length=ag.length,
                width=ag.width,
                pos_std=inflated_pos_std,
                vel_std=ag.vel_std + 0.6 * tau,
                agent_type=ag.agent_type,
                confidence=ag.confidence,
                source=ag.source,
            )

        # 2. 低带宽 V2X 协同感知融合（若未丢包，填补单车视野盲区或降低遮挡不确定性）
        for pkt in snapshot.v2x_packets:
            if pkt.packet_dropped:
                continue
            ctau = max(0.0, pkt.comm_delay_sec)
            for vag in pkt.agents:
                vx_est = vag.x + vag.vx * ctau
                vy_est = vag.y + vag.vy * ctau
                v_pos_std = 0.75 * vag.pos_std + 0.45 * ctau + 0.5 * 1.4 * (ctau ** 2)
                if vag.agent_id not in compensated:
                    compensated[vag.agent_id] = AgentState(
                        agent_id=vag.agent_id,
                        x=vx_est,
                        y=vy_est,
                        vx=vag.vx,
                        vy=vag.vy,
                        length=vag.length,
                        width=vag.width,
                        pos_std=v_pos_std,
                        vel_std=vag.vel_std + 0.5 * ctau,
                        agent_type=vag.agent_type,
                        confidence=0.92,
                        source="v2x",
                    )
                else:
                    cur = compensated[vag.agent_id]
                    w1 = 1.0 / max(cur.pos_std ** 2, 1e-4)
                    w2 = 1.0 / max(v_pos_std ** 2, 1e-4)
                    cur.x = (w1 * cur.x + w2 * vx_est) / (w1 + w2)
                    cur.y = (w1 * cur.y + w2 * vy_est) / (w1 + w2)
                    cur.pos_std = float(np.sqrt(1.0 / (w1 + w2)))

        # 3. 盲区鬼探头虚拟风险屏障（当 V2X 丢包/缺失且前方存在视线遮挡区时触发防御性虚拟目标）
        virtual_agents: List[AgentState] = []
        v2x_covers_zone = any((not p.packet_dropped) and len(p.agents) > 0 for p in snapshot.v2x_packets)
        if snapshot.occlusion_zones and not v2x_covers_zone:
            ego = snapshot.ego
            for idx, (zx, zy, zrad) in enumerate(snapshot.occlusion_zones):
                dx = zx - ego.x
                if -1.5 < dx < 28.0:
                    cross_dir = -1.0 if zy > ego.y else 1.0
                    virtual_agents.append(AgentState(
                        agent_id=9000 + idx,
                        x=zx,
                        y=zy,
                        vx=0.0,
                        vy=cross_dir * 2.5,
                        length=1.6,
                        width=1.4,
                        pos_std=0.35 + 0.20 * zrad,
                        vel_std=0.6,
                        agent_type="virtual_occlusion",
                        confidence=0.68,
                        source="occlusion_prior",
                    ))

        merged = list(compensated.values())
        mean_pred_err = float(np.max(pred_errors)) if pred_errors else 0.0
        return merged, virtual_agents, mean_pred_err

    def rollout_agent_worldlines(self, agents: List[AgentState], H: int, dt: float) -> np.ndarray:
        """
        对所有融合后的交通体推演未来 H 步的确定性主世界线: shape (N, H, 4) [x, y, vx, vy]。
        """
        n = len(agents)
        if n == 0:
            return np.zeros((0, H, 4), dtype=np.float64)
        out = np.zeros((n, H, 4), dtype=np.float64)
        for i, ag in enumerate(agents):
            x, y, vx, vy = ag.x, ag.y, ag.vx, ag.vy
            ax, ay = ag.ax, ag.ay
            for k in range(H):
                # 预测时阻尼加速度衰减，避免长时域发散
                decay = float(np.exp(-0.4 * k * dt))
                x += vx * dt + 0.5 * (ax * decay) * dt * dt
                y += vy * dt + 0.5 * (ay * decay) * dt * dt
                vx = max(0.0, vx + ax * decay * dt) if ag.agent_type == "vehicle" else vx + ax * decay * dt
                vy += ay * decay * dt
                out[i, k] = [x, y, vx, vy]
        return out

    def compute_min_ttc(self, snapshot: WorldSnapshot, agents: List[AgentState]) -> float:
        """计算自车与最近威胁目标的碰撞时间 TTC (s)。"""
        ego = snapshot.ego
        min_ttc = 10.0
        for ag in agents:
            # 沿未来 4 秒以 0.1s 精度快速扫描最小包络侵入时间
            half_l = 0.5 * (ego.length + ag.length) + 0.25
            half_w = 0.5 * (ego.width + ag.width) + 0.15
            for k in range(1, 41):
                t = 0.1 * k
                ex = ego.x + ego.vx * t
                ey = ego.y + ego.vy * t
                ax = ag.x + ag.vx * t
                ay = ag.y + ag.vy * t
                if abs(ex - ax) < half_l and abs(ey - ay) < half_w:
                    min_ttc = min(min_ttc, t)
                    break
        return min_ttc
