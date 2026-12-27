"""
safeshield/sim/e2e_base_planner.py —— 多模态端到端规划器基线（模拟 DiffusionDrive / Hydra-MDP 输出结构）

输出接口完全对齐真实端到端规划模型：
- 给定当前 WorldSnapshot，输出 K=6 条多模态候选未来轨迹 (H=12, dt=0.20s, 2.4s 时域) 及原始置信度分，
  以及最高分模态对应的首拍标称控制指令 u_nom = [ax, ay]。
- 行为特征真实还原当前 SFT 端到端模型特点：
  * 常规顺畅道路驾驶极其丝滑、舒适度高；
  * 对本车道明显前车具备常规跟车能力；
  * 但在【突发加塞、无信号交叉口侧向闯入、遮挡盲区鬼探头、突发全力急刹 + 150ms 延迟】等长尾分布外场景中，
    会出现典型端到端反应滞后或选错激进模态的真实痛点！
"""

from typing import List, Tuple
import numpy as np

from safeshield.core.types import CandidateTrajectory, WorldSnapshot
from safeshield.core.dynamics import BicycleParams, rollout_bicycle_from_accel


class MultiModalE2EPlanner:
    """多模态锚点端到端 SFT 基线规划器（兼容 TrajectorySafetyShield 与 Control Shield）。"""

    def __init__(self, horizon: int = 12, traj_dt: float = 0.20, dyn: BicycleParams = None):
        self.horizon = horizon
        self.traj_dt = traj_dt
        self.dyn = dyn or BicycleParams()

    def _nominal_follow_accel(self, snapshot: WorldSnapshot) -> np.ndarray:
        ego = snapshot.ego
        v_des = min(snapshot.road.speed_limit, 14.5)
        ax = float(np.clip(0.80 * (v_des - ego.vx), -2.8, 2.0))
        ay = float(np.clip(-1.9 * (ego.y - snapshot.road.target_y) - 2.3 * ego.vy, -2.2, 2.2))

        # 常规 SFT 跟车：只关注已经明显落入本车道中心前方的车辆，对邻道切入和横穿反应迟钝
        for ag in snapshot.agents:
            dx = ag.x - ego.x
            dy = abs(ag.y - ego.y)
            if 0.0 < dx < 24.0 and dy < 1.35:
                safe_gap = 7.5 + 0.9 * ego.vx
                dv = ag.vx - ego.vx
                ax_f = 0.30 * (dx - safe_gap) + 0.75 * dv
                ax = min(ax, float(np.clip(ax_f, -5.0, 1.5)))

        return np.array([ax, ay], dtype=np.float64)

    def predict_nominal(self, snapshot: WorldSnapshot) -> np.ndarray:
        """快速获取最高分主模态的首拍标称控制量（用于高频 20Hz 控制闭环与 RL 训练加速）。"""
        return self._nominal_follow_accel(snapshot)

    def predict(self, snapshot: WorldSnapshot) -> Tuple[List[CandidateTrajectory], np.ndarray]:
        """
        生成 K=6 条多模态候选轨迹（类似 DiffusionDrive 截断扩散锚点输出）：
          mode 0: 标称跟车/巡航（SFT 默认最高分）
          mode 1: 柔和让行减速
          mode 2: 强力制动保本车道
          mode 3: 车道内右侧微避让 + 减速
          mode 4: 向左借道绕行（针对前方慢车/右侧鬼探头）
          mode 5: 加速通过
        """
        u0 = self._nominal_follow_accel(snapshot)
        ego_arr = snapshot.ego.as_array()
        H = self.horizon

        # 6 个典型驾驶意图锚点偏移
        mode_specs = [
            (0, u0 + np.array([0.0, 0.0]), 1.00),          # 标称 SFT 主模态
            (1, np.array([min(u0[0], -2.6), u0[1]]), 0.72),# 柔和让行
            (2, np.array([-5.2, u0[1] * 0.5]), 0.55),      # 强力制动
            (3, np.array([min(u0[0], -2.2), -1.4]), 0.50), # 右侧微让
            (4, np.array([min(u0[0], -1.0), 1.6]), 0.48),  # 左侧绕行
            (5, np.array([min(2.2, u0[0] + 1.4), u0[1]]), 0.42),  # 加速通过
        ]

        candidates: List[CandidateTrajectory] = []
        for mode_id, u_anchor, score in mode_specs:
            # 沿未来 H 步生成平滑衰减加速度序列并前向积分成物理可行轨迹
            acc_seq = np.zeros((H, 2), dtype=np.float64)
            for k in range(H):
                decay = float(np.exp(-0.18 * k))
                acc_seq[k, 0] = u_anchor[0] * decay
                acc_seq[k, 1] = u_anchor[1] * float(np.exp(-0.35 * k))
            wp = rollout_bicycle_from_accel(ego_arr, acc_seq, self.traj_dt, self.dyn)
            candidates.append(CandidateTrajectory(
                waypoints=wp,
                dt=self.traj_dt,
                score=score,
                mode_id=mode_id,
            ))

        return candidates, u0
