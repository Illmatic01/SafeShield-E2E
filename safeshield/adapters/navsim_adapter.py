"""
safeshield/adapters/navsim_adapter.py —— NAVSIM / DiffusionDrive / Hydra-MDP 工业级即插即用适配器

用途（云端单卡 4090 部署零改造）：
- 直接包裹 NAVSIM 的任意 AbstractAgent（如 DiffusionDriveAgent、HydraMDPAgent、TransfuserAgent）；
- 兼容单模态 (H, 3) 或多模态 (K, H, 3) 轨迹输出（[x, y, heading]，默认 NAVSIM 2Hz × 8 步 = 4.0s）；
- 自动在自车坐标系下执行【多世界线优选 + 滚动时域鲁棒 CBF-QP 安全投影 + 可选 Layer-2 残差修正】，
  返回满足 NAVSIM 官方 Trajectory 格式的 (H, 3) 安全轨迹。
"""

from typing import Any, List, Optional, Tuple
import numpy as np

from safeshield.core.types import (
    AgentState,
    CandidateTrajectory,
    EgoState,
    RoadBounds,
    TrajectoryShieldReport,
    WorldSnapshot,
)
from safeshield.shield.robust_cbf import RobustCBFShield
from safeshield.shield.trajectory_shield import TrajectorySafetyShield


def _poses_to_headings(xy: np.ndarray) -> np.ndarray:
    """由轨迹点 (H, 2) 计算连续航向角 yaw (H,)。"""
    H = xy.shape[0]
    yaws = np.zeros(H, dtype=np.float64)
    for k in range(H):
        if k == 0:
            dx, dy = float(xy[0, 0]), float(xy[0, 1])
        else:
            dx = float(xy[k, 0] - xy[k - 1, 0])
            dy = float(xy[k, 1] - xy[k - 1, 1])
        if np.hypot(dx, dy) > 1e-3:
            yaws[k] = float(np.arctan2(dy, dx))
        elif k > 0:
            yaws[k] = yaws[k - 1]
    return yaws


class SafeShieldNavsimWrapper:
    """
    面向 NAVSIM / DiffusionDrive 的即插即用双层安全防护包装器。

    云端 4090 接入示例（无需修改 DiffusionDrive 源码）：
        base_agent = DiffusionDriveAgent(checkpoint_path=...)
        safe_agent = SafeShieldNavsimWrapper(base_agent=base_agent, system_delay_sec=0.15)
        safe_poses = safe_agent.shield_poses(
            ego_vel=(vx, vy),
            candidate_poses=multi_modal_poses,  # shape (K, 8, 3) or (8, 3)
            detected_agents=agents,
            road_bounds=road_bounds,
        )
    """

    def __init__(
        self,
        base_agent: Optional[Any] = None,
        traj_shield: Optional[TrajectorySafetyShield] = None,
        residual_policy: Optional[Any] = None,
        dt: float = 0.5,
        system_delay_sec: float = 0.10,
    ):
        self.base_agent = base_agent
        self.traj_shield = traj_shield or TrajectorySafetyShield(control_shield=RobustCBFShield())
        self.residual_policy = residual_policy
        self.dt = dt
        self.system_delay_sec = system_delay_sec

    def shield_poses(
        self,
        ego_vel: Tuple[float, float],
        candidate_poses: np.ndarray,
        detected_agents: List[AgentState],
        road_bounds: Optional[RoadBounds] = None,
        mode_scores: Optional[np.ndarray] = None,
        timestamp: float = 0.0,
    ) -> Tuple[np.ndarray, TrajectoryShieldReport]:
        """
        核心纯张量/数组接口：
        - candidate_poses: (H, 3) 或 (K, H, 3)，自车坐标系下的 [x, y, heading]
        - 返回: (safe_poses (H, 3), TrajectoryShieldReport)
        """
        arr = np.asarray(candidate_poses, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None, :, :]  # (1, H, 3)
        K, H, _ = arr.shape

        if mode_scores is None:
            # 默认第 0 模态置信度最高，依次递减
            scores = np.linspace(1.0, 0.4, K)
        else:
            scores = np.asarray(mode_scores, dtype=np.float64)

        ego = EgoState(x=0.0, y=0.0, vx=float(ego_vel[0]), vy=float(ego_vel[1]), yaw=0.0)
        road = road_bounds or RoadBounds(y_min=-3.8, y_max=3.8, target_y=0.0)
        snap = WorldSnapshot(
            timestamp=timestamp,
            ego=ego,
            agents=detected_agents,
            road=road,
            delay_sec=self.system_delay_sec,
        )

        candidates = [
            CandidateTrajectory(waypoints=arr[k], dt=self.dt, score=float(scores[k]), mode_id=k)
            for k in range(K)
        ]

        report = self.traj_shield.shield_trajectories(snap, candidates)
        safe_xy = report.safe_trajectory[:, :2]
        safe_yaw = _poses_to_headings(safe_xy)
        safe_poses = np.column_stack([safe_xy, safe_yaw])
        return safe_poses, report

    def compute_trajectory(self, agent_input: Any) -> Any:
        """
        直接兼容 NAVSIM AbstractAgent.compute_trajectory(agent_input) 签名。
        在安装 navsim 的云端环境可直接交给 NAVSIM 官方评测脚本调用。
        """
        if self.base_agent is None:
            raise RuntimeError("base_agent is None; pass a NAVSIM AbstractAgent or call shield_poses() directly.")

        base_out = self.base_agent.compute_trajectory(agent_input)
        ego_status = agent_input.ego_statuses[-1]
        ego_vel = (float(ego_status.ego_velocity[0]), float(ego_status.ego_velocity[1]))
        raw_poses = np.asarray(base_out.poses, dtype=np.float64)

        # 若上游代理暴露了多模态预测或障碍物感知，可在此直接提取
        detected_agents: List[AgentState] = []
        if hasattr(self.base_agent, "last_detected_agents"):
            detected_agents = self.base_agent.last_detected_agents

        safe_poses, _ = self.shield_poses(
            ego_vel=ego_vel,
            candidate_poses=raw_poses,
            detected_agents=detected_agents,
        )
        # 返回与原 Trajectory 同类型对象
        base_out.poses = safe_poses.astype(np.float32)
        return base_out
