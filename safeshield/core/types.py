"""
safeshield/core/types.py —— 工业级统一数据结构定义

设计原则：
- 与 NAVSIM / DiffusionDrive / Bench2Drive / ROS2 接口完全对齐；
- 显式携带【感知不确定性 (pos_std, vel_std)】、【系统延迟 (delay_sec)】与【低带宽 V2X 语义风险包】，
  使安全护栏与自我进化引擎能够严格感知物理世界的非理想约束。
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class EgoState:
    """自车状态（全局或局部自车坐标系）。"""
    x: float
    y: float
    vx: float
    vy: float
    yaw: float = 0.0
    ax: float = 0.0
    ay: float = 0.0
    length: float = 4.6
    width: float = 1.9

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.vx, self.vy], dtype=np.float64)


@dataclass
class AgentState:
    """交通参与者状态（含不确定性协方差与类型标签）。"""
    agent_id: int
    x: float
    y: float
    vx: float
    vy: float
    ax: float = 0.0
    ay: float = 0.0
    yaw: float = 0.0
    length: float = 4.6
    width: float = 1.9
    pos_std: float = 0.25         # 感知位置不确定性标准差 (m)
    vel_std: float = 0.25         # 感知速度不确定性标准差 (m/s)
    agent_type: str = "vehicle"   # "vehicle" | "pedestrian" | "cyclist" | "virtual_occlusion"
    confidence: float = 1.0       # 感知/V2X 置信度 [0, 1]
    source: str = "onboard"       # "onboard" | "v2x" | "occlusion_prior"

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.vx, self.vy], dtype=np.float64)


@dataclass
class V2XRiskPacket:
    """低带宽语义 V2X 协同感知包（衔接真实通信延迟与丢包约束）。"""
    sender_id: int
    timestamp: float
    comm_delay_sec: float         # 端到端无线通信时延 (s)
    packet_dropped: bool = False  # 本帧是否丢包
    agents: List[AgentState] = field(default_factory=list)


@dataclass
class RoadBounds:
    """可行驶区域边界（支持直线或局部分段走廊）。"""
    y_min: float = -1.75
    y_max: float = 5.25
    target_y: float = 0.0
    speed_limit: float = 16.0
    # 若存在交叉口允许横向通行区，可在此放宽对应 x 区间的路缘约束
    intersection_x_range: Optional[Tuple[float, float]] = None


@dataclass
class CandidateTrajectory:
    """端到端/扩散/VLA 规划器输出的单条候选未来轨迹。"""
    waypoints: np.ndarray         # shape (H, 3): [x, y, yaw] 或 (H, 4): [x, y, vx, vy]
    dt: float = 0.25              # 轨迹点间隔 (s)，如 NAVSIM 为 0.5s，高频控制为 0.1~0.25s
    score: float = 0.0            # 上游端到端模型给出的原始置信度/得分
    mode_id: int = 0


@dataclass
class WorldSnapshot:
    """某一时刻送入 SafeShield 引擎的完整环境快照。"""
    timestamp: float
    ego: EgoState
    agents: List[AgentState]
    road: RoadBounds
    delay_sec: float = 0.0                     # 上游感知+推理总延迟 (s)
    v2x_packets: List[V2XRiskPacket] = field(default_factory=list)
    occlusion_zones: List[Tuple[float, float, float]] = field(default_factory=list)
    # occlusion_zones: [(cx, cy, radius)] 盲区潜在鬼探头风险区


@dataclass
class ControlCommand:
    """底层控制输出：平面加速度 [ax, ay] 及等效物理执行量。"""
    ax: float
    ay: float

    def as_array(self) -> np.ndarray:
        return np.array([self.ax, self.ay], dtype=np.float64)


@dataclass
class ShieldReport:
    """第一层控制级 CBF-QP 安全护栏单步诊断报告。"""
    u_nom: np.ndarray
    u_safe: np.ndarray
    min_barrier_h: float
    min_ttc: float
    intervention_norm: float
    triggered: bool
    slack_obs: float
    slack_hard: float
    solve_ms: float
    active_agent_id: int = -1
    worldline_surprise: float = 0.0


@dataclass
class TrajectoryShieldReport:
    """第一层轨迹级多模态安全护栏报告（兼容 NAVSIM / DiffusionDrive）。"""
    selected_mode: int
    raw_trajectory: np.ndarray           # (H, 4) [x, y, vx, vy]
    safe_trajectory: np.ndarray          # (H, 4) [x, y, vx, vy]
    control_sequence: np.ndarray         # (H, 2) [ax, ay]
    first_step_report: ShieldReport
    total_intervention: float
    min_horizon_h: float
    total_solve_ms: float
