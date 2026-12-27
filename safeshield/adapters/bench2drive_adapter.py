"""
safeshield/adapters/bench2drive_adapter.py —— CARLA / Bench2Drive(-Robust) 闭环控制器适配器

将 SafeShield-E2E 的平面安全加速度输出 u_safe = [ax, ay] 映射为 CARLA 车辆底层控制量
(throttle, brake, steer)，并支持 Bench2Drive-Robust 的推理延迟补偿。
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np

from safeshield.core.types import AgentState, EgoState, RoadBounds, WorldSnapshot
from safeshield.core.dynamics import BicycleParams
from safeshield.shield.robust_cbf import RobustCBFShield


@dataclass
class CarlaControlOutput:
    throttle: float
    brake: float
    steer: float
    u_safe: np.ndarray
    triggered: bool
    solve_ms: float


class SafeShieldBench2DriveAdapter:
    """对接 CARLA / Bench2Drive 闭环评测的实时安全护栏适配器。"""

    def __init__(
        self,
        shield: Optional[RobustCBFShield] = None,
        dyn: Optional[BicycleParams] = None,
        system_delay_sec: float = 0.15,
    ):
        self.shield = shield or RobustCBFShield()
        self.dyn = dyn or BicycleParams()
        self.system_delay_sec = system_delay_sec

    def step(
        self,
        ego: EgoState,
        agents: List[AgentState],
        road: RoadBounds,
        u_nom: np.ndarray,
        timestamp: float = 0.0,
    ) -> CarlaControlOutput:
        snap = WorldSnapshot(
            timestamp=timestamp,
            ego=ego,
            agents=agents,
            road=road,
            delay_sec=self.system_delay_sec,
        )
        rep = self.shield.filter(snap, u_nom)
        ax, ay = float(rep.u_safe[0]), float(rep.u_safe[1])

        # 纵向加速度 -> 油门/刹车归一化映射
        if ax >= 0.0:
            throttle = float(np.clip(ax / self.dyn.ax_max, 0.0, 1.0))
            brake = 0.0
        else:
            throttle = 0.0
            brake = float(np.clip(-ax / abs(self.dyn.ax_min), 0.0, 1.0))

        # 横向加速度 -> 自行车模型等效前轮转角归一化映射: ay = v^2 * tan(delta) / L
        v_eff = max(ego.speed, 2.5)
        tan_delta = np.clip(ay * self.dyn.wheelbase / (v_eff * v_eff), -np.tan(self.dyn.max_steer), np.tan(self.dyn.max_steer))
        steer = float(np.clip(np.arctan(tan_delta) / self.dyn.max_steer, -1.0, 1.0))

        return CarlaControlOutput(
            throttle=throttle,
            brake=brake,
            steer=steer,
            u_safe=rep.u_safe,
            triggered=rep.triggered,
            solve_ms=rep.solve_ms,
        )
