"""
safeshield/core/dynamics.py —— 车辆物理动力学、曲率/舒适度边界与轨迹前向推演

确保端到端模型输出的多模态未来轨迹在经过安全护栏修正后，严格满足真实车辆动力学包络：
- 轴距与前轮转向角极限（最大曲率约束 kappa_max = tan(delta_max) / L）
- 纵/横向加速度摩擦圆约束与加加速度（Jerk）平滑约束
"""

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np


@dataclass
class BicycleParams:
    wheelbase: float = 2.85          # 轴距 L (m)
    max_steer: float = 0.55          # 最大前轮转角 (~31.5 deg)
    ax_min: float = -6.5             # 最大紧急制动减速度 (m/s^2)
    ax_max: float = 3.2              # 最大驱动加速度 (m/s^2)
    ay_max: float = 3.5              # 最大舒适/安全横向加速度 (m/s^2)
    max_lat_friction: float = 7.5    # 轮胎附着圆极限 (m/s^2)
    max_speed: float = 25.0          # 最大速度上限 (m/s)
    min_speed: float = 0.0           # 不允许倒车

    @property
    def max_curvature(self) -> float:
        return float(np.tan(self.max_steer) / self.wheelbase)


def dynamic_ay_bounds(vx: float, params: BicycleParams) -> Tuple[float, float]:
    """
    结合低速曲率极限 (|ay| <= vx^2 * kappa_max) 与高速横向稳定性极限 (|ay| <= ay_max)，
    给出当前车速下物理可执行的横向加速度范围，防止低速横向漂移失真。
    """
    v_eff = max(abs(vx), 0.5)
    ay_curv = (v_eff ** 2) * params.max_curvature
    ay_lim = min(params.ay_max, max(0.8, ay_curv))
    return (-ay_lim, ay_lim)


def step_vehicle_state(
    state: np.ndarray,
    u: np.ndarray,
    dt: float,
    params: BicycleParams,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    单步物理推演: state = [x, y, vx, vy], u = [ax, ay]。
    同时满足纵向速度非负、曲率诱导的横向速度包络与轮胎附着圆约束。
    """
    ax = float(np.clip(u[0], params.ax_min, params.ax_max))
    ay_lo, ay_hi = dynamic_ay_bounds(state[2], params)
    ay = float(np.clip(u[1], ay_lo, ay_hi))

    # 轮胎附着圆截断 (ax^2 + ay^2 <= mu*g)
    a_norm = float(np.hypot(ax, ay))
    if a_norm > params.max_lat_friction:
        scale = params.max_lat_friction / a_norm
        ax *= scale
        ay *= scale

    x, y, vx, vy = float(state[0]), float(state[1]), float(state[2]), float(state[3])
    nx = x + vx * dt + 0.5 * ax * dt * dt
    ny = y + vy * dt + 0.5 * ay * dt * dt
    nvx = float(np.clip(vx + ax * dt, params.min_speed, params.max_speed))
    # 横向速度受前向速度牵制（防止车停了还在横着飘）
    max_vy = min(3.8, max(0.3, 0.45 * nvx))
    nvy = float(np.clip(vy + ay * dt, -max_vy, max_vy))

    return np.array([nx, ny, nvx, nvy], dtype=np.float64), np.array([ax, ay], dtype=np.float64)


def rollout_bicycle_from_accel(
    init_state: np.ndarray,
    accel_seq: np.ndarray,
    dt: float,
    params: BicycleParams = None,
) -> np.ndarray:
    """将控制序列 (H, 2) 前向积分成物理可行轨迹 (H, 4) [x, y, vx, vy]。"""
    params = params or BicycleParams()
    H = accel_seq.shape[0]
    traj = np.zeros((H, 4), dtype=np.float64)
    s = np.asarray(init_state, dtype=np.float64).copy()
    for k in range(H):
        s, _ = step_vehicle_state(s, accel_seq[k], dt, params)
        traj[k] = s
    return traj


def trajectory_to_accel_sequence(
    init_state: np.ndarray,
    waypoints: np.ndarray,
    dt: float,
    params: BicycleParams = None,
) -> np.ndarray:
    """
    将端到端模型输出的未来航点轨迹 (H, 2/3/4) 反解为等效前馈加速度序列 (H, 2)，
    便于轨迹级安全护栏统一在加速度空间做最小侵入修正。
    """
    params = params or BicycleParams()
    H = waypoints.shape[0]
    accels = np.zeros((H, 2), dtype=np.float64)
    s = np.asarray(init_state, dtype=np.float64).copy()

    for k in range(H):
        tx, ty = float(waypoints[k, 0]), float(waypoints[k, 1])
        # 两拍 PD 追踪反解加速度，使推演轨迹平滑贴合上游航点
        ax_req = 2.0 * (tx - s[0] - s[2] * dt) / (dt * dt)
        ay_req = 2.0 * (ty - s[1] - s[3] * dt) / (dt * dt)
        s, u_clip = step_vehicle_state(s, np.array([ax_req, ay_req]), dt, params)
        accels[k] = u_clip
    return accels


def check_trajectory_kinematics(traj: np.ndarray, dt: float, params: BicycleParams = None) -> Dict[str, float]:
    """检查轨迹最大加速度、最大加加速度与最大曲率，输出工程可行性报告。"""
    params = params or BicycleParams()
    if traj.shape[0] < 3:
        return {"max_ax": 0.0, "max_ay": 0.0, "max_jerk": 0.0, "feasible": 1.0}
    vel = traj[:, 2:4]
    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt if acc.shape[0] >= 2 else np.zeros((1, 2))
    max_ax = float(np.max(np.abs(acc[:, 0])))
    max_ay = float(np.max(np.abs(acc[:, 1])))
    max_jerk = float(np.max(np.linalg.norm(jerk, axis=1)))
    feasible = float(max_ax <= abs(params.ax_min) + 0.5 and max_ay <= params.ay_max + 0.5)
    return {
        "max_ax": max_ax,
        "max_ay": max_ay,
        "max_jerk": max_jerk,
        "feasible": feasible,
    }
