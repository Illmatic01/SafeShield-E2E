"""
safeshield/adapters/diffusiondrive_navsim_agent.py ——
面向真实 DiffusionDrive / TransFuser + NAVSIM 官方评测的工业级双层安全护栏 Agent

直接解析 DiffusionDrive / TransFuser 模型前向输出字典：
- `trajectory`              : (B, 8, 3) 或 (8, 3) [x, y, heading] (自车系 2Hz × 4.0s)
- `multi_modal_trajectories`: 可选 (K, 8, 3) 截断扩散多模态锚点候选轨迹
- `agent_states`            : (N, 5/7) [x, y, heading, length, width, (vx, vy)]
- `agent_labels`            : (N,) 障碍物置信度分数或 logits
- `bev_semantic_map`        : (C, H, W) 或 (H, W) BEV 语义分割图（自动提取弯道可行驶走廊！）

云端 4090 上安装 navsim 后，本类自动继承 AbstractAgent，可直接由官方 run_pdm_score.py 调用！
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from safeshield.core.types import AgentState, CandidateTrajectory, EgoState, RoadBounds, WorldSnapshot
from safeshield.core.curved_corridor import BEVDrivableSDF, CurvedRoadCorridor
from safeshield.shield.robust_cbf import RobustCBFShield
from safeshield.shield.trajectory_shield import TrajectorySafetyShield, TrajectoryShieldConfig
from safeshield.evolution.risk_memory import EpisodicRiskMemory

try:
    import torch as _torch
    _HAS_TORCH = True
except ImportError:
    _torch = None
    _HAS_TORCH = False

try:
    from navsim.agents.abstract_agent import AbstractAgent as _NavsimBase  # type: ignore
    from navsim.common.dataclasses import Trajectory as _NavsimTrajectory  # type: ignore
    _HAS_NAVSIM = True
except ImportError:
    _NavsimBase = object
    _NavsimTrajectory = None
    _HAS_NAVSIM = False


def transform_se2_points(xy: np.ndarray, origin_in_target: np.ndarray) -> np.ndarray:
    """将源坐标系下的点 (..., 2) 按源原点在目标系中的位姿 [dx, dy, dtheta] 刚体变换到目标系。"""
    dx, dy, dth = float(origin_in_target[0]), float(origin_in_target[1]), float(origin_in_target[2])
    c, s = float(np.cos(dth)), float(np.sin(dth))
    x_new = dx + xy[..., 0] * c - xy[..., 1] * s
    y_new = dy + xy[..., 0] * s + xy[..., 1] * c
    return np.stack([x_new, y_new], axis=-1)


def estimate_agent_velocities_two_frame(
    prev_agents_in_cur: List[AgentState],
    cur_agents: List[AgentState],
    dt: float = 0.5,
    max_match_dist: float = 10.0,
) -> List[AgentState]:
    """
    零真值、纯感知两帧时序关联速度估计（t-0.5s -> t=0.0s）：
    使用上一帧同一 DiffusionDrive AgentHead 的检测框经自车里程计刚体变换到当前自车系后，
    采用【沿车辆航向各向异性门控】（严禁跨车道错配！）与【非完整纯滚动运动学投影】估计真实 (vx, vy)。
    """
    if not prev_agents_in_cur or not cur_agents or dt <= 1e-4:
        return cur_agents

    used_prev = set()
    pairs = []
    for ci, ca in enumerate(cur_agents):
        hx, hy = float(np.cos(ca.yaw)), float(np.sin(ca.yaw))
        for pi, pa in enumerate(prev_agents_in_cur):
            dx = ca.x - pa.x
            dy = ca.y - pa.y
            dist = float(np.hypot(dx, dy))
            if dist > max_match_dist:
                continue
            # 无符号航向差（兼容检测头偶尔 ±π 翻转）
            dyaw = abs(float(np.arctan2(np.sin(ca.yaw - pa.yaw), np.cos(ca.yaw - pa.yaw))))
            dyaw_unsigned = min(dyaw, abs(np.pi - dyaw))
            if dyaw_unsigned > np.deg2rad(40.0):
                continue
            if ca.agent_type == "vehicle":
                # 沿车身局部系拆分为纵向位移与横向位移：严禁跨车道错配 (|d_lat| > 1.35m)
                d_lon = dx * hx + dy * hy
                d_lat = -dx * hy + dy * hx
                if abs(d_lat) > 1.35 or abs(d_lon) > 10.0:
                    continue
                cost = abs(d_lon) * 0.4 + abs(d_lat) * 2.5 + 1.5 * dyaw_unsigned
            else:
                cost = dist + 1.5 * dyaw_unsigned
            pairs.append((cost, ci, pi))
    pairs.sort(key=lambda item: item[0])

    matched_cur = set()
    for _, ci, pi in pairs:
        if ci in matched_cur or pi in used_prev:
            continue
        matched_cur.add(ci)
        used_prev.add(pi)
        ca = cur_agents[ci]
        pa = prev_agents_in_cur[pi]
        vx_raw = float(np.clip((ca.x - pa.x) / dt, -22.0, 25.0))
        vy_raw = float(np.clip((ca.y - pa.y) / dt, -15.0, 15.0))
        speed_raw = float(np.hypot(vx_raw, vy_raw))
        if speed_raw < 0.6:
            ca.vx, ca.vy = 0.0, 0.0
            ca.vel_std = 0.35
            continue

        if ca.agent_type == "vehicle":
            # 严格非完整轮式车辆运动学：四轮车辆沿航向无符号轴滚动，消除检测抖动引起的虚假跨车道侧滑
            hx, hy = float(np.cos(ca.yaw)), float(np.sin(ca.yaw))
            v_lon = vx_raw * hx + vy_raw * hy
            ca.vx = float(v_lon * hx)
            ca.vy = float(v_lon * hy)
        else:
            ca.vx = vx_raw
            ca.vy = vy_raw
        ca.vel_std = 0.35
    return cur_agents


def parse_diffusiondrive_agents(
    agent_states: np.ndarray,
    agent_labels: Optional[np.ndarray] = None,
    score_thresh: float = 0.45,
    pos_noise_std: float = 0.20,
) -> List[AgentState]:
    """
    将 DiffusionDrive / TransFuser 预测的 BEV 障碍物张量解析为标准 AgentState 列表。
    兼容 shape (N, 5): [x, y, yaw, length, width] 及 (N, 7): [x, y, yaw, length, width, vx, vy]。
    """
    states = np.asarray(agent_states, dtype=np.float64)
    if states.ndim == 3:
        states = states[0]
    if states.size == 0:
        return []

    if agent_labels is not None:
        labels = np.asarray(agent_labels, dtype=np.float64).reshape(-1)
        if labels.size > 0 and (np.min(labels) < 0.0 or np.max(labels) > 1.0):
            labels = 1.0 / (1.0 + np.exp(-np.clip(labels, -20.0, 20.0)))
    else:
        labels = np.ones(states.shape[0], dtype=np.float64)

    out: List[AgentState] = []
    for idx in range(states.shape[0]):
        conf = float(labels[idx]) if idx < labels.shape[0] else 1.0
        if conf < score_thresh:
            continue
        row = states[idx]
        x, y = float(row[0]), float(row[1])
        yaw = float(row[2]) if row.shape[0] > 2 else 0.0
        length = float(np.clip(abs(row[3]), 1.0, 14.0)) if row.shape[0] > 3 else 4.6
        width = float(np.clip(abs(row[4]), 0.6, 3.5)) if row.shape[0] > 4 else 1.9
        vx = float(row[5]) if row.shape[0] > 5 else 0.0
        vy = float(row[6]) if row.shape[0] > 6 else 0.0

        # 过滤掉自身原点处误检与超远目标
        if np.hypot(x, y) < 1.5 or np.hypot(x, y) > 45.0:
            continue
        out.append(AgentState(
            agent_id=idx + 1,
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            yaw=yaw,
            length=length,
            width=width,
            pos_std=pos_noise_std,
            vel_std=0.60 if row.shape[0] <= 5 else 0.25,
            confidence=conf,
            agent_type="pedestrian" if (length < 1.5 and width < 1.3) else "vehicle",
            source="onboard",
        ))
    return out


def _extract_diffusiondrive_drivable_mask(
    bev_semantic_map: Optional[np.ndarray],
    drivable_classes: Tuple[int, ...] = (1, 3, 5),
) -> Tuple[Optional[np.ndarray], bool]:
    """
    解析 DiffusionDrive BEV 语义图：
    - 真实 DiffusionDrive 输出 (7, 128, 256): axis 0=class, axis 1=x in [0, 32), axis 2=y in [-32, 32)
      类别定义 (transfuser_config.py): 0=bg, 1=road, 2=walkway(不可行驶!), 3=centerline, 4=static_obj, 5=vehicle, 6=pedestrian
    - 兼容通用/单元测试 (C, H, W) 或 (H, W) 掩码。
    返回 (drivable_mask, is_native_diffusiondrive_xy)。
    """
    if bev_semantic_map is None:
        return None, False
    arr = np.asarray(bev_semantic_map, dtype=np.float64)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3:
        C, H, W = arr.shape
        if C == 7 and H == 128 and W == 256:
            cls_map = np.argmax(arr, axis=0)
            drivable = np.isin(cls_map, drivable_classes).astype(np.float64)
            return drivable, True
        cls_map = np.argmax(arr, axis=0)
        drivable = np.isin(cls_map, drivable_classes).astype(np.float64)
        if np.sum(drivable) < 20 and C > 1:
            drivable = (arr[1] > 0.3).astype(np.float64)
        return drivable, False
    if arr.ndim == 2:
        return (arr > 0.5).astype(np.float64), False
    return None, False


def extract_bev_sdf(
    bev_semantic_map: Optional[np.ndarray],
) -> Optional[BEVDrivableSDF]:
    """从真实 DiffusionDrive (7, 128, 256) BEV 语义图构建精确 2D 欧氏有符号距离场 SDF。"""
    drivable, is_native = _extract_diffusiondrive_drivable_mask(bev_semantic_map)
    if drivable is None or np.sum(drivable) < 20:
        return None
    if is_native:
        return BEVDrivableSDF.from_drivable_mask_xy(drivable, x_range=(0.0, 32.0), y_range=(-32.0, 32.0))
    # 通用 (H_y, W_x) 格式需转置为 (Nx, Ny)
    return BEVDrivableSDF.from_drivable_mask_xy(drivable.T, x_range=(-32.0, 32.0), y_range=(-32.0, 32.0))


def extract_corridor_from_bev(
    bev_semantic_map: Optional[np.ndarray],
    drivable_channel: int = 1,
    x_range: Tuple[float, float] = (-32.0, 32.0),
    y_range: Tuple[float, float] = (-32.0, 32.0),
) -> Optional[CurvedRoadCorridor]:
    """从 DiffusionDrive BEV 语义分割预测 (C, H, W) 或 (H, W) 提取局部弯道可行驶走廊。"""
    drivable, is_native = _extract_diffusiondrive_drivable_mask(bev_semantic_map)
    if drivable is None or np.sum(drivable) < 10:
        return None
    if is_native:
        # DiffusionDrive 原生 (128_x, 256_y) 需转置为 CurvedRoadCorridor 期望的 (H_y, W_x)
        return CurvedRoadCorridor.from_bev_semantic_map(
            drivable.T, x_range=(0.0, 32.0), y_range=(-32.0, 32.0)
        )
    return CurvedRoadCorridor.from_bev_semantic_map(drivable, x_range=x_range, y_range=y_range)


def _xy_to_poses(xy: np.ndarray) -> np.ndarray:
    H = xy.shape[0]
    yaws = np.zeros(H, dtype=np.float64)
    for k in range(H):
        dx = float(xy[0, 0]) if k == 0 else float(xy[k, 0] - xy[k - 1, 0])
        dy = float(xy[0, 1]) if k == 0 else float(xy[k, 1] - xy[k - 1, 1])
        if np.hypot(dx, dy) > 1e-3:
            yaws[k] = float(np.arctan2(dy, dx))
        elif k > 0:
            yaws[k] = yaws[k - 1]
    return np.column_stack([xy, yaws])


class SafeShieldDiffusionDriveAgent(_NavsimBase):
    """
    可直接挂载到 NAVSIM 官方评测管线的 DiffusionDrive 双层安全防护代理。
    支持：
    - 精确解析真实 DiffusionDrive (7, 128, 256) BEV 语义图 -> 2D BEV SDF；
    - 两帧零真值时序感知速度估计 (t-0.5s -> t=0.0s)；
    - 零失真安全直通 (exact_safe_passthrough) + 多模态 20 世界线风险筛选 + C++17 Robust HOCBF-QP 兜底；
    - 注入真实上车延迟/感知噪声（用于 navmini-Robust 压力消融测试）。
    """

    def __init__(
        self,
        base_agent: Optional[Any] = None,
        traj_shield: Optional[TrajectorySafetyShield] = None,
        risk_memory: Optional[EpisodicRiskMemory] = None,
        dt: float = 0.5,
        system_delay_sec: float = 0.10,
        inject_pos_noise_std: float = 0.0,
        use_bev_sdf: bool = True,
        score_thresh: float = 0.45,
        seed: int = 42,
    ):
        self.base_agent = base_agent
        self.traj_shield = traj_shield or TrajectorySafetyShield(
            control_shield=RobustCBFShield(),
            config=TrajectoryShieldConfig(
                exact_safe_passthrough=True,
                normalize_mode_scores=True,
                w_upstream_score=2.5,
                w_safety_barrier=5.0,
                w_drivable_area=6.5,
                w_smoothness=0.15,
            ),
        )
        self.risk_memory = risk_memory
        self.dt = dt
        self.system_delay_sec = system_delay_sec
        self.inject_pos_noise_std = inject_pos_noise_std
        self.use_bev_sdf = use_bev_sdf
        self.score_thresh = score_thresh
        self._rng = np.random.default_rng(seed)

    def name(self) -> str:
        base_name = self.base_agent.name() if (self.base_agent and hasattr(self.base_agent, "name")) else "DiffusionDrive"
        return f"SafeShield-{base_name}"

    def initialize(self) -> None:
        if self.base_agent is not None and hasattr(self.base_agent, "initialize"):
            self.base_agent.initialize()

    def get_sensor_config(self) -> Any:
        if self.base_agent is not None and hasattr(self.base_agent, "get_sensor_config"):
            return self.base_agent.get_sensor_config()
        return None

    def protect_model_output(
        self,
        ego_vel: Tuple[float, float],
        model_output: Dict[str, Any],
        timestamp: float = 0.0,
        prev_agents_in_cur: Optional[List[AgentState]] = None,
        prev_dt: float = 0.5,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        核心工业接口：解析 DiffusionDrive / TransFuser 输出字典 -> 提取精确 BEV SDF / 弯道走廊与动态障碍物 ->
        执行多模态世界线优选 + 滚动时域精确 CBF-QP 安全投影 -> 输出安全 (8, 3) 轨迹与诊断指标。
        """
        def _to_np(x):
            if x is None:
                return None
            if hasattr(x, "detach"):
                return x.detach().cpu().numpy()
            return np.asarray(x)

        raw_traj = _to_np(model_output.get("trajectory"))
        if raw_traj is None:
            raise KeyError("model_output must contain 'trajectory'")
        if raw_traj.ndim == 3:
            raw_traj = raw_traj[0]

        mm_traj = _to_np(model_output.get("multi_modal_trajectories"))
        if mm_traj is not None:
            if mm_traj.ndim == 4:
                mm_traj = mm_traj[0]
            cand_arr = mm_traj
        else:
            cand_arr = raw_traj[None, :, :]

        agents = parse_diffusiondrive_agents(
            _to_np(model_output.get("agent_states")) if "agent_states" in model_output else np.zeros((0, 5)),
            _to_np(model_output.get("agent_labels")) if "agent_labels" in model_output else None,
            score_thresh=self.score_thresh,
            pos_noise_std=max(0.18, self.inject_pos_noise_std),
        )
        if prev_agents_in_cur:
            agents = estimate_agent_velocities_two_frame(prev_agents_in_cur, agents, dt=prev_dt)

        if self.inject_pos_noise_std > 0.0:
            for ag in agents:
                ag.x += float(self._rng.normal(0.0, self.inject_pos_noise_std))
                ag.y += float(self._rng.normal(0.0, self.inject_pos_noise_std))

        bev_raw = _to_np(model_output.get("bev_semantic_map"))
        # 超高速 O(H) 零拷贝预检 (<0.05ms)：直接在 float32 BEV logits 的 8 个路点局部 patch 上查 argmax，
        # 仅当 Top-1 轨迹附近确实出现非路面像素时才构建完整 2D BEV SDF，避免每帧对整张图做 argmax/EDT！
        bev_sdf = None
        corridor = None
        has_bev_info = False
        if self.use_bev_sdf and bev_raw is not None:
            arr_bev = bev_raw[0] if bev_raw.ndim == 4 else bev_raw
            if arr_bev.ndim == 3 and arr_bev.shape == (7, 128, 256):
                has_bev_info = True
                all_clear = True
                for wp in raw_traj:
                    wx, wy = float(wp[0]), float(wp[1])
                    if wx < 1.25 or wx >= 31.5 or abs(wy) >= 31.0:
                        continue
                    ix = int(np.clip(wx * 4.0, 5, 126))
                    iy = int(np.clip((wy + 32.0) * 4.0, 4, 251))
                    patch_cls = np.argmax(arr_bev[:, max(5, ix - 3) : min(128, ix + 4), max(0, iy - 4) : min(256, iy + 5)], axis=0)
                    if not np.all((patch_cls == 1) | (patch_cls == 3) | (patch_cls == 5)):
                        all_clear = False
                        break
                if not all_clear:
                    cls_full = np.argmax(arr_bev, axis=0)
                    drivable_mask = ((cls_full == 1) | (cls_full == 3) | (cls_full == 5))
                    if int(drivable_mask.sum()) >= 20:
                        bev_sdf = BEVDrivableSDF.from_drivable_mask_xy(
                            drivable_mask, x_range=(0.0, 32.0), y_range=(-32.0, 32.0)
                        )
            else:
                bev_sdf = extract_bev_sdf(arr_bev)
                has_bev_info = bev_sdf is not None
        elif not self.use_bev_sdf:
            corridor = extract_corridor_from_bev(bev_raw)
            has_bev_info = corridor is not None

        ego = EgoState(x=0.0, y=0.0, vx=float(ego_vel[0]), vy=float(ego_vel[1]), yaw=0.0)
        snap = WorldSnapshot(
            timestamp=timestamp,
            ego=ego,
            agents=agents,
            road=RoadBounds(y_min=-12.0, y_max=12.0, target_y=0.0),
            delay_sec=self.system_delay_sec,
        )
        margin_scale = self.risk_memory.query_margin_scale(snap, agents) if self.risk_memory else 1.0

        scores = _to_np(model_output.get("mode_scores"))
        K = cand_arr.shape[0]
        if scores is None:
            scores = np.linspace(1.0, 0.4, K)
        else:
            scores = np.asarray(scores, dtype=np.float64).reshape(-1)

        candidates = [
            CandidateTrajectory(waypoints=cand_arr[k], dt=self.dt, score=float(scores[k]), mode_id=k)
            for k in range(K)
        ]

        report = self.traj_shield.shield_trajectories(
            snap, candidates, corridor=corridor, bev_sdf=bev_sdf, risk_margin_scale=margin_scale
        )
        # 若零干预直通，保留上游原始 heading（含精确转向角）
        if report.total_intervention < 1e-6 and cand_arr.shape[-1] >= 3:
            sel = int(np.clip(report.selected_mode, 0, K - 1))
            safe_poses = cand_arr[sel, :, :3].astype(np.float64).copy()
        else:
            safe_poses = _xy_to_poses(report.safe_trajectory[:, :2])

        diag = {
            "selected_mode": float(report.selected_mode),
            "total_intervention": float(report.total_intervention),
            "min_horizon_h": float(report.min_horizon_h),
            "total_solve_ms": float(report.total_solve_ms),
            "num_agents": float(len(agents)),
            "has_curved_corridor": 1.0 if (has_bev_info or bev_sdf is not None or corridor is not None) else 0.0,
        }
        return safe_poses, diag

    def compute_trajectory(self, agent_input: Any) -> Any:
        """NAVSIM AbstractAgent 标准评测接口（云端安装 navsim 后自动生效）。"""
        if self.base_agent is None:
            raise RuntimeError("base_agent is None; pass a DiffusionDriveAgent or call protect_model_output().")

        ego_status = agent_input.ego_statuses[-1]
        ego_vel = (float(ego_status.ego_velocity[0]), float(ego_status.ego_velocity[1]))

        if hasattr(self.base_agent, "get_feature_builders") and hasattr(self.base_agent, "forward"):
            features = {}
            for builder in self.base_agent.get_feature_builders():
                features.update(builder.compute_features(agent_input))
            if _HAS_TORCH and hasattr(self.base_agent, "parameters"):
                dev = next(self.base_agent.parameters()).device
                features = {
                    k: (v.unsqueeze(0).to(dev) if _torch.is_tensor(v) else v)
                    for k, v in features.items()
                }
                with _torch.no_grad():
                    model_out = self.base_agent.forward(features)
            else:
                model_out = self.base_agent.forward(features)
        else:
            base_traj = self.base_agent.compute_trajectory(agent_input)
            model_out = {"trajectory": np.asarray(base_traj.poses, dtype=np.float64)}

        safe_poses, _ = self.protect_model_output(ego_vel=ego_vel, model_output=model_out)
        if _HAS_NAVSIM and _NavsimTrajectory is not None:
            return _NavsimTrajectory(safe_poses.astype(np.float32))
        return safe_poses.astype(np.float32)
