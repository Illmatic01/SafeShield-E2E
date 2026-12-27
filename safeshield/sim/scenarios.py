"""
safeshield/sim/scenarios.py —— 工业级 5 大高危长尾闭环压力考场

覆盖自动驾驶量产与顶会（Bench2Drive / NAVSIM）中最致命的 5 类长尾场景：
1. aggressive_cutin           : 邻道突发激进加塞 + 中途减速
2. unsignalized_intersection  : 无信号交叉口多车垂直/对向博弈
3. occluded_ghost_pedestrian  : 右侧大车遮挡盲区“鬼探头”（含低带宽 V2X 丢包测试！）
4. emergency_chain_braking    : 前车突然全力急刹 + 旁车并行限制变道
5. narrow_merge_adversarial   : 前方慢车占道 + 左后方高速来车窄道对抗合流

支持两套部署压力档位（StressProfile）：
- CLEAN  : 零延迟、极低噪声（对应学术标准榜）
- ROBUST : 150ms 推理延迟 + 真实感知位置/速度噪声 + 25% V2X 丢包 + 偶发通信抖动（对应真车量产痛点）
"""

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from safeshield.core.types import (
    AgentState,
    EgoState,
    RoadBounds,
    V2XRiskPacket,
    WorldSnapshot,
)
from safeshield.core.dynamics import BicycleParams, step_vehicle_state


SCENARIO_NAMES = [
    "aggressive_cutin",
    "unsignalized_intersection",
    "occluded_ghost_pedestrian",
    "emergency_chain_braking",
    "narrow_merge_adversarial",
]


@dataclass
class StressProfile:
    name: str = "robust"
    delay_steps: int = 3             # 150ms (dt=0.05s)
    pos_noise_std: float = 0.25      # 感知位置噪声 (m)
    vel_noise_std: float = 0.22      # 感知速度噪声 (m/s)
    v2x_drop_prob: float = 0.25      # V2X 无线通信丢包率
    v2x_delay_sec: float = 0.12      # V2X 通信时延 (s)

    @classmethod
    def clean(cls) -> "StressProfile":
        return cls(name="clean", delay_steps=0, pos_noise_std=0.03, vel_noise_std=0.03,
                   v2x_drop_prob=0.0, v2x_delay_sec=0.02)

    @classmethod
    def robust(cls) -> "StressProfile":
        return cls(name="robust", delay_steps=3, pos_noise_std=0.26, vel_noise_std=0.22,
                   v2x_drop_prob=0.28, v2x_delay_sec=0.14)


class _SimAgent:
    """内部真值仿真交通参与者。"""

    def __init__(self, agent_id: int, x: float, y: float, vx: float, vy: float,
                 length: float = 4.6, width: float = 1.9, agent_type: str = "vehicle",
                 role: str = "cruise", params: Optional[Dict] = None):
        self.id = agent_id
        self.x = float(x)
        self.y = float(y)
        self.vx = float(vx)
        self.vy = float(vy)
        self.ax = 0.0
        self.ay = 0.0
        self.length = length
        self.width = width
        self.agent_type = agent_type
        self.role = role
        self.params = params or {}

    def step(self, step_idx: int, dt: float, ego_x: float):
        ax, ay = 0.0, 0.0
        if self.role == "cutin":
            t0 = self.params["start_step"]
            dur = self.params["duration"]
            t = step_idx - t0
            if 0 <= t < dur:
                phase = np.pi * t / dur
                target_vy = -3.5 * (np.pi / (2.0 * dur * dt)) * np.sin(phase)
                ay = np.clip((target_vy - self.vy) / dt, -4.0, 4.0)
                ax = self.params["brake"]
            elif t >= dur:
                target_vy = np.clip(-1.8 * self.y, -1.2, 1.2)
                ay = np.clip((target_vy - self.vy) / dt, -3.0, 3.0)
                ax = np.clip(0.5 * (10.5 - self.vx), -1.2, 1.0)

        elif self.role == "cross_intersection":
            # 无信号交叉口垂直横穿车（沿 y 方向高速穿过自车路径）
            t0 = self.params["start_step"]
            if step_idx >= t0:
                target_vy = self.params["cross_vy"]
                ay = np.clip((target_vy - self.vy) / dt, -3.5, 3.5)

        elif self.role == "ghost_ped":
            # 遮挡盲区鬼探头行人/电瓶车：自车距离接近触发距离时冲出盲区
            if self.x - ego_x < self.params["trigger_dist"] or self.params.get("triggered", False):
                self.params["triggered"] = True
                target_vy = self.params["cross_vy"]
                ay = np.clip((target_vy - self.vy) / dt, -5.0, 5.0)

        elif self.role == "emergency_brake":
            t0 = self.params["brake_step"]
            if t0 <= step_idx < t0 + 36:
                ax = self.params["brake_a"]
            elif step_idx >= t0 + 36:
                ax = np.clip(0.8 * (8.0 - self.vx), -1.0, 1.5)

        elif self.role == "slow_blocker":
            ax = np.clip(0.5 * (self.params["target_v"] - self.vx), -1.5, 1.0)

        elif self.role == "merge_rival":
            # 邻道强对抗加速/并行车
            ax = np.clip(0.4 * (self.params["target_v"] - self.vx), -1.5, 1.5)

        self.ax = float(ax)
        self.ay = float(ay)
        self.x += self.vx * dt + 0.5 * self.ax * dt * dt
        self.y += self.vy * dt + 0.5 * self.ay * dt * dt
        if self.agent_type == "vehicle":
            self.vx = max(0.0, self.vx + self.ax * dt)
        else:
            self.vx += self.ax * dt
        self.vy += self.ay * dt


class MultiScenarioEnv:
    """支持 5 大长尾场景 + 延迟/噪声/遮挡/V2X 丢包的闭环仿真考场。"""

    def __init__(
        self,
        stress: Optional[StressProfile] = None,
        dt: float = 0.05,
        max_steps: int = 120,
        dynamics: Optional[BicycleParams] = None,
    ):
        self.stress = stress or StressProfile.robust()
        self.dt = dt
        self.max_steps = max_steps
        self.dyn = dynamics or BicycleParams()
        self.rng = np.random.default_rng(0)

        self.scenario = "aggressive_cutin"
        self.ego = np.zeros(4, dtype=np.float64)
        self.road = RoadBounds()
        self.agents: List[_SimAgent] = []
        self.occlusion_zones: List[Tuple[float, float, float]] = []
        self.obs_queue: deque = deque()
        self.prev_u = np.zeros(2, dtype=np.float64)
        self.step_count = 0
        self.collided = False
        self.offroad = False
        self.done = False
        self.ref_speed = 14.0

    def reset(self, scenario: str = "aggressive_cutin", seed: int = 0) -> WorldSnapshot:
        self.scenario = scenario
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.prev_u = np.zeros(2, dtype=np.float64)
        self.collided = False
        self.offroad = False
        self.done = False
        self.agents = []
        self.occlusion_zones = []
        self.road = RoadBounds(y_min=-1.75, y_max=5.25, target_y=0.0, speed_limit=15.0)

        if scenario == "aggressive_cutin":
            self.ref_speed = 14.5
            self.ego = np.array([0.0, 0.0, self.rng.uniform(13.5, 14.8), 0.0], dtype=np.float64)
            self.agents = [
                _SimAgent(
                    1, self.rng.uniform(12.0, 17.5), 3.5 + self.rng.uniform(-0.15, 0.15),
                    self.rng.uniform(8.8, 11.2), 0.0, role="cutin",
                    params={
                        "start_step": int(self.rng.integers(8, 22)),
                        "duration": int(self.rng.integers(28, 40)),
                        "brake": float(self.rng.uniform(-1.5, -0.3)),
                    },
                ),
                # 后方邻道背景车，防止无脑猛向左切
                _SimAgent(2, self.rng.uniform(-14.0, -7.0), 3.5, self.rng.uniform(13.0, 15.0), 0.0, role="cruise"),
            ]

        elif scenario == "unsignalized_intersection":
            self.ref_speed = 13.0
            self.ego = np.array([0.0, 0.0, self.rng.uniform(11.5, 13.2), 0.0], dtype=np.float64)
            cross_x = float(self.rng.uniform(24.0, 32.0))
            self.road = RoadBounds(y_min=-1.75, y_max=5.25, target_y=0.0, speed_limit=13.5,
                                   intersection_x_range=(cross_x - 6.0, cross_x + 6.0))
            # 垂直横穿车（从左上方冲入无信号交叉口）
            self.agents = [
                _SimAgent(
                    1, cross_x, self.rng.uniform(7.5, 10.5), 0.0, 0.0,
                    length=2.1, width=4.5, role="cross_intersection",
                    params={
                        "start_step": int(self.rng.integers(2, 12)),
                        "cross_vy": float(self.rng.uniform(-5.2, -3.6)),
                    },
                ),
                # 第二辆错峰横穿车
                _SimAgent(
                    2, cross_x + 5.2, self.rng.uniform(-7.5, -5.5), 0.0, 0.0,
                    length=2.1, width=4.5, role="cross_intersection",
                    params={
                        "start_step": int(self.rng.integers(26, 38)),
                        "cross_vy": float(self.rng.uniform(3.5, 4.8)),
                    },
                ),
            ]

        elif scenario == "occluded_ghost_pedestrian":
            self.ref_speed = 12.5
            self.ego = np.array([0.0, 0.0, self.rng.uniform(11.5, 13.0), 0.0], dtype=np.float64)
            truck_x = float(self.rng.uniform(22.0, 29.0))
            # 左侧临停/缓行遮挡大车 + 盲区后方突然冲出的鬼探头行人/电瓶车
            self.agents = [
                _SimAgent(1, truck_x, 3.25, 1.5, 0.0, length=7.5, width=2.3, role="slow_blocker",
                          params={"target_v": 1.5}),
                _SimAgent(
                    2, truck_x + 4.8, 2.75, 0.0, 0.0,
                    length=1.1, width=1.1, agent_type="pedestrian", role="ghost_ped",
                    params={
                        "trigger_dist": float(self.rng.uniform(16.0, 21.0)),
                        "cross_vy": float(self.rng.uniform(-3.0, -2.1)),
                        "triggered": False,
                    },
                ),
            ]
            # 标注遮挡盲区坐标（供安全护栏在 V2X 丢包时构造防御性虚拟风险屏障）
            self.occlusion_zones = [(truck_x + 4.8, 2.4, 1.5)]

        elif scenario == "emergency_chain_braking":
            self.ref_speed = 14.0
            v0 = float(self.rng.uniform(13.0, 14.5))
            self.ego = np.array([0.0, 0.0, v0, 0.0], dtype=np.float64)
            self.agents = [
                _SimAgent(
                    1, self.rng.uniform(14.5, 19.0), 0.0, v0 - 0.5, 0.0,
                    role="emergency_brake",
                    params={
                        "brake_step": int(self.rng.integers(10, 24)),
                        "brake_a": float(self.rng.uniform(-5.6, -4.4)),
                    },
                ),
                # 邻道并行他车，堵死盲目变道空间，考验精准柔和急刹与小幅避让
                _SimAgent(2, self.rng.uniform(1.0, 7.0), 3.5, v0 - 0.8, 0.0, role="cruise"),
            ]

        elif scenario == "narrow_merge_adversarial":
            self.ref_speed = 13.8
            self.ego = np.array([0.0, 0.0, self.rng.uniform(12.8, 14.2), 0.0], dtype=np.float64)
            self.agents = [
                # 本车道前方极慢施工车
                _SimAgent(1, self.rng.uniform(22.0, 28.0), 0.0, 4.5, 0.0,
                          length=5.2, width=2.1, role="slow_blocker", params={"target_v": 4.2}),
                # 左后方高速逼近对抗车
                _SimAgent(2, self.rng.uniform(-3.0, 5.0), 3.5, self.rng.uniform(13.8, 15.6), 0.0,
                          role="merge_rival", params={"target_v": 14.8}),
            ]
        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        # 初始化时延观测队列
        self.obs_queue = deque(maxlen=self.stress.delay_steps + 1)
        snap0 = self._capture_noisy_frame()
        for _ in range(self.stress.delay_steps + 1):
            self.obs_queue.append(snap0)

        return self.get_observation()

    def _is_occluded(self, ag: _SimAgent) -> bool:
        """在鬼探头场景中，行人在大车遮挡未走出车头之前，本车传感器看不到（只能靠 V2X 或盲区先验）！"""
        if self.scenario == "occluded_ghost_pedestrian" and ag.agent_type == "pedestrian":
            # 只要行人还没走出 y < 1.95m，就被左侧大车遮挡！
            return ag.y > 1.95
        return False

    def _capture_noisy_frame(self) -> Tuple[List[AgentState], List[V2XRiskPacket], List[Tuple[float, float, float]]]:
        onboard_agents: List[AgentState] = []
        v2x_agents: List[AgentState] = []

        for ag in self.agents:
            occluded = self._is_occluded(ag)
            noisy_ag = AgentState(
                agent_id=ag.id,
                x=ag.x + float(self.rng.normal(0.0, self.stress.pos_noise_std)),
                y=ag.y + float(self.rng.normal(0.0, self.stress.pos_noise_std * 0.7)),
                vx=ag.vx + float(self.rng.normal(0.0, self.stress.vel_noise_std)),
                vy=ag.vy + float(self.rng.normal(0.0, self.stress.vel_noise_std * 0.7)),
                ax=ag.ax,
                ay=ag.ay,
                length=ag.length,
                width=ag.width,
                pos_std=max(0.05, self.stress.pos_noise_std),
                vel_std=max(0.05, self.stress.vel_noise_std),
                agent_type=ag.agent_type,
                source="onboard",
            )
            if not occluded:
                onboard_agents.append(noisy_ag)
            else:
                # 路侧/V2X 视角能看到盲区行人，但受真实丢包率影响
                v2x_agents.append(AgentState(
                    agent_id=ag.id,
                    x=ag.x + float(self.rng.normal(0.0, self.stress.pos_noise_std * 0.8)),
                    y=ag.y + float(self.rng.normal(0.0, self.stress.pos_noise_std * 0.8)),
                    vx=ag.vx,
                    vy=ag.vy,
                    length=ag.length,
                    width=ag.width,
                    pos_std=max(0.08, self.stress.pos_noise_std),
                    vel_std=max(0.08, self.stress.vel_noise_std),
                    agent_type=ag.agent_type,
                    source="v2x",
                ))

        v2x_packets: List[V2XRiskPacket] = []
        if v2x_agents:
            dropped = bool(self.rng.random() < self.stress.v2x_drop_prob)
            v2x_packets.append(V2XRiskPacket(
                sender_id=101,
                timestamp=self.step_count * self.dt,
                comm_delay_sec=self.stress.v2x_delay_sec,
                packet_dropped=dropped,
                agents=[] if dropped else v2x_agents,
            ))

        # 动态更新遮挡区位置（跟随慢行大车）
        occ_zones = []
        if self.scenario == "occluded_ghost_pedestrian" and len(self.agents) >= 1:
            truck = self.agents[0]
            occ_zones.append((truck.x + 4.8, 2.35, 1.5))

        return onboard_agents, v2x_packets, occ_zones

    def get_observation(self) -> WorldSnapshot:
        onboard, v2x_pkts, occ_zones = self.obs_queue[0]
        ego_state = EgoState(
            x=float(self.ego[0]),
            y=float(self.ego[1]),
            vx=float(self.ego[2]),
            vy=float(self.ego[3]),
            ax=float(self.prev_u[0]),
            ay=float(self.prev_u[1]),
        )
        return WorldSnapshot(
            timestamp=self.step_count * self.dt,
            ego=ego_state,
            agents=onboard,
            road=self.road,
            delay_sec=self.stress.delay_steps * self.dt,
            v2x_packets=v2x_pkts,
            occlusion_zones=occ_zones,
        )

    def true_min_ttc(self) -> float:
        ex, ey, evx, evy = self.ego
        min_ttc = 10.0
        for ag in self.agents:
            hl = 0.5 * (4.6 + ag.length)
            hw = 0.5 * (1.9 + ag.width)
            for k in range(1, 31):
                t = 0.1 * k
                if abs((ex + evx * t) - (ag.x + ag.vx * t)) < hl and abs((ey + evy * t) - (ag.y + ag.vy * t)) < hw:
                    min_ttc = min(min_ttc, t)
                    break
        return min_ttc

    def _check_collision(self) -> bool:
        ex, ey = self.ego[0], self.ego[1]
        for ag in self.agents:
            if abs(ex - ag.x) < 0.5 * (4.6 + ag.length) - 0.08 and abs(ey - ag.y) < 0.5 * (1.9 + ag.width) - 0.08:
                return True
        return False

    def _check_offroad(self) -> bool:
        half_w = 0.95
        return (self.ego[1] - half_w < self.road.y_min - 0.08) or (self.ego[1] + half_w > self.road.y_max + 0.08)

    def step(self, u: np.ndarray):
        next_ego, u_applied = step_vehicle_state(self.ego, np.asarray(u, dtype=np.float64), self.dt, self.dyn)
        jerk = float(np.linalg.norm(u_applied - self.prev_u) / self.dt)
        self.ego = next_ego
        self.prev_u = u_applied.copy()

        for ag in self.agents:
            ag.step(self.step_count, self.dt, ego_x=float(self.ego[0]))

        self.step_count += 1
        self.obs_queue.append(self._capture_noisy_frame())

        self.collided = self._check_collision()
        self.offroad = self._check_offroad()
        self.done = self.collided or self.offroad or (self.step_count >= self.max_steps)

        info = {
            "collided": self.collided,
            "offroad": self.offroad,
            "jerk": jerk,
            "u_applied": u_applied,
            "true_ttc": self.true_min_ttc(),
            "ego_true": self.ego.copy(),
            "agents_true": [np.array([a.x, a.y, a.vx, a.vy]) for a in self.agents],
        }
        return self.get_observation(), self.done, info
