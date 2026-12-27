"""
safeshield/evolution/risk_memory.py —— 慢系统显式情景风险记忆图谱（Episodic Risk Memory）

直接呼应《研究方向探讨》里的核心构想：
- 不只依赖黑箱权重隐式记忆，还将高惊奇度经历（碰撞险情、护栏强介入、预测误差激增）
  抽象为可解释的【局部几何风险原型 (Risk Prototype)】，存储在轻量原型库中；
- 线上行驶时以 < 0.05 ms 检索当前路况与历史高危记忆的相似度，自动适度上调对应高危场景的
  安全边界裕度 risk_margin_scale ∈ [1.0, 1.30]（正常安全路况严格保持 1.0 零额外保守度！）。
"""

from dataclasses import dataclass
from typing import List
import numpy as np

from safeshield.core.types import AgentState, WorldSnapshot


@dataclass
class RiskPrototype:
    signature: np.ndarray     # 5 维归一化冲突几何原型: [dx/25, dy/5, dvx/12, avy/4, occ_flag]
    severity: float           # 历史惊奇度/风险严重度 (0 ~ 5)
    hits: int = 1


class EpisodicRiskMemory:
    """可解释、轻量化的本地场景风险记忆图谱（<0.05ms 在线检索）。"""

    def __init__(self, max_prototypes: int = 64, merge_radius: float = 0.42, max_margin_boost: float = 0.25):
        self.max_prototypes = max_prototypes
        self.merge_radius = merge_radius
        self.max_margin_boost = max_margin_boost
        self.prototypes: List[RiskPrototype] = []

    @staticmethod
    def encode_signature(snapshot: WorldSnapshot, agents: List[AgentState]) -> np.ndarray:
        ego = snapshot.ego
        has_occ = 1.0 if len(snapshot.occlusion_zones) > 0 else 0.0
        if not agents:
            return np.array([1.5, 1.0, 0.0, 0.0, has_occ], dtype=np.float64)
        # 选择最近且处于前方的核心威胁目标构造场景几何指纹
        nearest = min(
            agents,
            key=lambda a: float(np.hypot(a.x - ego.x, a.y - ego.y)) + (12.0 if a.x < ego.x - 2.0 else 0.0),
        )
        return np.array([
            np.clip((nearest.x - ego.x) / 25.0, -1.5, 2.0),
            np.clip((nearest.y - ego.y) / 5.0, -2.0, 2.0),
            np.clip((nearest.vx - ego.vx) / 12.0, -2.0, 2.0),
            np.clip(nearest.vy / 4.0, -2.0, 2.0),
            has_occ,
        ], dtype=np.float64)

    def record_experience(self, snapshot: WorldSnapshot, agents: List[AgentState], surprise: float, collided: bool):
        """仅沉淀真正极高惊奇度（碰撞或强介入险情）原型，防止普通路况引入多余保守度。"""
        sev = float(min(5.0, surprise + (3.0 if collided else 0.0)))
        if sev < 2.2:
            return
        sig = self.encode_signature(snapshot, agents)

        for proto in self.prototypes:
            if float(np.linalg.norm(proto.signature - sig)) < self.merge_radius:
                # 在线滑动合并同类高危记忆原型
                w = 1.0 / (proto.hits + 1.0)
                proto.signature = (1.0 - w) * proto.signature + w * sig
                proto.severity = 0.7 * proto.severity + 0.3 * sev
                proto.hits += 1
                return

        if len(self.prototypes) < self.max_prototypes:
            self.prototypes.append(RiskPrototype(signature=sig, severity=sev, hits=1))
        else:
            # 替换最不严重的旧记忆
            min_idx = int(np.argmin([p.severity for p in self.prototypes]))
            if sev > self.prototypes[min_idx].severity:
                self.prototypes[min_idx] = RiskPrototype(signature=sig, severity=sev, hits=1)

    def query_margin_scale(self, snapshot: WorldSnapshot, agents: List[AgentState]) -> float:
        """
        根据当前场景与历史高危原型的 RBF 相似度，返回自适应安全裕度系数 [1.0, 1.0 + max_margin_boost]。
        正常安全路况无近距相似原型时严格返回 1.0。
        """
        if not self.prototypes or not agents:
            return 1.0
        sig = self.encode_signature(snapshot, agents)
        best_activation = 0.0
        for proto in self.prototypes:
            d2 = float(np.sum((proto.signature - sig) ** 2))
            if d2 < 0.65:
                sim = float(np.exp(-d2 / 0.18))
                act = sim * min(1.0, proto.severity / 3.5)
                if act > best_activation:
                    best_activation = act
        return 1.0 + self.max_margin_boost * best_activation
