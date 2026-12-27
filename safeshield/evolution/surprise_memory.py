"""
safeshield/evolution/surprise_memory.py —— 慢系统“错题本”：预测误差与护栏介入优先记忆库

对应《西部世界》“被经历塑造 / 夜间复盘”核心机制：
- 传统端到端 RL 后训练在海量普通路况上均匀采样，90% 算力浪费在无聊直路；
- 本模块自动记录每段真实经历的【世界线惊奇度 (Surprise Score)】（由护栏介入强度、
  最小 CBF 安全裕度、感知预测误差与碰撞险情共同决定），并在盘后复盘训练时按惊奇度优先回放，
  同时保留 25% 均匀回放比例防止灾难性遗忘！
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class SurpriseCase:
    scenario: str
    seed: int
    surprise_score: float
    intervention_rate: float
    collided: bool
    visit_count: int = 1


class SurpriseMemoryBuffer:
    """按世界线惊奇度优先采样的闭环复盘错题本。"""

    def __init__(self, alpha: float = 0.70, uniform_mix: float = 0.25, seed: int = 42):
        self.alpha = alpha
        self.uniform_mix = uniform_mix
        self.rng = np.random.default_rng(seed)
        self._cases: Dict[Tuple[str, int], SurpriseCase] = {}

    def seed_pool(self, scenarios: List[str], seeds_per_scenario: int = 12, base_seed: int = 100):
        """初始化候选场景池，初始惊奇度均为 1.0。"""
        for s_idx, sc in enumerate(scenarios):
            for k in range(seeds_per_scenario):
                sd = base_seed + s_idx * 100 + k
                self._cases[(sc, sd)] = SurpriseCase(
                    scenario=sc,
                    seed=sd,
                    surprise_score=1.0,
                    intervention_rate=0.0,
                    collided=False,
                    visit_count=0,
                )

    def update(self, scenario: str, seed: int, surprise_score: float,
               intervention_rate: float, collided: bool):
        """用最新闭环复盘结果更新该场景的错题优先级（指数滑动平滑）。"""
        key = (scenario, seed)
        # 碰撞或高护栏介入的场景自动获得极高复盘权重
        priority = float(max(0.15, surprise_score + (6.0 if collided else 0.0) + 0.05 * intervention_rate))
        if key in self._cases:
            c = self._cases[key]
            c.surprise_score = 0.4 * c.surprise_score + 0.6 * priority
            c.intervention_rate = intervention_rate
            c.collided = collided
            c.visit_count += 1
        else:
            self._cases[key] = SurpriseCase(
                scenario=scenario,
                seed=seed,
                surprise_score=priority,
                intervention_rate=intervention_rate,
                collided=collided,
                visit_count=1,
            )

    def sample_batch(self, batch_size: int) -> List[Tuple[str, int]]:
        """混合【惊奇度优先采样 (75%) + 均匀防遗忘采样 (25%)】抽取本轮复盘错题。"""
        keys = list(self._cases.keys())
        n = len(keys)
        if n == 0:
            return []

        scores = np.array([self._cases[k].surprise_score for k in keys], dtype=np.float64)
        p_prio = np.power(np.maximum(scores, 1e-4), self.alpha)
        p_prio /= np.sum(p_prio)
        p_unif = np.full(n, 1.0 / n, dtype=np.float64)
        probs = (1.0 - self.uniform_mix) * p_prio + self.uniform_mix * p_unif
        probs /= np.sum(probs)

        idxs = self.rng.choice(n, size=min(batch_size, n), replace=False, p=probs)
        return [keys[int(i)] for i in idxs]

    def top_hard_cases(self, k: int = 5) -> List[SurpriseCase]:
        return sorted(self._cases.values(), key=lambda c: c.surprise_score, reverse=True)[:k]

    def __len__(self) -> int:
        return len(self._cases)
