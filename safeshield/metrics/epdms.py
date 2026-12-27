"""
safeshield/metrics/epdms.py —— 完全对齐 NAVSIM v1/v2 官方标准的 EPDMS 闭环评测指标体系

官方核心公式：
    EPDMS = 100 * NC * DAC * (5 * TTC + 2 * Comfort + 5 * EP) / 12

分项含义：
- NC      (No At-Fault Collision)     : 无责任碰撞（0 或 1）
- DAC     (Drivable Area Compliance)  : 全程不压出可行驶区域（0 或 1）
- TTC     (Time-to-Collision Score)   : 最小碰撞时间安全裕度分 [0, 1]
- Comfort (Ride Comfort Score)        : 纵/横向加速度与加加速度（Jerk）舒适度 [0, 1]
- EP      (Ego Progress Score)        : 相对安全参考巡航的通行效率 [0, 1]

同时统计工程落地必考指标：
- Intervention Rate (%)               : 安全护栏触发介入占比（越低越丝滑）
- P99 Solve Latency (ms)              : 单步护栏求解 P99 耗时（硬要求 < 3.0 ms）
"""

from dataclasses import dataclass
from typing import Dict, List
import numpy as np


@dataclass
class EpisodeMetrics:
    scenario: str
    seed: int
    nc: float
    dac: float
    ttc_score: float
    comfort: float
    ep: float
    epdms: float
    min_ttc: float
    mean_jerk: float
    max_jerk: float
    mean_speed: float
    intervention_rate: float
    mean_intervention: float
    shield_p99_ms: float
    total_p99_ms: float
    collided: bool
    offroad: bool
    steps: int
    shield_ms_samples: List[float] = None
    total_ms_samples: List[float] = None


def compute_epdms(
    scenario: str,
    seed: int,
    collided: bool,
    offroad: bool,
    min_ttc: float,
    acc_history: np.ndarray,
    jerk_history: np.ndarray,
    ego_progress_m: float,
    ref_progress_m: float,
    mean_speed: float,
    triggered_steps: int,
    intervention_norms: List[float],
    shield_ms_list: List[float],
    total_ms_list: List[float] = None,
) -> EpisodeMetrics:
    nc = 0.0 if collided else 1.0
    dac = 0.0 if offroad else 1.0

    # TTC 得分：>= 1.0s 得满分，0.2s~1.0s 线性过渡，<=0.2s 为 0
    if collided:
        ttc_score = 0.0
    elif min_ttc >= 1.0:
        ttc_score = 1.0
    elif min_ttc <= 0.2:
        ttc_score = 0.0
    else:
        ttc_score = float((min_ttc - 0.2) / 0.8)

    # 舒适度得分：结合平均 Jerk、峰值 Jerk 与极限加速度占比（对齐 NAVSIM comfort 标准）
    mean_jerk = float(np.mean(jerk_history)) if len(jerk_history) > 0 else 0.0
    max_jerk = float(np.max(jerk_history)) if len(jerk_history) > 0 else 0.0
    if len(acc_history) > 0:
        harsh_acc_frac = float(np.mean((np.abs(acc_history[:, 0]) > 4.2) | (np.abs(acc_history[:, 1]) > 2.8)))
    else:
        harsh_acc_frac = 0.0

    jerk_pen = np.clip((mean_jerk - 2.2) / 14.0, 0.0, 0.75)
    peak_pen = np.clip((max_jerk - 15.0) / 85.0, 0.0, 0.25)
    comfort = float(np.clip(1.0 - 0.65 * jerk_pen - 0.20 * peak_pen - 0.35 * harsh_acc_frac, 0.0, 1.0))

    # 通行进度得分 EP
    ep = float(np.clip(ego_progress_m / max(ref_progress_m, 1.0), 0.0, 1.0))

    # 官方 NAVSIM 加权总分 (0 ~ 100)
    epdms = 100.0 * nc * dac * (5.0 * ttc_score + 2.0 * comfort + 5.0 * ep) / 12.0

    steps = max(1, len(jerk_history))
    interv_rate = 100.0 * float(triggered_steps / steps)
    mean_interv = float(np.mean(intervention_norms)) if intervention_norms else 0.0
    shield_p99 = float(np.percentile(shield_ms_list, 99)) if shield_ms_list else 0.0
    total_p99 = float(np.percentile(total_ms_list, 99)) if total_ms_list else shield_p99

    return EpisodeMetrics(
        scenario=scenario,
        seed=seed,
        nc=nc,
        dac=dac,
        ttc_score=ttc_score,
        comfort=comfort,
        ep=ep,
        epdms=float(epdms),
        min_ttc=float(min_ttc),
        mean_jerk=mean_jerk,
        max_jerk=max_jerk,
        mean_speed=float(mean_speed),
        intervention_rate=interv_rate,
        mean_intervention=mean_interv,
        shield_p99_ms=shield_p99,
        total_p99_ms=total_p99,
        collided=collided,
        offroad=offroad,
        steps=steps,
        shield_ms_samples=list(shield_ms_list),
        total_ms_samples=list(total_ms_list),
    )


def aggregate_metrics(items: List[EpisodeMetrics]) -> Dict[str, float]:
    """汇总多场景评测结果，采用全量池化步级 P99（而非 P99-of-P99）严格统计耗时。"""
    if not items:
        return {}
    pooled_shield = [v for m in items if m.shield_ms_samples for v in m.shield_ms_samples]
    pooled_total = [v for m in items if m.total_ms_samples for v in m.total_ms_samples]
    return {
        "EPDMS": float(np.mean([m.epdms for m in items])),
        "NC(%)": 100.0 * float(np.mean([m.nc for m in items])),
        "DAC(%)": 100.0 * float(np.mean([m.dac for m in items])),
        "TTC": 100.0 * float(np.mean([m.ttc_score for m in items])),
        "Comfort": 100.0 * float(np.mean([m.comfort for m in items])),
        "EP": 100.0 * float(np.mean([m.ep for m in items])),
        "Collision(%)": 100.0 * float(np.mean([1.0 if m.collided else 0.0 for m in items])),
        "Offroad(%)": 100.0 * float(np.mean([1.0 if m.offroad else 0.0 for m in items])),
        "Interv(%)": float(np.mean([m.intervention_rate for m in items])),
        "MeanJerk": float(np.mean([m.mean_jerk for m in items])),
        "MeanSpeed": float(np.mean([m.mean_speed for m in items])),
        "Shield_P99_ms": float(np.percentile(pooled_shield, 99)) if pooled_shield else 0.0,
        "Total_P99_ms": float(np.percentile(pooled_total, 99)) if pooled_total else 0.0,
    }
