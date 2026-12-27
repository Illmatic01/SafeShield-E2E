"""
safeshield/evolution/cbf_grpo_trainer.py —— 引擎第二层（数学严格双频 Semi-MDP 版）：
2.5Hz 规划残差 GRPO 后训练 + 20Hz 实时安全护栏 + 显式情景风险记忆图谱

【严格数学与评测一致性保证】：
1. 严格无偏 GRPO 似然比：上层残差规划头按 2.5Hz（每 8 拍 = 0.40s）独立采样高斯动作，
   下层安全护栏按 20Hz（0.05s）实时兜底；GRPO 仅在独立 2.5Hz 决策点计算 clipped ratio。
2. 100% 感知输入对等：所有对比方法（含 Rule-AEB、Vanilla CBF、Pure GRPO、SafeShield）
   共享完全一致的融合目标集合（merged + virtuals）。
3. 严格拆解耗时：Shield_P99 仅计入融合 + 护栏 QP；Total_P99 计入全链路（融合 + 底座 + PyTorch + 记忆 + 护栏），
   且在聚合层采用全量步级池化 P99。
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import copy
import time
import numpy as np
import torch
import torch.nn as nn

from safeshield.core.worldline_predictor import WorldlinePredictor
from safeshield.metrics.epdms import EpisodeMetrics, aggregate_metrics, compute_epdms
from safeshield.shield.robust_cbf import RobustCBFShield
from safeshield.sim.e2e_base_planner import MultiModalE2EPlanner
from safeshield.sim.scenarios import MultiScenarioEnv, SCENARIO_NAMES, StressProfile
from safeshield.evolution.residual_policy import (
    SafetyAwareResidualPolicy,
    extract_ego_agent_tensors,
)
from safeshield.evolution.surprise_memory import SurpriseMemoryBuffer
from safeshield.evolution.risk_memory import EpisodicRiskMemory


@dataclass
class GRPOConfig:
    epochs: int = 24
    scenarios_per_epoch: int = 5
    group_size: int = 6
    decision_interval: int = 8         # 2.5 Hz 独立规划决策步长 (8 × 50ms = 0.40s，对齐 NAVSIM 2Hz 规划节奏，GRPO 似然比 100% 精确！)
    ppo_updates: int = 6
    clip_eps: float = 0.22
    kl_beta: float = 0.0015
    lr: float = 6.0e-3
    smooth_alpha: float = 0.45
    target_interv_rate: float = 12.0
    lambda_init: float = 1.2
    lambda_lr: float = 0.06
    seed: int = 42


def run_closed_loop_episode(
    env: MultiScenarioEnv,
    scenario: str,
    seed: int,
    base_planner: MultiModalE2EPlanner,
    shield=None,
    residual_policy: Optional[SafetyAwareResidualPolicy] = None,
    risk_memory: Optional[EpisodicRiskMemory] = None,
    shared_predictor: Optional[WorldlinePredictor] = None,
    use_shared_v2x_fusion: bool = True,
    deterministic: bool = True,
    decision_interval: int = 4,
    smooth_alpha: float = 0.45,
    lambda_safe: float = 1.2,
    record_transitions: bool = False,
    update_risk_memory: bool = False,
) -> Tuple[EpisodeMetrics, float, float, List[Dict], Dict[str, np.ndarray]]:
    """
    运行单个完整双频闭环场景（5Hz 规划/残差决策 + 20Hz 安全护栏），
    所有方法可公平共享同一套 WorldlinePredictor 融合感知，并诚实记录端到端全链路耗时。
    """
    predictor = shared_predictor
    if isinstance(shield, RobustCBFShield):
        shield.reset()
        predictor = shield.predictor
    elif shield is not None and hasattr(shield, "reset"):
        shield.reset()
    if predictor is None:
        predictor = WorldlinePredictor()
    predictor.reset()

    snap = env.reset(scenario=scenario, seed=seed)
    prev_res = np.zeros(2, dtype=np.float64)
    held_raw_res = np.zeros(2, dtype=np.float64)

    ego_traj = [env.ego.copy()]
    acc_hist = []
    jerk_hist = []
    interv_norms = []
    shield_ms_list = []
    total_ms_list = []
    triggered_steps = 0
    min_true_ttc = 10.0
    total_reward = 0.0
    max_surprise = 0.0
    transitions: List[Dict] = []
    step_i = 0

    while True:
        t_step_start = time.perf_counter()

        # 1. 感知平滑与 V2X/盲区融合（严格独立计时 fusion_ms）
        t_fuse0 = time.perf_counter()
        if use_shared_v2x_fusion:
            merged, virtuals, pred_err = predictor.fuse_and_compensate(snap)
            all_agents = merged + virtuals
            est_ttc = predictor.compute_min_ttc(snap, merged)
        else:
            merged = snap.agents
            all_agents = snap.agents
            pred_err = 0.0
            est_ttc = 10.0
        fusion_ms = (time.perf_counter() - t_fuse0) * 1000.0

        # 2. 上游端到端底座规划器推理
        u_base = base_planner.predict_nominal(snap)

        # 3. Layer 2：2.5 Hz 独立高斯决策（每 decision_interval 步采样一次，严格保证 GRPO 似然比无偏）
        if residual_policy is not None:
            if step_i % decision_interval == 0:
                _, raw_sample, log_prob = residual_policy.act_numpy(
                    snap, all_agents, u_base, prev_res,
                    deterministic=deterministic, smooth_alpha=1.0, macro_eps=None,
                )
                held_raw_res = raw_sample
                if record_transitions:
                    ef, af, am = extract_ego_agent_tensors(snap, all_agents, u_base)
                    transitions.append({
                        "ef": ef.squeeze(0),
                        "af": af.squeeze(0),
                        "am": am.squeeze(0),
                        "act": torch.from_numpy(raw_sample.astype(np.float32)),
                        "old_lp": float(log_prob),
                    })
            prev_res = (1.0 - smooth_alpha) * prev_res + smooth_alpha * held_raw_res
            u_nom = u_base + prev_res
        else:
            u_nom = u_base

        # 4. 慢系统显式情景风险记忆检索（<0.05ms 动态调节安全裕度）
        margin_scale = 1.0
        if risk_memory is not None:
            margin_scale = risk_memory.query_margin_scale(snap, all_agents)

        # 5. Layer 1：20 Hz 实时安全护栏滤波（严格孤立计时：Shield_ms = fusion_ms + shield_qp_ms，绝不混入 Planner/PyTorch！）
        if shield is not None:
            t_sh0 = time.perf_counter()
            if isinstance(shield, RobustCBFShield):
                rep = shield.filter_with_agents(
                    ego=snap.ego,
                    agents=all_agents,
                    road=snap.road,
                    u_nom=u_nom,
                    delay_sec=snap.delay_sec,
                    min_ttc=est_ttc,
                    pred_error=pred_err,
                    risk_margin_scale=margin_scale,
                )
            else:
                # 100% 感知对等：Rule-AEB 与 Vanilla CBF 同样接收完全一致的 all_agents (merged + virtuals)！
                fair_snap = copy.copy(snap)
                fair_snap.agents = all_agents
                rep = shield.filter(fair_snap, u_nom)
            shield_only_ms = fusion_ms + (time.perf_counter() - t_sh0) * 1000.0
            u_cmd = rep.u_safe
            h_val = rep.min_barrier_h
            interv = rep.intervention_norm
            if rep.triggered:
                triggered_steps += 1
            shield_ms_list.append(shield_only_ms)
            step_surprise = rep.worldline_surprise
        else:
            u_cmd = u_nom
            h_val = 1.0
            interv = 0.0
            shield_ms_list.append(0.0)
            step_surprise = 1.0 if est_ttc < 1.2 else pred_err

        total_ms = (time.perf_counter() - t_step_start) * 1000.0
        total_ms_list.append(total_ms)
        max_surprise = max(max_surprise, step_surprise)

        # 6. 物理环境前向步进
        snap_next, done, info = env.step(u_cmd)
        ego_traj.append(info["ego_true"].copy())
        acc_hist.append(info["u_applied"].copy())
        jerk_hist.append(info["jerk"])
        interv_norms.append(interv)
        min_true_ttc = min(min_true_ttc, info["true_ttc"])

        if update_risk_memory and risk_memory is not None and (step_surprise > 1.2 or info["collided"]):
            risk_memory.record_experience(snap, all_agents, step_surprise, info["collided"])

        snap = snap_next
        step_i += 1

        # 7. 物理引导闭环奖励（对齐 NAVSIM EPDMS）
        v_ego = float(info["ego_true"][2])
        y_ego = float(info["ego_true"][1])
        r_prog = 0.16 * min(v_ego, env.ref_speed) / max(env.ref_speed, 1.0) * 10.0
        r_lane = -0.05 * ((y_ego - env.road.target_y) ** 2)
        r_jerk = -0.055 * min(info["jerk"], 35.0)
        r_ttc = -1.6 * max(0.0, 1.0 - info["true_ttc"]) ** 2
        if shield is not None:
            r_safety = -lambda_safe * (
                1.35 * (interv ** 2)
                + 0.45 * (1.0 if interv > 0.08 else 0.0)
                + 0.90 * (max(0.0, 0.45 - h_val) ** 2)
            )
        else:
            r_safety = 0.0

        step_r = r_prog + r_lane + r_jerk + r_ttc + r_safety
        if info["collided"]:
            step_r -= 160.0 * lambda_safe
        if info["offroad"]:
            step_r -= 110.0 * lambda_safe
        total_reward += step_r

        if done:
            break

    ego_arr = np.asarray(ego_traj, dtype=np.float64)
    acc_arr = np.asarray(acc_hist, dtype=np.float64)
    jerk_arr = np.asarray(jerk_hist, dtype=np.float64)
    progress_m = float(ego_arr[-1, 0] - ego_arr[0, 0])
    ref_progress_m = env.ref_speed * env.max_steps * env.dt * 0.72

    metrics = compute_epdms(
        scenario=scenario,
        seed=seed,
        collided=env.collided,
        offroad=env.offroad,
        min_ttc=min_true_ttc,
        acc_history=acc_arr,
        jerk_history=jerk_arr,
        ego_progress_m=progress_m,
        ref_progress_m=ref_progress_m,
        mean_speed=float(np.mean(ego_arr[:, 2])),
        triggered_steps=triggered_steps,
        intervention_norms=interv_norms,
        shield_ms_list=shield_ms_list,
        total_ms_list=total_ms_list,
    )
    return metrics, float(total_reward), float(max_surprise), transitions, {"ego": ego_arr, "acc": acc_arr}


class CBFGRPOTrainer:
    """严格 5Hz Semi-MDP GRPO 训练器（支持公平对比 Pure GRPO / Uniform Replay / Surprise+RiskMemory）。"""

    def __init__(
        self,
        base_planner: MultiModalE2EPlanner,
        shield: Optional[RobustCBFShield],
        config: Optional[GRPOConfig] = None,
        use_surprise_priority: bool = True,
        use_risk_memory: bool = True,
        stress: Optional[StressProfile] = None,
    ):
        self.base_planner = base_planner
        self.shield = shield
        self.cfg = config or GRPOConfig()
        self.use_surprise_priority = use_surprise_priority
        self.stress = stress or StressProfile.robust()

        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        self.policy = SafetyAwareResidualPolicy()
        self.ref_policy = copy.deepcopy(self.policy)
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)

        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=self.cfg.lr, weight_decay=1e-4)
        self.memory = SurpriseMemoryBuffer(
            alpha=0.40 if use_surprise_priority else 0.0,
            uniform_mix=0.45 if use_surprise_priority else 1.0,
            seed=self.cfg.seed,
        )
        self.memory.seed_pool(SCENARIO_NAMES, seeds_per_scenario=10, base_seed=100)
        self.risk_memory = EpisodicRiskMemory(max_margin_boost=0.10) if use_risk_memory else None
        self.lambda_safe = self.cfg.lambda_init

    def evaluate_validation(self, val_cases: List[Tuple[str, int]]) -> Dict[str, float]:
        env = MultiScenarioEnv(stress=self.stress)
        items = []
        for sc, sd in val_cases:
            m, _, _, _, _ = run_closed_loop_episode(
                env, sc, sd, self.base_planner,
                shield=self.shield,
                residual_policy=self.policy,
                risk_memory=self.risk_memory,
                use_shared_v2x_fusion=True,
                deterministic=True,
                decision_interval=self.cfg.decision_interval,
                smooth_alpha=self.cfg.smooth_alpha,
                lambda_safe=self.lambda_safe,
            )
            items.append(m)
        return aggregate_metrics(items)

    def train(self, verbose: bool = True) -> Tuple[SafetyAwareResidualPolicy, Optional[EpisodicRiskMemory], Dict[str, List[float]]]:
        env = MultiScenarioEnv(stress=self.stress)
        val_cases = [(sc, 900 + i * 10 + k) for i, sc in enumerate(SCENARIO_NAMES) for k in range(3)]

        history: Dict[str, List[float]] = {
            "epoch": [], "EPDMS": [], "Collision(%)": [], "Interv(%)": [], "Comfort": [], "lambda": []
        }

        val0 = self.evaluate_validation(val_cases)
        best_score = val0["EPDMS"] - 0.15 * val0["Interv(%)"]
        best_state = copy.deepcopy(self.policy.state_dict())
        history["epoch"].append(0)
        history["EPDMS"].append(val0["EPDMS"])
        history["Collision(%)"].append(val0["Collision(%)"])
        history["Interv(%)"].append(val0["Interv(%)"])
        history["Comfort"].append(val0["Comfort"])
        history["lambda"].append(self.lambda_safe)

        if verbose:
            print(f"  [Epoch 00] Val EPDMS={val0['EPDMS']:.2f} | Coll={val0['Collision(%)']:.1f}% | "
                  f"Interv={val0['Interv(%)']:.1f}% | Comfort={val0['Comfort']:.1f}")

        for ep in range(1, self.cfg.epochs + 1):
            batch_cases = self.memory.sample_batch(self.cfg.scenarios_per_epoch)
            all_ef, all_af, all_am, all_act, all_old_lp, all_adv = [], [], [], [], [], []
            epoch_colls, epoch_intervs = [], []

            for sc, sd in batch_cases:
                group_rewards, group_trans, group_surprises, group_intervs, group_colls = [], [], [], [], []

                for _ in range(self.cfg.group_size):
                    # 训练期保持 CBF 环境平稳（不在线改变 margin_scale，消除非平稳漂移），
                    # 仅在盘后把真正高危残余错题沉淀进显式情景风险记忆图谱！
                    m, rew, surp, trans, _ = run_closed_loop_episode(
                        env, sc, sd, self.base_planner,
                        shield=self.shield,
                        residual_policy=self.policy,
                        risk_memory=None,
                        use_shared_v2x_fusion=True,
                        deterministic=False,
                        decision_interval=self.cfg.decision_interval,
                        smooth_alpha=self.cfg.smooth_alpha,
                        lambda_safe=self.lambda_safe,
                        record_transitions=True,
                        update_risk_memory=False,
                    )
                    group_rewards.append(rew)
                    group_trans.append(trans)
                    group_surprises.append(surp)
                    group_intervs.append(m.intervention_rate)
                    group_colls.append(1.0 if m.collided else 0.0)

                self.memory.update(
                    sc, sd,
                    surprise_score=float(np.mean(group_surprises)),
                    intervention_rate=float(np.mean(group_intervs)),
                    collided=bool(np.mean(group_colls) > 0.0),
                )
                epoch_colls.extend(group_colls)
                epoch_intervs.extend(group_intervs)

                r_arr = np.asarray(group_rewards, dtype=np.float64)
                r_std = float(np.std(r_arr))
                if r_std < 1e-5:
                    continue
                adv_arr = (r_arr - float(np.mean(r_arr))) / (r_std + 1e-6)

                for g_idx, trans_list in enumerate(group_trans):
                    a_val = float(adv_arr[g_idx])
                    for tr in trans_list:
                        all_ef.append(tr["ef"])
                        all_af.append(tr["af"])
                        all_am.append(tr["am"])
                        all_act.append(tr["act"])
                        all_old_lp.append(tr["old_lp"])
                        all_adv.append(a_val)

            if len(all_ef) == 0:
                continue

            ef_t = torch.stack(all_ef)
            af_t = torch.stack(all_af)
            am_t = torch.stack(all_am)
            act_t = torch.stack(all_act)
            old_lp_t = torch.tensor(all_old_lp, dtype=torch.float32)
            adv_t = torch.tensor(all_adv, dtype=torch.float32)

            # 严格 5Hz 独立决策点的 Clipped GRPO 更新
            for _ in range(self.cfg.ppo_updates):
                mean_new, std_new = self.policy(ef_t, af_t, am_t)
                dist_new = torch.distributions.Normal(mean_new, std_new)
                new_lp = dist_new.log_prob(act_t).sum(dim=-1)

                ratio = torch.exp(torch.clamp(new_lp - old_lp_t, -5.0, 5.0))
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * adv_t
                pg_loss = -torch.min(surr1, surr2).mean()

                with torch.no_grad():
                    mean_ref, std_ref = self.ref_policy(ef_t, af_t, am_t)
                    dist_ref = torch.distributions.Normal(mean_ref, std_ref)
                kl = torch.distributions.kl_divergence(dist_new, dist_ref).sum(dim=-1).mean()

                loss = pg_loss + self.cfg.kl_beta * kl
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                self.optimizer.step()

            mean_coll = float(np.mean(epoch_colls))
            mean_interv = float(np.mean(epoch_intervs))
            safety_excess = 4.0 * mean_coll + (mean_interv - self.cfg.target_interv_rate) / 40.0
            self.lambda_safe = float(np.clip(self.lambda_safe + self.cfg.lambda_lr * safety_excess, 0.5, 3.5))

            if ep % 3 == 0 or ep == self.cfg.epochs:
                val_m = self.evaluate_validation(val_cases)
                composite = val_m["EPDMS"] - 0.15 * val_m["Interv(%)"]
                if composite > best_score:
                    best_score = composite
                    best_state = copy.deepcopy(self.policy.state_dict())

                history["epoch"].append(ep)
                history["EPDMS"].append(val_m["EPDMS"])
                history["Collision(%)"].append(val_m["Collision(%)"])
                history["Interv(%)"].append(val_m["Interv(%)"])
                history["Comfort"].append(val_m["Comfort"])
                history["lambda"].append(self.lambda_safe)
                if verbose:
                    n_proto = len(self.risk_memory.prototypes) if self.risk_memory else 0
                    print(f"  [Epoch {ep:02d}] Val EPDMS={val_m['EPDMS']:.2f} | Coll={val_m['Collision(%)']:.1f}% | "
                          f"Interv={val_m['Interv(%)']:.1f}% | Comfort={val_m['Comfort']:.1f} | "
                          f"lam={self.lambda_safe:.2f} | mem={n_proto}")

        self.policy.load_state_dict(best_state)
        # 训练收敛后，在盘后用最优策略做一次高危场景回放，只将真正残余的高惊奇度原型固化进显式风险记忆图谱
        if self.risk_memory is not None:
            for sc, sd in val_cases:
                run_closed_loop_episode(
                    env, sc, sd, self.base_planner,
                    shield=self.shield,
                    residual_policy=self.policy,
                    risk_memory=self.risk_memory,
                    use_shared_v2x_fusion=True,
                    deterministic=True,
                    decision_interval=self.cfg.decision_interval,
                    smooth_alpha=self.cfg.smooth_alpha,
                    lambda_safe=self.lambda_safe,
                    update_risk_memory=True,
                )
        return self.policy, self.risk_memory, history
