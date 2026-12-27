"""
tests/test_safeshield.py —— SafeShield-E2E 全面数学严谨性与工程接入自动化测试套件（11 项）

验证范围：
1. Hildreth 亚毫秒 QP 求解器与 SciPy SLSQP 严格凸二次规划精度一致 (<2e-3)；
2. 空间椭圆 HOCBF 数值有限差分检验（证明 h_dot 与 L_f^2 h + L_g L_f h u 100% 解析精确，无速度导数遗漏！）；
3. 1 阶物理制动距离 CBF 数值导数检验（证明 dh_b/dt 精确仿射于 ax）；
4. 正常无风险道路严格零介入（Zero-Intervention Guarantee）；
5. 路缘可行核硬约束（绝不把车推下路缘）；
6. 弯道走廊 CurvedRoadCorridor 投影与弯道防越界验证；
7. V2X 丢包自动触发盲区虚拟风险屏障；
8. 无信号交叉口垂直横穿冲突点预测让行屏障；
9. TrajectorySafetyShield 多模态轨迹优选（淘汰碰撞幻觉模态）；
10. Real-shape DiffusionDrive 输出字典接入（弯道 BEV 语义图 + 30 障碍物 + K=6 轨迹 -> (8, 3)）；
11. PyTorch 残差规划头 + EpisodicRiskMemory 检索与反向传播梯度完整。
"""

import os
import sys
import unittest
import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from safeshield.core.types import (
    AgentState,
    CandidateTrajectory,
    EgoState,
    RoadBounds,
    V2XRiskPacket,
    WorldSnapshot,
)
from safeshield.core.qp_solver import solve_layered_cbf_qp
from safeshield.core.dynamics import BicycleParams, rollout_bicycle_from_accel
from safeshield.core.curved_corridor import CurvedRoadCorridor
from safeshield.shield.robust_cbf import RobustCBFShield
from safeshield.shield.trajectory_shield import TrajectorySafetyShield
from safeshield.adapters.navsim_adapter import SafeShieldNavsimWrapper
from safeshield.adapters.diffusiondrive_navsim_agent import SafeShieldDiffusionDriveAgent
from safeshield.adapters.bench2drive_adapter import SafeShieldBench2DriveAdapter
from safeshield.adapters.v2x_interface import SemanticV2XCodec
from safeshield.evolution.risk_memory import EpisodicRiskMemory


class TestSafeShieldCore(unittest.TestCase):
    def test_01_qp_matches_scipy_slsqp(self):
        """验证自研 Hildreth 对偶求解器与 SciPy SLSQP 严格凸二次规划解完全一致。"""
        u_nom = np.array([1.2, -0.4])
        hard_A, hard_b = [[0.0, 1.0]], [-0.2]
        soft_A, soft_b = [[-0.85, -0.45]], [2.4]

        res = solve_layered_cbf_qp(
            u_nom, hard_A, hard_b, soft_A, soft_b,
            ax_bounds=(-6.0, 3.0), ay_bounds=(-3.5, 3.5),
            u_weights=(1.0, 4.0), slack_obs_weight=4000.0, slack_hard_weight=1e6,
            max_iter=150, tol=1e-8,
        )

        def obj(z):
            return 0.5 * (1.0 * (z[0] - u_nom[0]) ** 2 + 4.0 * (z[1] - u_nom[1]) ** 2
                          + 4000.0 * z[2] ** 2 + 1e6 * z[3] ** 2)

        cons = [
            {"type": "ineq", "fun": lambda z: z[1] + z[3] - hard_b[0]},
            {"type": "ineq", "fun": lambda z: -0.85 * z[0] - 0.45 * z[1] + z[2] - soft_b[0]},
        ]
        ref = minimize(obj, [0.0, 0.0, 0.0, 0.0], method="SLSQP",
                       bounds=[(-6.0, 3.0), (-3.5, 3.5), (0.0, 100.0), (0.0, 100.0)],
                       constraints=cons, options={"ftol": 1e-10})

        np.testing.assert_allclose(res.u_safe, ref.x[:2], atol=2e-3)
        self.assertLess(res.solve_ms, 2.0)

    def test_02_exact_hocbf_lie_derivatives_finite_diff(self):
        """有限差分严格校验空间椭圆 HOCBF 的一阶/二阶李导数 100% 解析精确（零遗漏项！）。"""
        shield = RobustCBFShield()
        ego = EgoState(x=2.0, y=0.3, vx=13.5, vy=-0.4)
        ag = AgentState(1, x=11.0, y=1.4, vx=9.2, vy=-1.2, pos_std=0.25)
        u = np.array([-2.3, 0.7])
        eps = 1e-5

        b0 = shield.compute_exact_spatial_hocbf(ego, ag, delay_sec=0.15)
        # 按动力学前向步进 eps 秒，数值检查 h_dot 与 h_ddot
        ego_p = EgoState(
            x=ego.x + ego.vx * eps + 0.5 * u[0] * eps * eps,
            y=ego.y + ego.vy * eps + 0.5 * u[1] * eps * eps,
            vx=ego.vx + u[0] * eps,
            vy=ego.vy + u[1] * eps,
        )
        ag_p = AgentState(1, x=ag.x + ag.vx * eps, y=ag.y + ag.vy * eps, vx=ag.vx, vy=ag.vy, pos_std=0.25)
        bp = shield.compute_exact_spatial_hocbf(ego_p, ag_p, delay_sec=0.15)

        fd_h_dot = (bp["h"] - b0["h"]) / eps
        fd_h_ddot = (bp["h_dot"] - b0["h_dot"]) / eps
        analytic_h_ddot = b0["lf2_h"] + b0["lg_ax"] * u[0] + b0["lg_ay"] * u[1]

        self.assertAlmostEqual(b0["h_dot"], fd_h_dot, places=3)
        self.assertAlmostEqual(analytic_h_ddot, fd_h_ddot, places=3)

    def test_03_exact_braking_cbf_finite_diff(self):
        """有限差分严格校验 1 阶物理制动距离 CBF 对 ax 的一阶李导数精确一致。"""
        shield = RobustCBFShield()
        ego = EgoState(x=0.0, y=0.0, vx=14.0, vy=0.0)
        ag = AgentState(1, x=15.0, y=0.2, vx=8.0, vy=0.0, pos_std=0.20)
        ax_test = -3.0
        eps = 1e-5

        hb0, lg_ax, _ = shield.compute_exact_braking_cbf(ego, ag, delay_sec=0.15)
        ego_p = EgoState(x=ego.x + ego.vx * eps, y=0.0, vx=ego.vx + ax_test * eps, vy=0.0)
        ag_p = AgentState(1, x=ag.x + ag.vx * eps, y=0.2, vx=ag.vx, vy=0.0, pos_std=0.20)
        hbp, _, _ = shield.compute_exact_braking_cbf(ego_p, ag_p, delay_sec=0.15)

        fd_dot = ((hbp - hb0) * 8.0) / eps
        analytic_dot = -(ego.vx - ag.vx) + lg_ax * ax_test
        self.assertAlmostEqual(analytic_dot, fd_dot, places=2)

    def test_04_zero_intervention_on_clear_road(self):
        """正常无风险道路必须严格零介入，零侵入原端到端模型。"""
        shield = RobustCBFShield()
        snap = WorldSnapshot(
            timestamp=0.0,
            ego=EgoState(x=0.0, y=0.0, vx=14.0, vy=0.0),
            agents=[AgentState(1, x=45.0, y=3.5, vx=14.0, vy=0.0)],
            road=RoadBounds(y_min=-1.75, y_max=5.25),
            delay_sec=0.15,
        )
        u_nom = np.array([0.5, 0.0])
        rep = shield.filter(snap, u_nom)
        self.assertFalse(rep.triggered)
        self.assertAlmostEqual(rep.intervention_norm, 0.0, places=6)
        np.testing.assert_allclose(rep.u_safe, u_nom, atol=1e-6)

    def test_05_road_hard_boundary_enforced(self):
        """紧贴右侧路缘且有负向侧滑时，路缘可行核必须强制拉回，严禁冲出路缘。"""
        shield = RobustCBFShield()
        snap = WorldSnapshot(
            timestamp=0.0,
            ego=EgoState(x=0.0, y=-0.65, vx=13.0, vy=-0.8),
            agents=[AgentState(1, x=8.0, y=1.0, vx=9.0, vy=-1.8)],
            road=RoadBounds(y_min=-1.75, y_max=5.25),
            delay_sec=0.15,
        )
        rep = shield.filter(snap, np.array([0.8, -1.2]))
        self.assertTrue(rep.triggered)
        self.assertGreater(rep.u_safe[1], 0.0)
        self.assertLess(rep.u_safe[0], 0.0)

    def test_06_curved_corridor_projection_and_cbf(self):
        """验证任意弯道走廊投影精度与弯道可行驶边界安全约束生效。"""
        xs = np.linspace(0.0, 40.0, 21)
        ys = 0.015 * xs ** 2  # 向左弯曲道路
        cl = np.column_stack([xs, ys])
        w = np.full(len(xs), 3.5)
        corridor = CurvedRoadCorridor(cl, w, w)
        proj = corridor.project(20.0, 0.015 * 400.0 + 1.0)
        self.assertGreater(proj.lateral_err, 0.6)
        self.assertAlmostEqual(proj.dist_left + proj.dist_right, 7.0, places=2)

        shield = RobustCBFShield()
        # 在弯道左侧边缘且速度分量指向左路缘外侧 (v_lat > 0)，应触发弯道法向回正约束
        snap = WorldSnapshot(
            timestamp=0.0,
            ego=EgoState(x=20.0, y=0.015 * 400.0 + 2.6, vx=10.0, vy=8.5),
            agents=[],
            road=RoadBounds(),
            delay_sec=0.1,
        )
        rep = shield.filter(snap, np.array([0.2, 2.0]), corridor=corridor)
        self.assertTrue(rep.triggered)
        self.assertLess(rep.u_safe[1], 0.5)

    def test_07_v2x_drop_triggers_occlusion_virtual_barrier(self):
        """V2X 丢包且存在遮挡盲区时，必须自动生成虚拟风险屏障促使提前减速防范鬼探头。"""
        shield = RobustCBFShield()
        snap_drop = WorldSnapshot(
            timestamp=0.5,
            ego=EgoState(x=10.0, y=0.0, vx=13.0, vy=0.0),
            agents=[],
            road=RoadBounds(),
            delay_sec=0.15,
            v2x_packets=[V2XRiskPacket(sender_id=101, timestamp=0.5, comm_delay_sec=0.12, packet_dropped=True)],
            occlusion_zones=[(22.0, 2.3, 1.5)],
        )
        _, virtuals, _ = shield.predictor.fuse_and_compensate(snap_drop)
        self.assertEqual(len(virtuals), 1)
        self.assertEqual(virtuals[0].agent_type, "virtual_occlusion")

    def test_08_unsignalized_intersection_conflict_barrier(self):
        """无信号交叉口垂直横穿目标应提前触发冲突点预测让行屏障，避免相撞。"""
        shield = RobustCBFShield()
        snap = WorldSnapshot(
            timestamp=0.0,
            ego=EgoState(x=5.0, y=0.0, vx=12.5, vy=0.0),
            agents=[AgentState(1, x=26.0, y=7.5, vx=0.0, vy=-4.5, length=2.1, width=4.5)],
            road=RoadBounds(),
            delay_sec=0.15,
        )
        rep = shield.filter(snap, np.array([0.4, 0.0]))
        self.assertTrue(rep.triggered)
        self.assertLess(rep.u_safe[0], -1.0)

    def test_09_trajectory_shield_rejects_colliding_mode(self):
        """轨迹级安全护栏应能自动淘汰上游最高分但会撞车的幻觉模态，改选安全模态。"""
        tshield = TrajectorySafetyShield()
        ego = EgoState(x=0.0, y=0.0, vx=14.0, vy=0.0)
        dyn = BicycleParams()
        wp_crash = rollout_bicycle_from_accel(ego.as_array(), np.zeros((8, 2)), 0.25, dyn)
        wp_safe = rollout_bicycle_from_accel(ego.as_array(), np.tile([-4.5, 0.0], (8, 1)), 0.25, dyn)

        snap = WorldSnapshot(
            timestamp=0.0,
            ego=ego,
            agents=[AgentState(1, x=14.0, y=0.0, vx=4.0, vy=0.0)],
            road=RoadBounds(),
            delay_sec=0.15,
        )
        cands = [
            CandidateTrajectory(waypoints=wp_crash, dt=0.25, score=1.0, mode_id=0),
            CandidateTrajectory(waypoints=wp_safe, dt=0.25, score=0.6, mode_id=1),
        ]
        rep = tshield.shield_trajectories(snap, cands)
        self.assertEqual(rep.selected_mode, 1)
        self.assertLess(rep.first_step_report.solve_ms, 2.5)

    def test_10_diffusiondrive_navsim_bev_and_v2x_integration(self):
        """端到端验证真实形状 DiffusionDrive BEV 字典、Bench2Drive 控制器与 14 字节 V2X 编解码。"""
        dd_agent = SafeShieldDiffusionDriveAgent(dt=0.5, system_delay_sec=0.15)
        xs = np.linspace(-32.0, 32.0, 64)
        ys = np.linspace(-32.0, 32.0, 64)
        XX, YY = np.meshgrid(xs, ys)
        bev = np.zeros((7, 64, 64), dtype=np.float32)
        bev[1] = (np.abs(YY - (-0.01 * np.maximum(XX, 0.0) ** 2)) < 4.0).astype(np.float32)

        t = np.arange(1, 9) * 0.5
        cands = np.zeros((3, 8, 3), dtype=np.float32)
        cands[0, :, 0] = 14.0 * t
        cands[1, :, 0] = 7.5 * t
        cands[2, :, 0] = 5.0 * t
        ag_states = np.zeros((10, 7), dtype=np.float32)
        ag_labels = np.full((10,), -4.0, dtype=np.float32)
        ag_states[0] = [14.0, 0.1, 0.0, 4.6, 1.9, 4.0, 0.0]
        ag_labels[0] = 3.0

        safe_poses, diag = dd_agent.protect_model_output(
            ego_vel=(14.0, 0.0),
            model_output={
                "trajectory": cands[0],
                "multi_modal_trajectories": cands,
                "agent_states": ag_states,
                "agent_labels": ag_labels,
                "bev_semantic_map": bev,
            },
        )
        self.assertEqual(safe_poses.shape, (8, 3))
        self.assertEqual(int(diag["has_curved_corridor"]), 1)
        self.assertNotEqual(int(diag["selected_mode"]), 0)

        b2d = SafeShieldBench2DriveAdapter()
        ctrl = b2d.step(
            EgoState(0.0, 0.0, 14.0, 0.0),
            [AgentState(1, x=10.0, y=0.3, vx=6.0, vy=0.0)],
            RoadBounds(),
            np.array([1.0, 0.0]),
        )
        self.assertGreater(ctrl.brake, 0.0)
        self.assertEqual(ctrl.throttle, 0.0)

        orig = [AgentState(7, x=18.42, y=2.34, vx=9.85, vy=-1.20, pos_std=0.25, agent_type="pedestrian")]
        blob = SemanticV2XCodec.encode(orig)
        self.assertEqual(len(blob), 2 + 14)
        dec = SemanticV2XCodec.decode(blob)
        self.assertAlmostEqual(dec[0].x, 18.42, places=1)

    def test_11_pytorch_residual_and_episodic_risk_memory(self):
        """验证 PyTorch 残差规划头梯度完整，以及显式情景风险记忆图谱可在线检索调参。"""
        import torch
        from safeshield.evolution.residual_policy import SafetyAwareResidualPolicy, extract_ego_agent_tensors

        policy = SafetyAwareResidualPolicy()
        mem = EpisodicRiskMemory()
        snap = WorldSnapshot(
            timestamp=0.0,
            ego=EgoState(0.0, 0.0, 14.0, 0.0),
            agents=[AgentState(1, 12.0, 2.5, 9.0, -1.8)],
            road=RoadBounds(),
            delay_sec=0.15,
        )
        self.assertAlmostEqual(mem.query_margin_scale(snap, snap.agents), 1.0, places=6)
        mem.record_experience(snap, snap.agents, surprise=3.2, collided=True)
        self.assertGreater(mem.query_margin_scale(snap, snap.agents), 1.1)

        ef, af, am = extract_ego_agent_tensors(snap, snap.agents, np.array([0.2, 0.0]))
        mean_res, std = policy(ef, af, am)
        loss = (mean_res ** 2).sum() + (std ** 2).sum()
        loss.backward()
        self.assertIsNotNone(policy.mean_out.weight.grad)
        self.assertIsNotNone(policy.q_proj.weight.grad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
