"""
SafeShield-E2E: Dual-Layer Real-Time Safety Shield & Self-Evolving RL Engine
for End-to-End / VLA Autonomous Driving.

Layer 1 (Fast System / Worldline Foresight & Safety Shield):
    - Multi-worldline 2-4s risk prediction + Occlusion/V2X virtual barrier
    - Delay- & uncertainty-aware Robust High-Order CBF-QP (trajectory-level & control-level)
    - Zero-intervention gating in nominal driving, sub-millisecond minimal intervention in danger

Layer 2 (Slow System / Experience-Driven Self-Evolution):
    - Prediction-error & intervention-prioritized Surprise Memory (错题本)
    - CBF-Informed GRPO + Adaptive Lagrangian Residual Policy Post-Training
"""

__version__ = "1.0.0"
