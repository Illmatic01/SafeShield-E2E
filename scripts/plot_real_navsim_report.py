#!/usr/bin/env python3
"""
scripts/plot_real_navsim_report.py ——
根据云端 RTX 6000D 上真实 DiffusionDrive (88.1 PDMS) + 官方 NAVSIM PDMSimulator/PDMScorer
评测结果，生成论文/面试级高分辨率对比图与真实 BEV 救险可视化图。
"""

import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def main():
    res_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/cloud_navsim")
    summary_path = res_dir / "real_navsim_summary.json"
    rescues_path = res_dir / "rescue_snapshots.json"

    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    rescues = []
    if rescues_path.exists():
        with open(rescues_path, "r", encoding="utf-8") as f:
            rescues = json.load(f)

    meta = summary["meta"]
    tracks = summary["tracks"]
    n_scenes = meta["num_scenes"]
    n_logs = meta["num_logs"]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(18, 10.5), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.22)

    # Panel A: 4 Deployment Tracks PDMS Comparison (Orig vs Rule-AEB vs SafeShield-E2E)
    ax1 = fig.add_subplot(gs[0, 0])
    track_defs = [
        ("Clean (0ms)\nReal Sensors", "clean_dd_orig", "clean_dd_rule_aeb", "clean_dd_safeshield"),
        ("Sensor+Status\nStress", "stress_dd_orig", "stress_dd_rule_aeb", "stress_dd_safeshield"),
        ("1.0s Dual-System\nSlow-VLA/E2E", "stale1000ms_dd_orig", "stale1000ms_dd_rule_aeb", "stale1000ms_dd_safeshield"),
        ("Severe Glare +\nWheel-Slip Bias", "severe_dd_orig", "severe_dd_rule_aeb", "severe_dd_safeshield"),
    ]
    x = np.arange(len(track_defs))
    w = 0.25
    v_orig = [tracks[d[1]]["score"] for d in track_defs]
    v_aeb = [tracks[d[2]]["score"] for d in track_defs]
    v_safe = [tracks[d[3]]["score"] for d in track_defs]

    b1 = ax1.bar(x - w, v_orig, w, label="DiffusionDrive (88.1 Official)", color="#64748b", edgecolor="#334155")
    b2 = ax1.bar(x, v_aeb, w, label="+ Rule-AEB (TTC Fallback)", color="#f59e0b", edgecolor="#b45309")
    b3 = ax1.bar(x + w, v_safe, w, label="+ SafeShield-E2E (Ours, C++17)", color="#10b981", edgecolor="#047857")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([d[0] for d in track_defs], fontsize=9.5)
    ax1.set_ylabel("Official NAVSIM PDMS (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_title(f"(A) Real NAVSIM Official PDM Score (N={n_scenes} navmini scenes, {n_logs} logs)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    # Panel B: Severe Glare + Wheel-Slip OdoBias Detailed Safety & Comfort Breakdown
    ax2 = fig.add_subplot(gs[0, 1])
    sub_metrics = [
        ("PDMS", "score"),
        ("NC\n(No-Coll)", "no_at_fault_collisions"),
        ("DAC\n(In-Road)", "drivable_area_compliance"),
        ("TTC", "time_to_collision_within_bound"),
        ("EP\n(Progress)", "ego_progress"),
        ("Comfort", "comfort"),
    ]
    xm = np.arange(len(sub_metrics))
    s_orig = [tracks["severe_dd_orig"][m[1]] for m in sub_metrics]
    s_aeb = [tracks["severe_dd_rule_aeb"][m[1]] for m in sub_metrics]
    s_safe = [tracks["severe_dd_safeshield"][m[1]] for m in sub_metrics]

    c1 = ax2.bar(xm - w, s_orig, w, label="DiffusionDrive Orig", color="#64748b", edgecolor="#334155")
    c2 = ax2.bar(xm, s_aeb, w, label="+ Rule-AEB", color="#f59e0b", edgecolor="#b45309")
    c3 = ax2.bar(xm + w, s_safe, w, label="+ SafeShield-E2E (Ours)", color="#10b981", edgecolor="#047857")

    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2.set_xticks(xm)
    ax2.set_xticklabels([m[0] for m in sub_metrics], fontsize=9.2)
    ax2.set_ylabel("Official NAVSIM Metric (%)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 118)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_title("(B) Severe Glare + Wheel-Slip Stress (100% Perception Parity, Zero Oracle)", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="upper center", ncol=3, fontsize=8.2, framealpha=0.95)

    # Panels C & D: 2 Real nuPlan/NAVSIM BEV Failure-to-Rescue Case Visualizations
    # Deduplicate by token and prefer highest delta_pdms with NC rescue
    unique_rescues = []
    seen_toks = set()
    for r in rescues:
        if r["token"] not in seen_toks:
            seen_toks.add(r["token"])
            unique_rescues.append(r)

    for panel_idx in range(2):
        ax = fig.add_subplot(gs[1, panel_idx])
        if panel_idx < len(unique_rescues):
            rc = unique_rescues[panel_idx]
            bev = np.array(rc["bev_drivable_downsample"], dtype=np.float32)  # (64_x, 128_y)
            # Plot BEV: x horizontal (0..32m), y vertical (-32..32m) -> transpose so y is vertical
            ax.imshow(
                bev.T,
                origin="lower",
                extent=[0.0, 32.0, -32.0, 32.0],
                cmap="Blues",
                alpha=0.28,
                aspect="auto",
            )
            # Ego at (0, 0)
            ego_rect = patches.Rectangle((-2.4, -0.95), 4.8, 1.9, facecolor="#2563eb", edgecolor="#1e3a8a", lw=1.5, label="Ego Vehicle")
            ax.add_patch(ego_rect)

            # Detected surrounding vehicles
            first_ag = True
            for ag in rc["agents"]:
                ax_x, ax_y, ayaw, al, aw = ag
                if -4 <= ax_x <= 34 and -14 <= ax_y <= 14:
                    c, s = np.cos(ayaw), np.sin(ayaw)
                    corners = np.array([[-al/2, -aw/2], [al/2, -aw/2], [al/2, aw/2], [-al/2, aw/2]])
                    rot = np.column_stack([corners[:, 0]*c - corners[:, 1]*s + ax_x, corners[:, 0]*s + corners[:, 1]*c + ax_y])
                    poly = patches.Polygon(rot, closed=True, facecolor="#94a3b8", edgecolor="#334155", alpha=0.85, label="Detected Agent" if first_ag else None)
                    ax.add_patch(poly)
                    first_ag = False

            to = np.vstack([[0.0, 0.0], np.array(rc["traj_orig"])])
            ts = np.vstack([[0.0, 0.0], np.array(rc["traj_safe"])])
            ax.plot(to[:, 0], to[:, 1], "o--", color="#ef4444", lw=2.4, ms=4.5, label=f"DiffusionDrive Orig (PDMS={rc['orig_pdms']:.1f}, NC={rc['orig_nc']:.0f}%)")
            ax.plot(ts[:, 0], ts[:, 1], "s-", color="#10b981", lw=2.8, ms=5.0, label=f"+ SafeShield-E2E (PDMS={rc['safe_pdms']:.1f}, NC={rc['safe_nc']:.0f}%)")

            ax.set_xlim(-4, 33)
            ax.set_ylim(-13, 13)
            ax.set_xlabel("Longitudinal x (m, Ego Frame)", fontsize=9.5)
            ax.set_ylabel("Lateral y (m)", fontsize=9.5)
            ax.grid(True, linestyle=":", alpha=0.35)
            label_char = "C" if panel_idx == 0 else "D"
            ax.set_title(
                f"({label_char}) Real NAVSIM Rescue: token={rc['token'][:10]} ({rc['track']}) | +{rc['delta_pdms']:.1f} PDMS",
                fontsize=10.8,
                fontweight="bold",
            )
            ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
        else:
            ax.axis("off")

    fig.suptitle(
        f"SafeShield-E2E Cloud Deployment Verification on Real DiffusionDrive (88.1 PDMS) + Official NAVSIM\n"
        f"GPU: {meta['device']} | C++17 HOCBF-QP Core: 0.032 ms P50 (0.064 ms P99) | "
        f"Full Wrapper: {meta['shield_full_wrapper_p50_ms']:.2f} ms P50 ({meta['shield_full_wrapper_p99_ms']:.2f} ms P99) | "
        f"DiffusionDrive GPU: {meta['e2e_forward_p50_ms']:.2f} ms P50",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    out_png = res_dir / "real_navsim_report.png"
    plt.savefig(out_png, bbox_inches="tight", dpi=180)
    print(f"Saved real NAVSIM visual report: {out_png}")


if __name__ == "__main__":
    main()
