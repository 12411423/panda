"""Generate the 4 publication PNG figures for the Stage 1-6 final report directly from archived JSONs."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results/stage6_final_blind/figures"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.labelsize": 10.2,
        "axes.titlesize": 11.2,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
    })

    s6 = json.loads((ROOT / "results/stage6_final_blind/stage6_test400_summary.json").read_text())
    tr6 = json.loads((ROOT / "results/stage6_final_blind/stage6_train_status.json").read_text())
    s5 = json.loads((ROOT / "results/stage5_p1_p2_p3_20261214/stage5_summary.json").read_text())

    b2_dev_best = [s5["jobs"]["p3_b2_res015_s0"]["dev160"]["best"]["known_solvable_blocked"]["success_rate"] * 100]
    b2_dev_final = [s5["jobs"]["p3_b2_res015_s0"]["dev160"]["final"]["known_solvable_blocked"]["success_rate"] * 100]
    for s in (1, 2, 3, 4):
        j = tr6["jobs"][f"b2_res015_s{s}"]["dev160"]
        b2_dev_best.append(j["best"]["summary"]["known_solvable_blocked"]["success_rate"] * 100)
        b2_dev_final.append(j["final"]["summary"]["known_solvable_blocked"]["success_rate"] * 100)

    b2_dev_best_mean = float(np.mean(b2_dev_best))
    b2_dev_best_std = float(np.std(b2_dev_best, ddof=1))
    b2_dev_final_mean = float(np.mean(b2_dev_final))
    b2_dev_final_std = float(np.std(b2_dev_final, ddof=1))

    # ==========================================================================
    # Figure 1: Core Method Performance Progression & Comparison (dev160 KSB)
    # ==========================================================================
    milestones = [
        ("B0 基线\n(45D+3D)", 8.421, 0.0, "#8C9BA5"),
        ("B1 航点\n(45D+3D)", 9.474, 0.0, "#8C9BA5"),
        ("M1 启发\n(45D+3D)", 7.368, 0.0, "#7A8FA6"),
        ("M2 可达\n(45D+3D)", 32.632, 0.0, "#6282A6"),
        ("B0-adap\n(45D)", 37.895, 0.0, "#5078A3"),
        ("Exp4\n(45D 稳态)", 44.211, 0.0, "#3E6B9C"),
        ("M4-v3\n(f:24.2%)", 52.632, 0.0, "#3E6B9C"),
        ("Route A2\n(45D 峰值)", 54.737, 0.0, "#315E8F"),
        ("B0-61D\n(全臂观测)", 64.211, 0.0, "#D97706"),
        ("Route B1\n(61D+3D)", 81.053, 0.0, "#EA580C"),
        ("B2-res015\n(68D+7D, n=5)", b2_dev_best_mean, b2_dev_best_std, "#0F766E"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    x = np.arange(len(milestones))
    vals = [m[1] for m in milestones]
    errs = [m[2] for m in milestones]
    colors = [m[3] for m in milestones]
    labels = [m[0] for m in milestones]

    bars = ax.bar(x, vals, width=0.62, color=colors, edgecolor="#1E293B", linewidth=0.6, zorder=3)
    ax.errorbar(x[-1], vals[-1], yerr=errs[-1], fmt="none", ecolor="#0F172A", elinewidth=1.4, capsize=4, zorder=4)
    ax.axhline(98.947, color="#64748B", linestyle=":", linewidth=1.2, zorder=2)
    ax.text(5.35, 100.8, "历史静态几何规划基线 (B3_static = 98.9%)", fontsize=8.4, color="#475569")

    for i, (bar, v, e) in enumerate(zip(bars, vals, errs)):
        txt = f"{v:.1f}±{e:.1f}%" if e > 0 else f"{v:.1f}%"
        ax.text(bar.get_x() + bar.get_width() / 2, v + e + 1.5, txt,
                ha="center", va="bottom", fontsize=8.3,
                fontweight="bold" if i >= 8 else "normal",
                color="#0F766E" if i == len(milestones) - 1 else "#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("dev160 静态预筛可解阻塞成功率 KSB (%)")
    ax.set_ylim(0, 114)
    ax.set_title("图 1  Stage 1–6 核心方法性能演进与对照（dev160 固定集，N=95 KSB）", fontweight="bold", pad=10)

    legend_handles = [
        Patch(facecolor="#5078A3", edgecolor="#1E293B", label="45D+3D 末端控制阶段（单 seed 历史对照，已测峰值 54.7%）"),
        Patch(facecolor="#EA580C", edgecolor="#1E293B", label="61D 全臂观测升级（单 seed 历史对照，最高 81.1%）"),
        Patch(facecolor="#0F766E", edgecolor="#1E293B",
              label=f"68D+7D 关节残差 B2-res015（5-seed 均值±SD: {b2_dev_best_mean:.1f}±{b2_dev_best_std:.1f}%, final {b2_dev_final_mean:.1f}±{b2_dev_final_std:.1f}%）"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#CBD5E1", fontsize=8.2)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_evolution_dev160.png")
    plt.close(fig)

    # ==========================================================================
    # Figure 2: test400 KSB across 4 Joint Goal+Obstacle Motion Frequency Multipliers
    # ==========================================================================
    speeds = ["0x", "1x", "2x", "4x"]
    speed_labels = ["0x 冻结\n(静态)", "1x 标准\n(0.15/0.20 Hz)", "2x 中速\n(0.30/0.40 Hz)", "4x 高速\n(0.60/0.80 Hz)"]
    xs = np.arange(len(speeds))

    curve_specs = [
        ("B2_res015", "B2_res015 关节残差 (n=5) ★", "#0F766E", "o", 2.8, "-", True),
        ("B0_61D_H8", "B0_61D + H8 交接 (n=3)", "#2563EB", "s", 2.0, "-", False),
        ("B1_61D_H8", "B1_61D + H8 交接 (n=3)", "#7C3AED", "^", 1.9, "--", False),
        ("B3_online", "B3_online 几何规划+伺服 (n=1)", "#DC2626", "D", 2.0, "-.", False),
        ("B2_res000", "B2_res000 零残差对照 (n=1)", "#EA580C", "v", 1.8, ":", False),
        ("B0_61D_raw", "B0_61D_raw 无规划 (n=3)", "#64748B", "P", 1.6, "--", False),
        ("M4_45D_matched_raw", "M4_45D_matched_raw (n=1)", "#94A3B8", "X", 1.6, ":", False),
    ]

    fig, ax = plt.subplots(figsize=(9.8, 5.0))
    for fam, label, color, marker, lw, ls, bold in curve_specs:
        means = [s6["families"][sp][fam]["metrics"]["known_solvable_blocked"]["success_rate"]["mean"] * 100 for sp in speeds]
        stds = [s6["families"][sp][fam]["metrics"]["known_solvable_blocked"]["success_rate"]["std"] * 100 for sp in speeds]
        n_seeds = s6["families"]["0x"][fam]["n_seeds"]
        ax.plot(xs, means, label=label, color=color, marker=marker, linewidth=lw, linestyle=ls,
                markersize=7.5 if bold else 6.0, zorder=5 if bold else 3)
        if n_seeds > 1:
            lo = np.array(means) - np.array(stds)
            hi = np.array(means) + np.array(stds)
            ax.fill_between(xs, lo, hi, color=color, alpha=0.14 if bold else 0.08, zorder=2)

    b2_m = [s6["families"][sp]["B2_res015"]["metrics"]["known_solvable_blocked"]["success_rate"]["mean"] * 100 for sp in speeds]
    b2_s = [s6["families"][sp]["B2_res015"]["metrics"]["known_solvable_blocked"]["success_rate"]["std"] * 100 for sp in speeds]
    for i, (m, sd) in enumerate(zip(b2_m, b2_s)):
        ax.annotate(f"{m:.1f}±{sd:.1f}%", (xs[i], m), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=8.8, fontweight="bold", color="#0F766E")

    # Crisp vertical gap bracket at 4x (between B3_online and B2_res015)
    b3_4x = s6["families"]["4x"]["B3_online"]["metrics"]["known_solvable_blocked"]["success_rate"]["mean"] * 100
    bx = 3.09
    ax.plot([bx - 0.03, bx, bx, bx - 0.03], [b3_4x, b3_4x, b2_m[3], b2_m[3]], color="#0F766E", lw=1.4, zorder=6)
    ax.text(bx + 0.04, (b3_4x + b2_m[3]) / 2, "+15.0 pp vs B3\n+11.9 pp vs B0-H8\n(5/5 & 3/3 全胜)",
            va="center", ha="left", fontsize=8.2, fontweight="bold", color="#0F766E",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#0F766E", lw=0.9))

    ax.set_xticks(xs)
    ax.set_xticklabels(speed_labels, fontsize=9.2)
    ax.set_ylabel("test400 盲测 KSB 成功率 (%, N=254)")
    ax.set_ylim(0, 108)
    ax.set_xlim(-0.18, 3.78)
    ax.set_title("图 2  目标与障碍物联合运动频率倍率下的 test400 KSB 成功率（均值 ± 1 SD）", fontweight="bold", pad=10)
    ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=8.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_test400_speed_degradation.png")
    plt.close(fig)

    # ==========================================================================
    # Figure 3: test400 Per-Layout Breakdown at 1x and 4x
    # ==========================================================================
    layouts = [
        ("normal", "Normal 全量\n(无遮挡, n=100)"),
        ("wall_solvable", "Wall 预筛可解\n(墙障, n=99)"),
        ("u_shape_solvable", "U-Shape 预筛可解\n(凹槽, n=97)"),
        ("narrow_passage_solvable", "Narrow 预筛可解\n(狭缝, n=58)"),
    ]
    bar_methods = [
        ("M4_45D_matched_raw", "M4_45D_matched_raw (n=1)", "#94A3B8"),
        ("B3_online", "B3_online 规划+伺服 (n=1)", "#DC2626"),
        ("B2_res000", "B2_res000 零残差 (n=1)", "#EA580C"),
        ("B0_61D_H8", "B0_61D_H8 (n=3)", "#2563EB"),
        ("B1_61D_H8", "B1_61D_H8 (n=3)", "#7C3AED"),
        ("B2_res015", "B2_res015 (n=5)", "#0F766E"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5), sharey=True)
    width = 0.135
    for ax, sp, subtitle in zip(axes, ["1x", "4x"],
                                ["1x 联合运动 (目标 0.15 / 障碍 0.20 Hz)", "4x 高速联合运动 (目标 0.60 / 障碍 0.80 Hz)"]):
        lx = np.arange(len(layouts))
        for j, (fam, label, color) in enumerate(bar_methods):
            offset = (j - (len(bar_methods) - 1) / 2) * width
            ms = [s6["families"][sp][fam]["metrics"][lk]["success_rate"]["mean"] * 100 for lk, _ in layouts]
            sds = [s6["families"][sp][fam]["metrics"][lk]["success_rate"]["std"] * 100 for lk, _ in layouts]
            n_s = s6["families"][sp][fam]["n_seeds"]
            bars = ax.bar(lx + offset, ms, width=width * 0.92, color=color, edgecolor="#1E293B",
                          linewidth=0.45, label=label if sp == "1x" else None, zorder=3)
            if n_s > 1:
                ax.errorbar(lx + offset, ms, yerr=sds, fmt="none", ecolor="#1E293B", elinewidth=0.9, capsize=2.2, zorder=4)
            if fam == "B2_res015":
                for b, v, sd in zip(bars, ms, sds):
                    ax.text(b.get_x() + b.get_width() / 2, v + sd + 1.5, f"{v:.1f}",
                            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0F766E")
        ax.set_xticks(lx)
        ax.set_xticklabels([lbl for _, lbl in layouts], fontsize=8.4)
        ax.set_title(subtitle, fontweight="bold", fontsize=10.2)
        ax.set_ylim(0, 109)

    axes[0].set_ylabel("test400 盲测成功率 (%, 误差棒为 ±1 SD)")
    handles, labels_l = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_l, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3,
               frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3)
    fig.suptitle("图 3  test400 独立盲测四类布局分项成功率对比（1x 与 4x 联合运动）",
                 fontweight="bold", y=1.06, fontsize=11.3)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(OUT_DIR / "fig3_test400_layout_breakdown.png", bbox_inches="tight")
    plt.close(fig)

    # ==========================================================================
    # Figure 4: Paired Forest Plot (p_vote + Bootstrap CI) & 4x Latency + Tail Risk
    # ==========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), gridspec_kw={"width_ratios": [1.22, 1.18]})

    rows_forest = []
    for sp in ["1x", "2x", "4x"]:
        for base, bname in [("B3_online", "B3_online"), ("B2_res000", "B2_res000"),
                            ("B0_61D_H8", "B0_61D_H8"), ("B1_61D_H8", "B1_61D_H8")]:
            c = s6["paired_comparisons"][sp][f"B2_res015_vs_{base}"]
            rows_forest.append((f"{sp} vs {bname}", c["mean_diff_pp"], c["bootstrap_95ci_pp"][0],
                                c["bootstrap_95ci_pp"][1], c["majority_vote_mcnemar"]["exact_p_value"], sp))

    y_pos = np.arange(len(rows_forest))[::-1]
    sp_colors = {"1x": "#2563EB", "2x": "#7C3AED", "4x": "#0F766E"}
    ax1.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.2, zorder=2)

    for y, (lbl, diff, lo, hi, pval, sp) in zip(y_pos, rows_forest):
        col = sp_colors[sp]
        sig = lo > 0
        ax1.errorbar(diff, y, xerr=[[diff - lo], [hi - diff]], fmt="o" if sig else "s",
                     color=col, ecolor=col, elinewidth=1.7, capsize=3.2, markersize=6.0, zorder=4)
        p_txt = f"p_vote={pval:.1e}" if pval < 0.01 else f"p_vote={pval:.3f}"
        ax1.text(hi + 0.5, y, f"{diff:+.1f}pp ({p_txt})", va="center", ha="left",
                 fontsize=7.3, fontweight="bold" if sig else "normal", color="#1E293B" if sig else "#64748B")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows_forest], fontsize=8.2)
    ax1.set_xlabel("跨 seed 均值差 (pp，95% 条件分层 Bootstrap CI)")
    ax1.set_xlim(-2.6, 33.0)
    ax1.set_title("(a) B2_res015 配对统计增益与多数投票 p_vote", fontweight="bold", fontsize=10.2)
    marker_legend = [
        Line2D([0], [0], marker="o", color="#334155", linestyle="None", markersize=5.5, label="95% CI 不含 0"),
        Line2D([0], [0], marker="s", color="#64748B", linestyle="None", markersize=5.5, label="95% CI 跨 0"),
    ]
    ax1.legend(handles=marker_legend, loc="center right", bbox_to_anchor=(0.99, 0.43),
               frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)

    # Right subplot: 4x CPU step latency p50 / p95 / p99 + right-aligned tail-risk column
    lat_fams = [
        ("B3_online", "B3_online"),
        ("B2_res000", "B2_res000"),
        ("B2_res015", "B2_res015 ★"),
        ("B2_res015_shield", "B2+shield"),
        ("B0_61D_H8", "B0_61D_H8"),
        ("B1_61D_H8", "B1_61D_H8"),
        ("M4_45D_matched_raw", "M4_45D_matched"),
        ("B1_61D_raw", "B1_61D_raw"),
    ]
    ly = np.arange(len(lat_fams))[::-1]
    p50s, p95s, p99s, step20s, ep20s, maxs = [], [], [], [], [], []
    for f, _ in lat_fams:
        ksb = s6["families"]["4x"][f]["metrics"]["known_solvable_blocked"]
        p50s.append(ksb["step_latency_ms_p50"]["mean"])
        p95s.append(ksb["step_latency_ms_p95"]["mean"])
        p99s.append(ksb["step_latency_ms_p99"]["mean"])
        step20s.append(ksb["step_over_20ms_rate"]["mean"] * 100)
        ep20s.append(ksb["episodes_with_20ms_miss_rate"]["mean"] * 100)
        maxs.append(ksb["step_latency_ms_max"]["max"])

    h = 0.25
    ax2.barh(ly + h, p50s, height=h, color="#93C5FD", edgecolor="#1E293B", linewidth=0.4, label="p50", zorder=3)
    ax2.barh(ly, p95s, height=h, color="#3B82F6", edgecolor="#1E293B", linewidth=0.4, label="p95", zorder=3)
    ax2.barh(ly - h, p99s, height=h, color="#0F766E", edgecolor="#1E293B", linewidth=0.4, label="p99", zorder=3)

    # Tail-risk column inside right margin (x = 6.35 .. 11.4)
    ax2.axvline(6.2, color="#CBD5E1", linestyle="-", linewidth=0.9, zorder=2)
    ax2.text(6.35, 7.82, "p99 | 步>20ms | 回合>20ms | 最坏max", fontsize=7.2, fontweight="bold", color="#334155")
    for y, v99, s20, e20, mx in zip(ly, p99s, step20s, ep20s, maxs):
        ax2.text(6.35, y, f"{v99:.2f}ms | {s20:.2f}% | {e20:.1f}% | {mx:.0f}ms",
                 va="center", ha="left", fontsize=7.3,
                 fontweight="bold" if abs(v99 - 1.90) < 0.02 else "normal",
                 color="#0F766E" if abs(v99 - 1.90) < 0.02 else "#1E293B")

    ax2.set_yticks(ly)
    ax2.set_yticklabels([lbl for _, lbl in lat_fams], fontsize=8.2)
    ax2.set_xlabel("4x 单步 CPU 仿真计算延迟 (ms，20 ms 截止线位于轴外右侧)")
    ax2.set_xlim(0, 11.4)
    ax2.set_ylim(-0.65, 8.35)
    ax2.set_xticks([0, 1, 2, 3, 4, 5, 6])
    ax2.set_title("(b) 4x 单步延迟分位与 >20ms 尾部风险审计", fontweight="bold", fontsize=10.2)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=3, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.5)

    fig.suptitle("图 4  test400 确认性配对统计检验与 4x 实时尾延迟审计",
                 fontweight="bold", y=1.02, fontsize=11.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_test400_paired_ci_and_latency.png", bbox_inches="tight")
    plt.close(fig)

    print("REGENERATED ALL 4 FIGURES:")
    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"  {p.relative_to(ROOT)} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
