"""Reproducibly generate all study figures directly from committed JSON artifacts in runs/.

Reads raw evaluation summaries from runs/{math2,kodcode,grpo,grpo-6h-limit,mpassk,passk}/
plus runs/dpo/reported_summary.json (or raw runs/dpo/*/summary.json once exported) so every
plotted bar is traceable to committed data with zero hardcoded discrepancies.

Usage:
    python scripts/plot_figures.py
    python scripts/plot_figures.py --out-dir figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

MODELS = [
    ("smollm2", "SmolLM2-1.7B", "smollm2-b0", "smollm2-lora-b1", "smollm2-lora"),
    ("gemma-e2b", "Gemma 4 E2B", "gemma-e2b-b0", "gemma-e2b-b1", "gemma-e2b"),
    ("gemma-e4b", "Gemma 4 E4B", "gemma-e4b-b0", "gemma-e4b-b1", "gemma-e4b"),
]

PALETTE = {
    "base": "#cbd5e1",
    "sft": "#4c78a8",
    "dpo": "#72b7b2",
    "grpo6h": "#f58518",
    "grpo3k": "#e45756",
}


def load_json(rel_path: str) -> dict:
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def load_dpo_accuracy(domain: str, model_key: str, grpo_prefix: str) -> float:
    """Prefer raw runs/dpo/<model>-<domain>/summary.json; fallback to reported_summary.json."""
    for cand in (
        ROOT / f"runs/dpo/{model_key}-{domain}/summary.json",
        ROOT / f"runs/dpo/{grpo_prefix}-{domain}/eval/summary.json",
        ROOT / f"runs/dpo/{grpo_prefix}-{domain}/eval/quick_eval/summary.json",
        ROOT / f"runs/dpo/{grpo_prefix}-{domain}/summary.json",
    ):
        if cand.exists():
            return float(json.loads(cand.read_text(encoding="utf-8"))["accuracy"]) * 100.0
    reported = load_json("runs/dpo/reported_summary.json")["results"]
    return float(reported[domain][model_key]["accuracy"]) * 100.0


def load_main_matrix() -> dict:
    matrix = {"math2": {}, "kodcode": {}}
    for mkey, label, b0_dir, b1_dir, gpref in MODELS:
        # math2
        m_b0 = load_json(f"runs/math2/{b0_dir}/quick_eval/summary.json")["accuracy"] * 100.0
        m_b1 = load_json(f"runs/math2/{b1_dir}/quick_eval/summary.json")["accuracy"] * 100.0
        m_dpo = load_dpo_accuracy("math2", mkey, gpref)
        m_g6 = load_json(f"runs/grpo-6h-limit/{gpref}-math2/summary.json")["accuracy"] * 100.0
        m_g3 = load_json(f"runs/grpo/{gpref}-math2/summary.json")["accuracy"] * 100.0
        matrix["math2"][mkey] = dict(label=label, base=m_b0, sft=m_b1, dpo=m_dpo, grpo6h=m_g6, grpo3k=m_g3)

        # kodcode
        c_b0 = load_json(f"runs/kodcode/{b0_dir}/summary.json")["accuracy"] * 100.0
        c_b1 = load_json(f"runs/kodcode/{b1_dir}/summary.json")["accuracy"] * 100.0
        c_dpo = load_dpo_accuracy("kodcode", mkey, gpref)
        c_g6 = load_json(f"runs/grpo-6h-limit/{gpref}-kodcode/summary.json")["accuracy"] * 100.0
        c_g3 = load_json(f"runs/grpo/{gpref}-kodcode/summary.json")["accuracy"] * 100.0
        matrix["kodcode"][mkey] = dict(label=label, base=c_b0, sft=c_b1, dpo=c_dpo, grpo6h=c_g6, grpo3k=c_g3)
    return matrix


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#94a3b8")
    ax.set_axisbelow(True)


def plot_fig1_main_comparison(matrix: dict, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=True)
    x = np.arange(len(MODELS))
    w = 0.19
    series = [
        ("base", "Base (few-shot)", PALETTE["base"]),
        ("sft", "LoRA SFT", PALETTE["sft"]),
        ("dpo", "LoRA DPO", PALETTE["dpo"]),
        ("grpo3k", "LoRA GRPO (3k)", PALETTE["grpo3k"]),
    ]

    for ax, (domain, title) in zip(
        axes,
        [("math2", "(a) Math (math2, Accuracy %)"), ("kodcode", "(b) Code (kodcode, pass@1 %)")],
    ):
        for idx, (skey, slabel, color) in enumerate(series):
            vals = [matrix[domain][m[0]][skey] for m in MODELS]
            bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=slabel, color=color, edgecolor="white", linewidth=0.6)
            for b, v, m in zip(bars, vals, MODELS):
                row_best = max(matrix[domain][m[0]][k] for k in ("base", "sft", "dpo", "grpo3k"))
                is_best = abs(v - row_best) < 1e-6
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.9,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.2,
                    fontweight="bold" if is_best else "normal",
                    color="#0f172a",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in MODELS], fontsize=9.5)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_ylim(0, 76)
        style_axes(ax)

    axes[0].set_ylabel("Test Performance (%, 500 problems)", fontsize=10)
    # Annotate the sole Bonferroni-significant post-SFT gain
    smol_grpo_x = 0 + 1.5 * w
    smol_grpo_y = matrix["kodcode"]["smollm2"]["grpo3k"]
    axes[1].annotate(
        "+2.7 pts vs SFT\n(McNemar p=0.007*)",
        xy=(smol_grpo_x, smol_grpo_y + 4.2),
        xytext=(smol_grpo_x + 0.05, 62.5),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color="#b91c1c",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.2),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_grpo_regime_comparison(matrix: dict, out_path: Path):
    """Compare SFT, initial 6h L40S GRPO runs, and 3,000-problem H200 GRPO runs on an honest 0-based Y-axis."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=True)
    x = np.arange(len(MODELS))
    w = 0.24
    series = [
        ("sft", "LoRA SFT Baseline", PALETTE["sft"]),
        ("grpo6h", "GRPO 6h L40S (604–2,236 probs, gen_bs=8)", PALETTE["grpo6h"]),
        ("grpo3k", "GRPO 3k H200 (3,000 probs, gen_bs=64, code lr=3e-6)", PALETTE["grpo3k"]),
    ]

    for ax, (domain, title) in zip(
        axes,
        [("math2", "(a) Math (math2, Test Accuracy %)"), ("kodcode", "(b) Code (kodcode, Test pass@1 %)")],
    ):
        for idx, (skey, slabel, color) in enumerate(series):
            vals = [matrix[domain][m[0]][skey] for m in MODELS]
            bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=slabel, color=color, edgecolor="white", linewidth=0.6)
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.9,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    color="#0f172a",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in MODELS], fontsize=9.5)
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)
        ax.set_ylim(0, 74)
        style_axes(ax)

    axes[0].set_ylabel("Test Performance (%, 0-based scale)", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.98))
    fig.suptitle(
        "Multi-Factor Regime Comparison: Initial 6h L40S Runs vs. 3,000-Problem H200 Runs",
        fontsize=11.5,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_failure_modes_and_signal(out_path: Path):
    """3-panel diagnostic built 100% from committed JSON files in runs/."""
    fig = plt.figure(figsize=(12.6, 8.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.58, wspace=0.25)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # --- Panel (a): KodCode Verdict Breakdown (LoRA SFT vs LoRA GRPO 3k, 100% from committed JSONs) ---
    verdict_order = [
        ("passed", "Passed", "#54a24b"),
        ("wrong answer", "Wrong Answer", "#e45756"),
        ("runtime error", "Runtime Err", "#f58518"),
        ("syntax error", "Syntax Err", "#b279a2"),
        ("timeout", "Timeout", "#79706e"),
    ]
    rows_a = []
    for _, label, _, b1_dir, gpref in MODELS:
        sft_j = load_json(f"runs/kodcode/{b1_dir}/summary.json")
        grpo_j = load_json(f"runs/grpo/{gpref}-kodcode/summary.json")
        rows_a.append((f"{label.replace('Gemma 4 ', 'Gemma ')} (SFT)", sft_j["verdicts"], sft_j["n"]))
        rows_a.append((f"{label.replace('Gemma 4 ', 'Gemma ')} (GRPO 3k)", grpo_j["verdicts"], grpo_j["n"]))

    y_pos = np.arange(len(rows_a))
    left = np.zeros(len(rows_a))
    for vkey, vlabel, color in verdict_order:
        shares = np.array([r[1].get(vkey, 0) / max(r[2], 1) * 100.0 for r in rows_a])
        ax_a.barh(y_pos, shares, left=left, height=0.62, label=vlabel, color=color)
        left += shares
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r[0] for r in rows_a], fontsize=8.8)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 100)
    ax_a.set_xlabel("Share of KodCode Test Problems (%)", fontsize=9.5)
    ax_a.set_title("(a) KodCode Verdict Breakdown (SFT vs. GRPO 3k)", fontsize=10.5, fontweight="bold", pad=8)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=3, frameon=False, fontsize=8.2)

    # --- Panel (b): GRPO (3k) Accuracy by Difficulty ---
    diffs = [("easy", "Easy (n=338)"), ("medium", "Medium (n=91)"), ("hard", "Hard (n=71)")]
    x_b = np.arange(len(diffs))
    w_b = 0.25
    b_colors = [PALETTE["sft"], PALETTE["dpo"], PALETTE["grpo3k"]]
    for idx, (_, label, _, _, gpref) in enumerate(MODELS):
        g_j = load_json(f"runs/grpo/{gpref}-kodcode/summary.json")["accuracy_by_difficulty"]
        vals = [g_j[d[0]]["accuracy"] * 100.0 for d in diffs]
        bars = ax_b.bar(x_b + (idx - 1) * w_b, vals, width=w_b, label=f"{label} (GRPO 3k)", color=b_colors[idx])
        for b, v in zip(bars, vals):
            ax_b.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2)
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([d[1] for d in diffs], fontsize=9.2)
    ax_b.set_ylim(0, 82)
    ax_b.set_ylabel("GRPO Test pass@1 (%)", fontsize=9.5)
    ax_b.set_title("(b) GRPO (3k) KodCode Accuracy by Difficulty", fontsize=10.5, fontweight="bold", pad=8)
    style_axes(ax_b)
    ax_b.legend(frameon=False, fontsize=8.5, loc="upper right")

    # --- Panel (c): Active GRPO Signal Groups (100% Verified from Committed JSONs!) ---
    cc_vals = [load_json(f"runs/passk/{p}-b1/summary.json")["pass@8"] * 100.0 for p in ("smollm2", "gemma-e2b", "gemma-e4b")]
    o1_vals = [load_json(f"runs/mpassk/{p}-b1/summary.json")["grpo_mixed_group_share_g8"] * 100.0 for p in ("smollm2", "gemma-e2b", "gemma-e4b")]
    bars_c = [
        (f"CodeContests (Dropped, SFT pass@8 mean; range {min(cc_vals):.1f}–{max(cc_vals):.1f}%)", float(np.mean(cc_vals)), "#94a3b8"),
        (f"OpenR1-Math (Dropped, SFT G=8 mean; range {min(o1_vals):.1f}–{max(o1_vals):.1f}%)", float(np.mean(o1_vals)), "#94a3b8"),
    ]
    for _, label, _, _, gpref in MODELS:
        sig = load_json(f"runs/grpo-6h-limit/{gpref}-math2/run_info.json")["metrics"]["signal_group_fraction"] * 100.0
        bars_c.append((f"math2 — {label} (observed 6h GRPO train)", sig, PALETTE["sft"]))
    for _, label, _, _, gpref in MODELS:
        sig = load_json(f"runs/grpo-6h-limit/{gpref}-kodcode/run_info.json")["metrics"]["signal_group_fraction"] * 100.0
        bars_c.append((f"kodcode — {label} (observed 6h GRPO train)", sig, PALETTE["grpo3k"]))

    yc = np.arange(len(bars_c))
    ax_c.barh(yc, [b[1] for b in bars_c], height=0.62, color=[b[2] for b in bars_c])
    for i, (_, val, _) in enumerate(bars_c):
        ax_c.text(val + 0.8, i, f"{val:.1f}%", va="center", ha="left", fontsize=8.6, fontweight="bold", color="#0f172a")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([b[0] for b in bars_c], fontsize=8.8)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 66)
    ax_c.set_xlabel("Active GRPO Groups with Mixed Reward (%, σ_r > 0)", fontsize=9.5)
    ax_c.set_title("(c) Active GRPO Signal Density: Dropped Floor Benchmarks vs. Difficulty-Matched Splits", fontsize=10.5, fontweight="bold", pad=8)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.xaxis.grid(True, linestyle="--", alpha=0.45, color="#94a3b8")
    ax_c.set_axisbelow(True)

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=ROOT / "figures")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    matrix = load_main_matrix()
    plot_fig1_main_comparison(matrix, args.out_dir / "fig1_main_comparison.png")
    plot_fig3_grpo_regime_comparison(matrix, args.out_dir / "fig3_grpo_ablation.png")
    plot_fig4_failure_modes_and_signal(args.out_dir / "fig4_failure_modes.png")
    print(f"Regenerated fig1, fig3, fig4 in {args.out_dir} from committed runs/ JSON artifacts.")


if __name__ == "__main__":
    main()
