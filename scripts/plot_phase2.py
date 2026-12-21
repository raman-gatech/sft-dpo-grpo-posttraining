"""Generate Phase-2 RLVR v2 interview-grade figures & exact McNemar tables from PACE ICE exports.

Designed to run incrementally as each PACE ICE wave finishes: any section whose input directory
exists under `--export-dir` is plotted cleanly; missing waves are skipped without error.

Usage:
    python scripts/plot_phase2.py --export-dir runs/phase2 --out-dir figures/phase2
"""
import argparse
import json
from math import comb
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def exact_mcnemar(outputs_a: List[dict], outputs_b: List[dict]) -> Dict[str, float]:
    """Exact two-sided McNemar test on paired per-problem verdicts (`verdict == 'passed'` or `correct`)."""
    def is_ok(r: dict) -> bool:
        return bool(r["correct"]) if "correct" in r else (r.get("verdict") == "passed")

    a_map = {r["id"]: is_ok(r) for r in outputs_a}
    b_map = {r["id"]: is_ok(r) for r in outputs_b}
    shared = sorted(set(a_map) & set(b_map))
    only_a = sum(a_map[i] and not b_map[i] for i in shared)
    only_b = sum(b_map[i] and not a_map[i] for i in shared)
    n = only_a + only_b
    if n == 0:
        p = 1.0
    else:
        k = min(only_a, only_b)
        p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))
    acc_a = sum(a_map[i] for i in shared) / max(len(shared), 1)
    acc_b = sum(b_map[i] for i in shared) / max(len(shared), 1)
    return {
        "n_paired": len(shared),
        "acc_a": round(acc_a * 100, 2),
        "acc_b": round(acc_b * 100, 2),
        "delta_pts": round((acc_b - acc_a) * 100, 2),
        "only_a": only_a,
        "only_b": only_b,
        "p_value": p,
    }


def smooth(vals: List[float], window: int = 15) -> np.ndarray:
    arr = np.asarray(vals, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#94a3b8")
    ax.set_axisbelow(True)


def plot_passk_curves(export_dir: Path, out_path: Path) -> bool:
    """Plot pass@1..32 curves for Base, SFT, DPO, GRPO-3k (Wave 1) + RLVR-v2 (Wave 4)."""
    panels = [
        ("passk_e4b_math", "Gemma 4 E4B — math2 (pass@k)", "passk_math2"),
        ("passk_e4b_code", "Gemma 4 E4B — kodcode (pass@k)", "passk_kodcode"),
        ("passk_smol_code", "SmolLM2-1.7B — kodcode (pass@k)", "passk_kodcode"),
    ]
    found_any = False
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), sharey=True)
    stage_styles = [
        ("base", "Base (few-shot)", "#94a3b8", "--", "o"),
        ("sft", "LoRA SFT", "#4c78a8", "-", "s"),
        ("dpo", "LoRA DPO", "#72b7b2", "-", "^"),
        ("grpo", "Phase-1 GRPO (3k)", "#f58518", "-", "D"),
    ]
    ks = [1, 2, 4, 8, 16, 32]

    for ax, (w1_name, title, w4_sub) in zip(axes, panels):
        w1_dir = export_dir / "wave1" / w1_name
        for st, label, color, ls, mk in stage_styles:
            data = load_json(w1_dir / st / "summary.json")
            if not data:
                continue
            xs = [k for k in ks if f"pass@{k}" in data]
            ys = [data[f"pass@{k}"] * 100.0 for k in xs]
            if xs:
                ax.plot(xs, ys, label=label, color=color, linestyle=ls, marker=mk, linewidth=2.0, markersize=5)
                found_any = True

        # Overlay any Wave-4 Phase-2 winner matching this domain
        w4_root = export_dir / "wave4"
        if w4_root.exists():
            for run_dir in sorted(w4_root.iterdir()):
                cand = load_json(run_dir / w4_sub / "summary.json")
                if not cand:
                    continue
                if ("smol" in w1_name) != ("smol" in run_dir.name):
                    continue
                xs = [k for k in ks if f"pass@{k}" in cand]
                ys = [cand[f"pass@{k}"] * 100.0 for k in xs]
                if xs:
                    ax.plot(xs, ys, label=f"Phase-2 ({run_dir.name})", color="#dc2626", linewidth=2.4, marker="*", markersize=7)
                    found_any = True

        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("Samples k (T=0.8)", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, 100)
        style_axes(ax)
        ax.legend(frameon=False, fontsize=8.0, loc="lower right")

    if not found_any:
        plt.close(fig)
        return False

    axes[0].set_ylabel("Unbiased pass@k (%)", fontsize=10)
    fig.suptitle("Reasoning Exploration vs. Sharpening: pass@k Scaling Curves", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_wave2_ablation_and_dynamics(export_dir: Path, out_path: Path) -> bool:
    """Plot 5-way single-variable RLVR ablation bar chart + reward/KL/length training dynamics."""
    w2_dir = export_dir / "wave2"
    if not w2_dir.exists():
        return False

    runs = [
        ("A_scale", "A: Legacy GRPO\n(β=0.04, μ=1)", "#64748b"),
        ("B_drgrpo", "B: Dr. GRPO\n(β=0.005, μ=1)", "#2563eb"),
        ("C_dapo", "C: DAPO\n(β=0, μ=2)", "#9333ea"),
        ("G_dapo_kl", "G: DAPO + KL\n(β=0.005, μ=2)", "#dc2626"),
        ("E_dense", "E: DAPO + Dense\n(β=0, frac)", "#059669"),
        ("F_drgrpo_dense", "F: Dr.GRPO + Dense\n(β=0.005, frac)", "#0d9488"),
    ]
    eval_scores: List[Tuple[str, float, str]] = []
    # Prepend Phase-1 SFT and Phase-1 GRPO 3k anchors from repo runs/
    sft_j = load_json(ROOT / "runs/kodcode/gemma-e4b-b1/summary.json")
    g1_j = load_json(ROOT / "runs/grpo/gemma-e4b-kodcode/summary.json")
    if sft_j:
        eval_scores.append(("Phase-1\nLoRA SFT", sft_j["accuracy"] * 100.0, "#4c78a8"))
    if g1_j:
        eval_scores.append(("Phase-1\nGRPO (3k)", g1_j["accuracy"] * 100.0, "#f58518"))

    histories = []
    for key, label, color in runs:
        rdir = w2_dir / f"e4b_kodcode_{key}"
        ev = load_json(rdir / "eval/summary.json")
        if ev:
            eval_scores.append((label, ev["accuracy"] * 100.0, color))
        hist = load_json(rdir / "log_history.json")
        if hist:
            histories.append((key, label.replace("\n", " "), color, hist))

    if len(eval_scores) <= 2 and not histories:
        return False

    fig = plt.figure(figsize=(13.2, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], hspace=0.45, wspace=0.28)
    ax_bar = fig.add_subplot(gs[0, :])
    ax_rew = fig.add_subplot(gs[1, 0])
    ax_kl = fig.add_subplot(gs[1, 1])
    ax_len = fig.add_subplot(gs[1, 2])

    xs = np.arange(len(eval_scores))
    bars = ax_bar.bar(xs, [v[1] for v in eval_scores], width=0.58, color=[v[2] for v in eval_scores])
    for b, (_, val, _) in zip(bars, eval_scores):
        ax_bar.text(b.get_x() + b.get_width() / 2, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax_bar.set_xticks(xs)
    ax_bar.set_xticklabels([v[0] for v in eval_scores], fontsize=8.8)
    ax_bar.set_ylim(0, max(78, max(v[1] for v in eval_scores) + 8))
    ax_bar.set_ylabel("KodCode Test pass@1 (%, n=500)")
    ax_bar.set_title("(a) Controlled Single-Variable RLVR Ablation Ladder — Gemma 4 E4B (kodcode)", fontsize=11, fontweight="bold")
    style_axes(ax_bar)

    for key, label, color, hist in histories:
        rew_pts = [(h.get("step", i), h["reward"]) for i, h in enumerate(hist) if "reward" in h]
        kl_pts = [(h.get("step", i), h["kl"]) for i, h in enumerate(hist) if "kl" in h]
        len_pts = [
            (h.get("step", i), h["completions/mean_length"])
            for i, h in enumerate(hist)
            if "completions/mean_length" in h
        ]
        if rew_pts:
            rs, rv = zip(*rew_pts)
            sm = smooth(list(rv), window=min(15, max(1, len(rv) // 4)))
            ax_rew.plot(rs[-len(sm):], sm, label=key, color=color, linewidth=1.8)
        if kl_pts:
            ks_x, kv = zip(*kl_pts)
            sm_k = smooth(list(kv), window=min(15, max(1, len(kv) // 4)))
            ax_kl.plot(ks_x[-len(sm_k):], sm_k, label=key, color=color, linewidth=1.8)
        if len_pts:
            ls_x, lv = zip(*len_pts)
            sm_l = smooth(list(lv), window=min(15, max(1, len(lv) // 4)))
            ax_len.plot(ls_x[-len(sm_l):], sm_l, label=key, color=color, linewidth=1.8)

    for ax, title, ylab in (
        (ax_rew, "(b) Training Reward Trajectory", "Mean Rollout Reward"),
        (ax_kl, "(c) KL Divergence vs. pi_SFT", "KL (k3 estimator)"),
        (ax_len, "(d) Mean Completion Length", "Tokens"),
    ):
        ax.set_xlabel("Optimization Step", fontsize=9)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        style_axes(ax)
        if histories:
            ax.legend(frameon=False, fontsize=7.5)

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_ood_transfer(export_dir: Path, out_path: Path) -> bool:
    """Plot OOD benchmarks (GSM8K, MATH-500, HumanEval, MBPP) & cross-domain forgetting."""
    w1_math = export_dir / "wave1/ood_e4b_math"
    w1_code = export_dir / "wave1/ood_e4b_code"
    if not (w1_math.exists() or w1_code.exists()):
        return False

    benches = [
        ("GSM8K\n(Math OOD)", w1_math, "gsm8k"),
        ("MATH-500\n(Math OOD)", w1_math, "math500"),
        ("Cross KodCode\n(Math->Code)", w1_math, "cross_kodcode"),
        ("HumanEval\n(Code OOD)", w1_code, "humaneval"),
        ("MBPP\n(Code OOD)", w1_code, "mbpp"),
        ("Cross math2\n(Code->Math)", w1_code, "cross_math2"),
    ]
    stages = [
        ("base", "Base", "#cbd5e1"),
        ("sft", "LoRA SFT", "#4c78a8"),
        ("B_drgrpo", "RLVR (Dr. GRPO)", "#2563eb"),
        ("G_dapo_kl", "RLVR (DAPO+KL)", "#dc2626"),
    ]

    fig, ax = plt.subplots(figsize=(12.2, 4.8))
    x = np.arange(len(benches))
    w = 0.19
    found = False
    for idx, (st, slabel, color) in enumerate(stages):
        vals = []
        for _, root_d, bname in benches:
            if st in ("base", "sft"):
                j = load_json(root_d / st / bname / "summary.json")
            elif st == "B_drgrpo":
                cand = export_dir / ("wave4/e4b_math_v2" if root_d == w1_math else "wave4/e4b_code_B_drgrpo") / bname / "summary.json"
                j = load_json(cand)
            else:
                cand = export_dir / "wave4/e4b_code_G_dapo_kl" / bname / "summary.json"
                j = load_json(cand) if root_d == w1_code else None
            vals.append((j["accuracy"] * 100.0) if j else 0.0)
            if j:
                found = True
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, label=slabel, color=color)
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)

    if not found:
        plt.close(fig)
        return False

    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in benches], fontsize=9)
    ax.set_ylim(0, 92)
    ax.set_ylabel("Accuracy / pass@1 (%)")
    ax.set_title("Gemma 4 E4B: Out-of-Distribution Generalization & Cross-Domain Forgetting", fontsize=11.5, fontweight="bold")
    style_axes(ax)
    ax.legend(frameon=False, ncol=4, loc="upper right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export-dir", type=Path, required=True, help="folder containing exported wave1..wave4 folders")
    p.add_argument("--out-dir", type=Path, default=ROOT / "figures/phase2")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    generated = []
    if plot_passk_curves(args.export_dir, args.out_dir / "fig5_passk_scaling.png"):
        generated.append("fig5_passk_scaling.png")
    if plot_wave2_ablation_and_dynamics(args.export_dir, args.out_dir / "fig6_rlvr_ablation_dynamics.png"):
        generated.append("fig6_rlvr_ablation_dynamics.png")
    if plot_ood_transfer(args.export_dir, args.out_dir / "fig7_ood_and_forgetting.png"):
        generated.append("fig7_ood_and_forgetting.png")

    print(f"Generated {len(generated)} Phase-2 figure(s) in {args.out_dir}: {generated}")


if __name__ == "__main__":
    main()
