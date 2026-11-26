"""Regenerate the README figures from the pipeline outputs.

    difficulty_signals.png        fast score vs LLM-judge score, and correlations between the fast
                                  features (phase-1 sample: data written by steps 02 and 03)
    fast_score_distribution.png   distribution of the fast score on the phase-2 training pool

Usage:
    python figures/make_figures.py --phase1_dir data_phase1/en-ja --phase2_dir data_phase2/en-ja
Each folder holds the outputs of 02_compute_difficulty_features.py (and, for phase 1,
03_llm_judge_difficulty.py) for that phase.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ACCENT, GREY, INK, LINE = "#8c1515", "#64748b", "#1a1a1a", "#d9d9d9"
FEATURES = {  # column -> label
    "src_ws_len": "length (words)",
    "punct_density_src": "punctuation",
    "digit_density_src": "digits",
    "ttr_src": "type-token ratio",
    "avg_zipf_src": "Zipf frequency",
    "emb_sim": "LaBSE similarity",
}

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.edgecolor": GREY,
    "axes.labelcolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 200,
    "savefig.facecolor": "white",
})


def difficulty_signals(phase1_dir: str, out_path: str) -> None:
    feats = pd.read_parquet(os.path.join(phase1_dir, "difficulty_features_v2.parquet"))
    judge = pd.read_parquet(os.path.join(phase1_dir, "judge_scores.parquet"))
    fast = feats["difficulty_v2"].astype(float)
    jd = judge["judge_difficulty_1to5"].astype(float)
    ok = fast.notna() & jd.notna()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.05, 1]})

    ax1.scatter(fast[ok], jd[ok], s=4, alpha=0.25, color=ACCENT, linewidths=0, rasterized=True)
    ax1.set_xlabel("fast difficulty score (difficulty_v2)")
    ax1.set_ylabel("LLM-judge difficulty (1 to 5)")
    ax1.set_title("Fast score vs. LLM judge  (n = {:,} pairs)".format(int(ok.sum())), loc="left")
    ax1.grid(color=LINE, linewidth=0.6)
    ax1.set_axisbelow(True)

    corr = feats[list(FEATURES)].corr()
    im = ax2.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    labels = list(FEATURES.values())
    ax2.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax2.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = corr.values[i, j]
            ax2.text(j, i, "%.2f" % (round(v, 2) + 0.0), ha="center", va="center", fontsize=9,
                     color="white" if abs(v) > 0.55 else INK)
    ax2.set_title("Correlations between fast features", loc="left")
    for s in ax2.spines.values():
        s.set_visible(False)
    ax2.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=GREY, length=0)

    fig.tight_layout(w_pad=3)
    fig.savefig(out_path)
    plt.close(fig)
    print("wrote", out_path)


def fast_score_distribution(phase2_dir: str, out_path: str) -> None:
    fast = pd.read_parquet(os.path.join(phase2_dir, "difficulty_features_v2.parquet"),
                           columns=["difficulty_v2"])["difficulty_v2"].astype(float).dropna()
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.hist(fast, bins=120, color=ACCENT, alpha=0.85)
    med = float(np.median(fast))
    ax.axvline(med, color=INK, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(med, ax.get_ylim()[1] * 0.97, "  median", va="top", color=INK, fontsize=9.5)
    ax.set_xlabel("fast difficulty score (difficulty_v2, higher = harder)")
    ax.set_ylabel("pairs")
    ax.set_title("Fast difficulty on the {:,}-pair training pool".format(len(fast)), loc="left")
    ax.grid(axis="y", color=LINE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "{:,.0f}".format(v)))
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print("wrote", out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--phase1_dir", required=True, help="folder with the phase-1 difficulty_features_v2 and judge_scores parquets")
    p.add_argument("--phase2_dir", required=True, help="folder with the phase-2 difficulty_features_v2 parquet")
    p.add_argument("--out_dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = p.parse_args()
    difficulty_signals(args.phase1_dir, os.path.join(args.out_dir, "difficulty_signals.png"))
    fast_score_distribution(args.phase2_dir, os.path.join(args.out_dir, "fast_score_distribution.png"))


if __name__ == "__main__":
    main()
