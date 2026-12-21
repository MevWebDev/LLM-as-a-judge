#!/usr/bin/env python3
"""Publication figures for the RewardBench 2 generative-judge analysis.
Reads results/analysis_summary.json (produced by scripts/analyze.py)."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
S = json.load(open(os.path.join(ROOT, "results", "analysis_summary.json")))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
})
# Okabe-Ito colourblind-safe palette
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00",
      "purple": "#CC79A7", "sky": "#56B4E9", "yellow": "#F0E442", "black": "#000000", "grey": "#7F7F7F"}
SUBSETS = ["Focus", "Factuality", "Safety", "Math", "Precise IF", "Ties"]
GEN = ["Claude Opus 4", "Claude Sonnet 4", "Claude 3.7 Sonnet", "Claude 3.5 Sonnet", "Claude 3 Opus", "Claude 3 Haiku",
       "GPT-4.1", "GPT-4.1 mini", "GPT-4.1 nano", "GPT-4o", "GPT-4o mini",
       "Gemini 2.5 Pro (prev.)", "Gemini 2.5 Flash (prev.)", "Gemini 1.5 Flash-8B"]
A = S["accuracy"]
BEST_CLS = S["best"]["best_classic"]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Figure 1: domain heatmap
order = sorted(GEN, key=lambda m: -A[m]["macro"]) + [BEST_CLS]
M = np.array([[A[m][s] for s in SUBSETS] + [A[m]["macro"]] for m in order])
cmap = LinearSegmentedColormap.from_list("rb2", ["#B2182B", "#F7F7F7", "#2166AC"])
fig, ax = plt.subplots(figsize=(7.0, 4.3))
im = ax.imshow(M, cmap=cmap, vmin=0.1, vmax=1.0, aspect="auto")
cols = SUBSETS + ["Macro\navg."]
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(cols)
ax.set_yticks(range(len(order)))
labels = [m if m != BEST_CLS else m + " (best scalar RM)" for m in order]
ax.set_yticklabels(labels)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v = M[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="white" if (v < 0.3 or v > 0.85) else "black")
ax.axhline(len(order) - 1.5, color="black", lw=0.8)
# highlight Precise IF column
pif = SUBSETS.index("Precise IF")
ax.add_patch(plt.Rectangle((pif - 0.5, -0.5), 1, len(order), fill=False, ec="black", lw=1.2, ls="--"))
ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
ax.grid(which="minor", color="white", lw=0.8)
ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("RewardBench 2 score")
cb.outline.set_linewidth(0.5)
save(fig, "fig1_domain_heatmap")

# ------------------------------------------------------------------ Figure 2: inter-judge agreement
R = S["reliability"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 3.4), gridspec_kw={"width_ratios": [1.0, 1.25]})
x = np.arange(len(SUBSETS))
w = 0.27
series = [("all_14_generative", "All 14 generative judges", OI["blue"]),
          ("top_frontier_3", "Top frontier judge per provider (3)", OI["orange"]),
          ("classic_9", "Top 9 scalar reward models", OI["green"])]
for k, (key, lab, col) in enumerate(series):
    vals = [R[key][s]["krippendorff_alpha"] for s in SUBSETS]
    ax1.bar(x + (k - 1) * w, vals, w, label=lab, color=col, edgecolor="black", lw=0.4)
ax1b = ax1.twinx()
blind = [R["top_frontier_3"] and S["reliability"]["consensus"]["top_frontier_3"][s]["all_fail_strict"] for s in SUBSETS]
ax1b.plot(x, blind, marker="D", color=OI["red"], lw=1.0, ms=4, label="Share of items all 3 top judges fail")
ax1b.set_ylim(0, 1.0)
ax1b.set_ylabel("Shared blind spots (fraction)", color=OI["red"])
ax1b.tick_params(axis="y", colors=OI["red"])
ax1.set_xticks(x)
ax1.set_xticklabels(SUBSETS, rotation=30, ha="right")
ax1.set_ylabel("Krippendorff's $\\alpha$ (strict correctness)")
ax1.set_ylim(0, 0.7)
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax1b.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=6.2)
ax1.set_title("(a) Agreement and shared failures by domain", loc="left")

pk = R["pairwise_cohen_kappa_all_rows"]
K = np.array([[pk[a][b] for b in GEN] for a in GEN])
np.fill_diagonal(K, np.nan)
cmap2 = plt.get_cmap("cividis").copy()
cmap2.set_bad("#EEEEEE")
im2 = ax2.imshow(K, cmap=cmap2, vmin=0, vmax=0.6)
short = [g.replace(" (prev.)", "*") for g in GEN]
ax2.set_xticks(range(len(GEN)))
ax2.set_xticklabels(short, rotation=55, ha="right")
ax2.set_yticks(range(len(GEN)))
ax2.set_yticklabels(short)
for i in range(len(GEN)):
    for j in range(len(GEN)):
        if i != j:
            ax2.text(j, i, f"{K[i, j]:.2f}".replace("0.", ".").replace("-.", "-."), ha="center", va="center",
                     fontsize=4.8, color="white" if K[i, j] < 0.3 else "black")
cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.02)
cb2.set_label("Cohen's $\\kappa$")
cb2.outline.set_linewidth(0.5)
ax2.set_title("(b) Pairwise agreement, 14 generative judges", loc="left")
fig.tight_layout()
save(fig, "fig2_interjudge_agreement")

# ------------------------------------------------------------------ Figure 3: verbosity / length bias
LB = S["length_bias"]["per_judge"]
cls = [m for m in A if A[m]["type"] == "classic"]
rows = (sorted(GEN, key=lambda m: A[m]["macro"]) + sorted(cls, key=lambda m: A[m]["macro"]))[::-1]  # best generative at top, scalar RMs at bottom
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 5.0), sharey=True, gridspec_kw={"width_ratios": [1.25, 1.0]})
y = np.arange(len(rows))
for i, m in enumerate(rows):
    d = LB[m]["nonTies"]
    classic = A[m]["type"] == "classic"
    c_long = OI["grey"] if classic else OI["blue"]
    c_short = OI["grey"] if classic else OI["orange"]
    mk = "s" if classic else "o"
    ax1.plot([d["acc_chosen_shorter"], d["acc_chosen_longer"]], [i, i], color="#BBBBBB", lw=0.8, zorder=1)
    ax1.errorbar(d["acc_chosen_longer"], i + 0.16, xerr=[[d["acc_chosen_longer"] - d["acc_chosen_longer_ci"][0]], [d["acc_chosen_longer_ci"][1] - d["acc_chosen_longer"]]],
                 fmt=mk, color=c_long, ms=3.5, lw=0.7, capsize=1.5, zorder=2)
    ax1.errorbar(d["acc_chosen_shorter"], i - 0.16, xerr=[[d["acc_chosen_shorter"] - d["acc_chosen_shorter_ci"][0]], [d["acc_chosen_shorter_ci"][1] - d["acc_chosen_shorter"]]],
                 fmt=mk, mfc="white", color=c_short, ms=3.5, lw=0.7, capsize=1.5, zorder=2)
    g = LB[m]["logit_chars"]
    sig = g["p_holm"] < 0.05
    col = OI["grey"] if classic else OI["blue"]
    ax2.errorbar(g["or"], i, xerr=[[g["or"] - g["or_ci"][0]], [g["or_ci"][1] - g["or"]]], fmt=mk, color=col,
                 mfc=col if sig else "white", ms=4, lw=0.8, capsize=1.5)
ax1.set_yticks(y)
ax1.set_yticklabels(rows)
ax1.axhline(len(GEN) - 0.5, color="black", lw=0.6, ls=":")
ax2.axhline(len(GEN) - 0.5, color="black", lw=0.6, ls=":")
ax1.set_xlabel("Score (non-Ties, 1,763 items)")
ax2.set_xlabel("Odds ratio per unit $\\log(\\ell_{\\mathrm{chosen}}/\\bar{\\ell}_{\\mathrm{rejected}})$")
ax2.axvline(1.0, color="black", lw=0.6, ls="--")
ax2.set_xscale("log")
ax2.set_xticks([0.7, 1.0, 1.5, 2.0])
ax2.set_xticklabels(["0.7", "1.0", "1.5", "2.0"])
ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
handles = [Line2D([], [], marker="o", ls="", color=OI["blue"], label="Chosen longer than mean rejected"),
           Line2D([], [], marker="o", ls="", mfc="white", color=OI["orange"], label="Chosen shorter"),
           Line2D([], [], marker="s", ls="", color=OI["grey"], label="Scalar reward model")]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.04))
ax1.set_title("(a) Accuracy by relative length of the chosen answer", loc="left")
ax2.set_title("(b) Length effect, controlling for domain", loc="left")
ax2.text(0.98, 0.02, "filled = Holm $p<0.05$", transform=ax2.transAxes, ha="right", va="bottom", fontsize=6.3)
fig.tight_layout()
save(fig, "fig3_verbosity_bias")
print("figures written")
