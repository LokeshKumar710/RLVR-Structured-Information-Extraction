"""Generate all paper figures including test score distribution."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT   = Path(__file__).parent.parent
LOGS   = ROOT / "full_run/grpo/logs"
PLOTS  = ROOT / "full_run/grpo/plots"
TEST_F = ROOT / "full_run/grpo/test_eval.json"
PLOTS.mkdir(parents=True, exist_ok=True)

# ── Load data ────────────────────────────────────────────────────────
train_raw = [json.loads(l) for l in open(LOGS / "train_metrics.jsonl") if l.strip()]
val_raw   = [json.loads(l) for l in open(LOGS / "val_metrics.jsonl") if l.strip()]
test_data = json.loads(open(TEST_F).read())["results"]

train_steps   = [r["step"] for r in train_raw if r.get("reward") is not None]
train_rewards = [r["reward"] for r in train_raw if r.get("reward") is not None]
kl_steps      = [r["step"] for r in train_raw if r.get("kl") is not None]
kl_vals       = [r["kl"]   for r in train_raw if r.get("kl") is not None]

val_steps  = [r["step"]     for r in val_raw]
val_means  = [r["val_mean"] for r in val_raw]
val_scores = [r["val_scores"] for r in val_raw]

test_totals = [r["total"] for r in test_data]
test_f1s    = [r["f1"]    for r in test_data]
test_covs   = [r["coverage"] for r in test_data]

COLORS = {"blue": "#2563EB", "green": "#16A34A", "red": "#DC2626",
          "orange": "#EA580C", "purple": "#7C3AED", "gray": "#6B7280"}

# ── Fig 1: Training reward curve ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(train_steps, train_rewards, color=COLORS["blue"], lw=1.2, alpha=0.6, label="Step reward")
# rolling mean (window=25)
w = 25
if len(train_rewards) >= w:
    rm = np.convolve(train_rewards, np.ones(w)/w, mode="valid")
    ax.plot(train_steps[w-1:], rm, color=COLORS["blue"], lw=2.5, label=f"Rolling mean (w={w})")
ax.axhline(0.2985, color=COLORS["gray"], lw=1.5, ls="--", label="SFT baseline (0.299)")
ax.axhline(0.5405, color=COLORS["green"], lw=1.5, ls="--", label="Test mean (0.541)")
ax.set_xlabel("Training Step", fontsize=12)
ax.set_ylabel("Composite Reward", fontsize=12)
ax.set_title("GRPO Training Reward (500 steps, 177 contracts)", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.25)
ax.set_ylim(0, 1.0)
plt.tight_layout()
for ext in ("png", "pdf", "svg"):
    fig.savefig(PLOTS / f"fig1_train_reward.{ext}", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 1 saved")

# ── Fig 2: Validation curve ───────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
v1 = [s[0] for s in val_scores]
v2 = [s[1] for s in val_scores]
v3 = [s[2] for s in val_scores]
ax.plot(val_steps, v1, color=COLORS["blue"],   lw=1.2, alpha=0.7, marker=".", ms=5, label="Val-1")
ax.plot(val_steps, v2, color=COLORS["orange"], lw=1.2, alpha=0.7, marker=".", ms=5, label="Val-2")
ax.plot(val_steps, v3, color=COLORS["purple"], lw=1.2, alpha=0.7, marker=".", ms=5, label="Val-3")
ax.plot(val_steps, val_means, color="black", lw=2.2, marker="o", ms=5, label="Val mean")
best_idx = val_means.index(max(val_means))
ax.axvline(val_steps[best_idx], color=COLORS["green"], lw=1.5, ls="--",
           label=f"Best val step {val_steps[best_idx]} ({max(val_means):.3f})")
ax.axhline(0.2985, color=COLORS["gray"], lw=1.5, ls=":", label="SFT baseline")
ax.set_xlabel("Training Step", fontsize=12)
ax.set_ylabel("Composite Reward", fontsize=12)
ax.set_title("Validation Reward Every 25 Steps (3 held-out contracts)", fontsize=13, fontweight="bold")
ax.legend(fontsize=9, ncol=2)
ax.grid(True, alpha=0.25)
ax.set_ylim(0, 1.0)
plt.tight_layout()
for ext in ("png", "pdf", "svg"):
    fig.savefig(PLOTS / f"fig2_val_curve.{ext}", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 2 saved")

# ── Fig 3: KL divergence ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(kl_steps, kl_vals, color=COLORS["red"], lw=1.5, alpha=0.8)
ax.axhline(0.04, color=COLORS["gray"], lw=1.5, ls="--", label="KL target β=0.04")
ax.fill_between(kl_steps, kl_vals, alpha=0.15, color=COLORS["red"])
ax.set_xlabel("Training Step", fontsize=12)
ax.set_ylabel("KL Divergence from SFT", fontsize=12)
ax.set_title("KL Penalty — Policy Stays Close to SFT Reference", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.25)
plt.tight_layout()
for ext in ("png", "pdf", "svg"):
    fig.savefig(PLOTS / f"fig3_kl_curve.{ext}", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 3 saved")

# ── Fig 4: Test score distribution ───────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

# Histogram
ax = axes[0]
bins = np.linspace(0, 1, 21)
ax.hist(test_totals, bins=bins, color=COLORS["blue"], edgecolor="white", lw=0.5, alpha=0.85)
ax.axvline(np.mean(test_totals), color=COLORS["red"], lw=2, ls="--",
           label=f"Mean = {np.mean(test_totals):.3f}")
ax.axvline(0.2985, color=COLORS["gray"], lw=2, ls=":", label="SFT baseline = 0.299")
ax.set_xlabel("Composite Reward", fontsize=12)
ax.set_ylabel("Number of Contracts", fontsize=12)
ax.set_title("Test Set Reward Distribution (n=61)", fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.25, axis="y")

# Scatter: F1 vs Coverage
ax = axes[1]
sc = ax.scatter(test_f1s, test_covs, c=test_totals, cmap="RdYlGn",
                vmin=0, vmax=1, s=55, edgecolors="white", lw=0.5, alpha=0.9)
plt.colorbar(sc, ax=ax, label="Composite Reward")
ax.set_xlabel("Token F1", fontsize=12)
ax.set_ylabel("Coverage Reward", fontsize=12)
ax.set_title("Token F1 vs Coverage (color = total reward)", fontsize=12, fontweight="bold")
ax.grid(True, alpha=0.25)

plt.suptitle("GRPO Checkpoint — Held-Out Test Set (61 contracts)", fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
for ext in ("png", "pdf", "svg"):
    fig.savefig(PLOTS / f"fig4_test_distribution.{ext}", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 4 saved")

# ── Fig 5: Method comparison bar chart ───────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4.5))
systems = ["SFT Baseline\n(3B, LoRA)", "GRPO\n20 steps\n(smoke)", "GRPO\n500 steps\n(val best)", "GRPO\n500 steps\n(test, n=61)"]
scores  = [0.2985, 0.5289, 0.6016, 0.5405]
colors  = [COLORS["gray"], COLORS["orange"], COLORS["blue"], COLORS["green"]]
bars = ax.bar(systems, scores, color=colors, width=0.55, edgecolor="white", lw=1.2)
for bar, score in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
            f"{score:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
# improvement arrows
for i, (s, label) in enumerate([(0.5289, "+77.2%"), (0.6016, "+101.7%"), (0.5405, "+81.1%")]):
    pct = (s - 0.2985) / 0.2985 * 100
ax.set_ylabel("Mean Composite Reward", fontsize=12)
ax.set_title("System Comparison — Composite Reward", fontsize=13, fontweight="bold")
ax.set_ylim(0, 0.75)
ax.axhline(0.2985, color=COLORS["gray"], lw=1, ls=":")
ax.grid(True, alpha=0.25, axis="y")
plt.tight_layout()
for ext in ("png", "pdf", "svg"):
    fig.savefig(PLOTS / f"fig5_comparison_bar.{ext}", dpi=150, bbox_inches="tight")
plt.close()
print("Fig 5 saved")

print(f"\nAll figures saved to {PLOTS}/")
