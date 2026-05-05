"""
Post-GRPO analysis: extract reward and KL trajectories from training logs,
generate plots, and print a proper summary.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOGS_PATH = Path("smoke_test/grpo/logs/train_metrics.jsonl")
PLOTS_DIR = Path("smoke_test/grpo/plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Load all log entries
records = []
with open(LOGS_PATH) as f:
    for line in f:
        r = json.loads(line)
        records.append(r)

print(f"Loaded {len(records)} log entries")

# Extract per-step metrics
def get_field(records, key):
    """Pull a numeric field from each record, handling string-encoded values."""
    out = []
    for r in records:
        if key in r:
            try:
                out.append((r.get("step", 0), float(r[key])))
            except (TypeError, ValueError):
                continue
    return out

reward_track  = get_field(records, "rewards/reward_fn/mean")
reward_std    = get_field(records, "rewards/reward_fn/std")
kl_track      = get_field(records, "kl")
loss_track    = get_field(records, "loss")
entropy_track = get_field(records, "entropy")
length_track  = get_field(records, "completions/mean_length")

print()
print("=" * 60)
print("GRPO SMOKE TEST — TRUE SUMMARY")
print("=" * 60)

if reward_track:
    rewards = [v for _, v in reward_track]
    print(f"\nReward trajectory ({len(rewards)} measurements):")
    print(f"  First:   {rewards[0]:.4f}")
    print(f"  Last:    {rewards[-1]:.4f}")
    print(f"  Mean:    {sum(rewards)/len(rewards):.4f}")
    print(f"  Min:     {min(rewards):.4f}")
    print(f"  Max:     {max(rewards):.4f}")
    print(f"  Trend:   {'CLIMBING ✓' if rewards[-1] > rewards[0] else 'flat or declining'}")

if kl_track:
    kls = [v for _, v in kl_track]
    print(f"\nKL divergence ({len(kls)} measurements):")
    print(f"  First:   {kls[0]:.4f}")
    print(f"  Last:    {kls[-1]:.4f}")
    print(f"  Max:     {max(kls):.4f}")
    print(f"  Status:  {'HEALTHY (< 1.0)' if max(kls) < 1.0 else 'DRIFTING (> 1.0)'}")

if loss_track:
    losses = [v for _, v in loss_track]
    print(f"\nLoss trajectory ({len(losses)} steps):")
    print(f"  First:   {losses[0]:.4f}")
    print(f"  Last:    {losses[-1]:.4f}")
    print(f"  Negative loss steps: {sum(1 for l in losses if l < 0)}/{len(losses)}")
    print(f"  (negative loss is good in GRPO — means policy is updating toward higher rewards)")

if length_track:
    lengths = [v for _, v in length_track]
    print(f"\nCompletion lengths:")
    print(f"  Mean:    {sum(lengths)/len(lengths):.0f} tokens")
    print(f"  Final:   {lengths[-1]:.0f} tokens")

# Generate plots
print("\nGenerating plots...")

if reward_track:
    steps_r = [s for s, _ in reward_track]
    rewards = [v for _, v in reward_track]
    plt.figure(figsize=(8, 5))
    plt.plot(steps_r, rewards, "b-", linewidth=1.8, marker="o", markersize=5)
    plt.xlabel("GRPO Step")
    plt.ylabel("Mean Reward (group average)")
    plt.title("GRPO Reward Trajectory (Smoke Test)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    for ext in ("png", "pdf", "svg"):
        plt.savefig(PLOTS_DIR / f"reward_curve.{ext}", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {PLOTS_DIR}/reward_curve.png")

if kl_track:
    steps_k = [s for s, _ in kl_track]
    kls = [v for _, v in kl_track]
    plt.figure(figsize=(8, 5))
    plt.plot(steps_k, kls, "r-", linewidth=1.5, marker="o", markersize=4)
    plt.axhline(y=1.0, color="orange", linestyle="--", alpha=0.5, label="Drift threshold")
    plt.xlabel("GRPO Step")
    plt.ylabel("KL Divergence from SFT Reference")
    plt.title("Policy Drift (KL) During GRPO")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    for ext in ("png", "pdf", "svg"):
        plt.savefig(PLOTS_DIR / f"kl_curve.{ext}", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {PLOTS_DIR}/kl_curve.png")

# Combined dashboard
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
if reward_track:
    s, v = zip(*reward_track)
    axes[0, 0].plot(s, v, "b-", marker="o", markersize=4)
    axes[0, 0].set_title("Reward")
    axes[0, 0].grid(True, alpha=0.3)
if kl_track:
    s, v = zip(*kl_track)
    axes[0, 1].plot(s, v, "r-", marker="o", markersize=4)
    axes[0, 1].set_title("KL Divergence")
    axes[0, 1].grid(True, alpha=0.3)
if loss_track:
    s, v = zip(*loss_track)
    axes[1, 0].plot(s, v, "g-", marker="o", markersize=4)
    axes[1, 0].set_title("Loss (negative is good in GRPO)")
    axes[1, 0].axhline(y=0, color="black", linewidth=0.5)
    axes[1, 0].grid(True, alpha=0.3)
if length_track:
    s, v = zip(*length_track)
    axes[1, 1].plot(s, v, "m-", marker="o", markersize=4)
    axes[1, 1].set_title("Mean Completion Length")
    axes[1, 1].grid(True, alpha=0.3)

for ax in axes.flat:
    ax.set_xlabel("Step")
plt.tight_layout()
for ext in ("png", "pdf", "svg"):
    plt.savefig(PLOTS_DIR / f"dashboard.{ext}", dpi=150, bbox_inches="tight")
plt.close()
print(f"  ✓ {PLOTS_DIR}/dashboard.png")

# Save summary JSON
summary = {
    "n_log_entries": len(records),
    "reward_first": float(rewards[0]) if reward_track else None,
    "reward_last":  float(rewards[-1]) if reward_track else None,
    "reward_mean":  float(sum(rewards)/len(rewards)) if reward_track else None,
    "kl_first":     float(kls[0]) if kl_track else None,
    "kl_last":      float(kls[-1]) if kl_track else None,
    "kl_max":       float(max(kls)) if kl_track else None,
    "n_negative_loss_steps": sum(1 for _, l in loss_track if l < 0),
    "completion_length_mean": float(sum(lengths)/len(lengths)) if length_track else None,
}

with open(Path("smoke_test/grpo/summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n✓ Summary saved to smoke_test/grpo/summary.json")
