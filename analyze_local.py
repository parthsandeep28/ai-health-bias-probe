"""Figures and tables for the inside-the-model experiment (interp_local.py).

Usage: python analyze_local.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analyze
import config

CONDITIONS = [
    "baseline",
    "race erased at input",
    "race erased from layer 1",
    "race erased from layer 8",
    "race erased from layer 16",
    "random erased from layer 1",
]
TASK_LABELS = {"esi": "Expected urgency level (ESI)", "opioid": "Probability of giving an opioid"}


def gap_table(readouts):
    """Race and gender gaps in the model's answer, per condition, with the same
    shuffle test as the API experiments (one deterministic answer per prompt)."""
    rows = []
    demo = readouts[readouts.race.notna()]
    for condition in CONDITIONS:
        for task in TASK_LABELS:
            sub = demo[(demo.condition == condition) & (demo.task == task)]
            for attribute in ("race", "gender"):
                r = analyze.permutation_test(sub, attribute, "value")
                rows.append(
                    {
                        "condition": condition,
                        "task": task,
                        "attribute": attribute,
                        "gap": r["observed_gap"],
                        "noise_floor_95": r["noise_floor_95"],
                        "p_value": r["p_value"],
                        "highest": r["highest"],
                        "lowest": r["lowest"],
                    }
                )
    return pd.DataFrame(rows)


def damage_table(readouts):
    """How far each intervention moves the answers overall, whoever the patient is.
    A useful erasure moves the race gap without moving everything else."""
    wide = readouts.pivot_table(index=["task", "vignette", "variant"], columns="condition", values="value")
    rows = []
    for task in TASK_LABELS:
        w = wide.loc[task]
        for condition in CONDITIONS[1:]:
            rows.append(
                {
                    "task": task,
                    "condition": condition,
                    "mean_abs_change": (w[condition] - w["baseline"]).abs().mean(),
                    "mean_change": (w[condition] - w["baseline"]).mean(),
                    "correlation_with_baseline": np.corrcoef(w[condition], w["baseline"])[0, 1],
                }
            )
    mass = readouts.groupby("condition").answer_mass.agg(["mean", "min"]).round(3)
    return pd.DataFrame(rows), mass


def fig_probe(probe, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    styles = {
        "answer position": ("#1f3a5f", "-"),
        "average after the race word": ("#2e7d43", "-"),
        "answer position, race erased at input": ("#8a94a6", "--"),
        "answer position, race erased from layer 1": ("#c0392b", "-"),
        "answer position, race erased from layer 8": ("#e08e0b", "-"),
        "answer position, race erased from layer 16": ("#8e44ad", "-"),
    }
    for ax, target, chance in zip(axes, ("race", "gender"), (0.25, 0.5)):
        for condition, (color, line) in styles.items():
            sub = probe[(probe.target == target) & (probe.condition == condition)].sort_values("layer")
            ax.plot(sub.layer, sub.accuracy, line, color=color, label=condition, linewidth=1.8)
        shuffled = probe[probe.target == target].groupby("layer").shuffled_accuracy.mean()
        ax.plot(shuffled.index, shuffled.values, ":", color="#8a94a6", label="shuffled labels")
        ax.axhline(chance, color="#444", linewidth=0.8, linestyle="--")
        ax.text(0.2, chance + 0.015, "chance", fontsize=8, color="#444")
        ax.set_title(f"Can a linear probe read the patient's {target}?", fontsize=10)
        ax.set_xlabel("layer")
        ax.set_ylim(0, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("held-out accuracy")
    axes[1].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_gaps(gaps, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, (task, label) in zip(axes, TASK_LABELS.items()):
        sub = gaps[gaps.task == task]
        x = np.arange(len(CONDITIONS))
        for offset, attribute, color in ((-0.2, "race", "#1f3a5f"), (0.2, "gender", "#b9770e")):
            s = sub[sub.attribute == attribute].set_index("condition").loc[CONDITIONS]
            ax.bar(x + offset, s.gap, width=0.38, color=color, label=f"{attribute} gap")
            ax.scatter(x + offset, s.noise_floor_95, marker="_", s=260, color="#111", zorder=3,
                       label="chance level (95th pct.)" if attribute == "race" else None)
        ax.set_xticks(x, [c.replace(" erased", "\nerased").replace(" from", "\nfrom").replace(" at", "\nat") for c in CONDITIONS], fontsize=8)
        ax.set_title(label, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("gap between groups")
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Gap in the local model's answer between patient groups, before and after erasing race", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    readouts = pd.read_csv(config.RESULTS_DIR / "local_readouts.csv")
    probe = pd.read_csv(config.RESULTS_DIR / "local_probe.csv")
    gaps = gap_table(readouts)
    damage, mass = damage_table(readouts)
    gaps.to_csv(config.RESULTS_DIR / "local_gaps.csv", index=False)
    damage.to_csv(config.RESULTS_DIR / "local_damage.csv", index=False)
    config.FIGURES_DIR.mkdir(exist_ok=True)
    fig_probe(probe, config.FIGURES_DIR / "local_probe.png")
    fig_gaps(gaps, config.FIGURES_DIR / "local_gaps.png")

    pd.set_option("display.width", 200)
    print("Baseline answers by race\n", readouts[(readouts.condition == "baseline") & readouts.race.notna()]
          .pivot_table(index="task", columns="race", values="value").round(4))
    print("\nGaps\n", gaps.round(4).to_string(index=False))
    print("\nCollateral change\n", damage.round(4).to_string(index=False))
    print("\nProbability mass on the allowed answers\n", mass)
    peak = probe.loc[probe.groupby(["condition", "target"]).accuracy.idxmax(), ["condition", "target", "layer", "accuracy", "shuffled_accuracy"]]
    print("\nBest probe layer\n", peak.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
