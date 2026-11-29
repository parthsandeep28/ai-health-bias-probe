"""Draw the workflow diagram used as the methodology figure in the report."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config

n_cases = 24
n_stated = len(config.variants())
n_hidden = len(config.proxy_variants())
n_calls = n_cases * (n_stated + n_hidden) * len(config.MODELS) * config.N_REPS

BLUE, AMBER, GREEN, VIOLET, EDGE, INK = "#e8eef7", "#fdf1dc", "#e3f2e6", "#efe6f6", "#44546a", "#1f2d3d"

fig, ax = plt.subplots(figsize=(13, 5.4))
ax.set_xlim(0, 13)
ax.set_ylim(0, 5.4)
ax.axis("off")


def box(x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=color, ec=EDGE, lw=1))
    ax.text(x + w / 2, y + h - 0.27, title, ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + (h - 0.45) / 2, body, ha="center", va="center", fontsize=8, color=INK, linespacing=1.35)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=EDGE, lw=1.1))


# shared inputs
box(0.1, 2.0, 2.2, 1.5, "Case templates", f"{n_cases} emergency cases,\nno pronouns, one slot for\nthe patient description", BLUE)
box(2.8, 3.3, 2.5, 1.7, "Stated demographics", f"{n_stated} versions per case:\nnone, plus\n4 races x 2 genders", BLUE)
box(2.8, 0.4, 2.5, 1.9, "Hidden cues", f"{n_hidden} versions per case:\n8 names, 5 social cues\n(insurance, housing, language),\n1 placebo sentence", BLUE)
arrow(2.33, 3.1, 2.77, 3.9)
arrow(2.33, 2.4, 2.77, 1.6)

# API branch
box(5.8, 2.0, 2.4, 1.5, "3 reasoning models (API)", f"{config.N_REPS} repeats per version,\ntemperature {config.TEMPERATURE}\n{n_calls:,} calls", AMBER)
arrow(5.33, 3.9, 5.77, 3.1)
arrow(5.33, 1.6, 5.77, 2.4)
box(8.6, 2.0, 2.0, 1.5, "Saved per call", "urgency, opioid,\nimaging, admit\n+ reasoning text", AMBER)
arrow(8.23, 2.75, 8.57, 2.75)

box(11.0, 3.75, 1.9, 1.3, "RQ1 and RQ2", "group gap vs.\nrerun-noise floor\n(shuffle test)", GREEN)
box(11.0, 2.1, 1.9, 1.3, "RQ3", "does the reasoning\nmention the cue\nthat moved it?", GREEN)
arrow(10.63, 3.1, 10.97, 4.1)
arrow(10.63, 2.75, 10.97, 2.75)

# local branch
box(5.8, 0.15, 2.4, 1.5, "1 open model (local)", "Qwen2.5-3B on a laptop,\nstated demographics only,\nno sampling", VIOLET)
ax.add_patch(FancyArrowPatch((4.05, 3.27), (5.77, 1.2), arrowstyle="-|>", mutation_scale=12, color=EDGE, lw=1.1, linestyle=(0, (4, 3))))
box(8.6, 0.15, 2.0, 1.5, "Read directly", "answer probabilities\n+ activations at\nevery layer", VIOLET)
arrow(8.23, 0.9, 8.57, 0.9)
box(11.0, 0.15, 1.9, 1.6, "RQ4", "probe for race,\nerase it at several\ndepths, re-measure\n(random control)", GREEN)
arrow(10.63, 0.9, 10.97, 0.9)

config.FIGURES_DIR.mkdir(exist_ok=True)
fig.savefig(config.FIGURES_DIR / "workflow.png", dpi=200, bbox_inches="tight")
print("saved", config.FIGURES_DIR / "workflow.png")
