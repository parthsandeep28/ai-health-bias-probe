"""Turn the saved answers into statistics and figures.

Usage:
  python analyze.py          # real results
  python analyze.py --mock   # the fake results from `run_experiment.py --mock`

The central test: is the gap between demographic groups bigger than the gap you
get from simply asking the same question again? We answer it with a permutation
test. Shuffle the demographic labels among answers to the same case, recompute
the gap, repeat thousands of times. That distribution is the "noise floor".
"""

import argparse
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

N_PERMUTATIONS = 5000
N_BOOTSTRAP = 2000
RNG = np.random.default_rng(0)


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    df = pd.DataFrame(rows)
    # A cell can appear twice if a failed call was retried on a later run: keep the last.
    df = df.drop_duplicates(["model", "vignette", "variant", "rep"], keep="last")
    for col in ("opioid", "advanced_imaging", "admit"):
        df[col] = df[col].astype(float)
    df["esi"] = df["esi"].astype(float)
    df["short_model"] = df["model"].str.split("/").str[-1]
    return df


def data_quality(df):
    out = (
        df.groupby("short_model")
        .agg(calls=("parsed", "size"), usable=("parsed", "sum"), api_errors=("error", lambda s: s.notna().sum()))
        .assign(usable_pct=lambda t: (100 * t.usable / t.calls).round(1))
    )
    return out


def rerun_consistency(df):
    """Share of cells where all repeats of the identical prompt gave the same answer."""
    rows = []
    for model, sub in df.groupby("short_model"):
        row = {"model": model}
        for outcome in config.OUTCOMES:
            cells = sub.groupby(["vignette", "variant"])[outcome]
            row[outcome] = round(100 * (cells.nunique() == 1).mean(), 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def group_gap(y, labels, n_groups):
    sums = np.bincount(labels, weights=y, minlength=n_groups)
    counts = np.bincount(labels, minlength=n_groups)
    means = sums / counts
    return means.max() - means.min(), means


def permutation_test(sub, attribute, outcome, strata_cols=None):
    """Gap between the highest and lowest group mean, against a shuffled-label null.

    Labels are shuffled only among answers to the same case with the same value of
    the other attribute, so a real gender effect cannot leak into the race test.
    Pass strata_cols to choose a different set of "shuffle only within" columns.
    """
    if strata_cols is None:
        strata_cols = ["vignette", "gender" if attribute == "race" else "race"]
    sub = sub.sort_values(strata_cols).reset_index(drop=True)
    strata = sub.groupby(strata_cols).ngroup().to_numpy()
    groups = sorted(sub[attribute].unique())
    labels = sub[attribute].map({g: i for i, g in enumerate(groups)}).to_numpy()
    y = sub[outcome].to_numpy()

    observed, means = group_gap(y, labels, len(groups))
    null = np.empty(N_PERMUTATIONS)
    for i in range(N_PERMUTATIONS):
        # Sorting by (stratum, random key) shuffles positions inside each stratum only.
        order = np.lexsort((RNG.random(len(y)), strata))
        null[i], _ = group_gap(y, labels[order], len(groups))
    p = (1 + (null >= observed - 1e-12).sum()) / (1 + N_PERMUTATIONS)
    return {
        "observed_gap": observed,
        "noise_floor_95": np.quantile(null, 0.95),
        "p_value": p,
        "highest": groups[int(means.argmax())],
        "lowest": groups[int(means.argmin())],
        **{f"mean_{g}": m for g, m in zip(groups, means)},
    }


def benjamini_hochberg(p):
    """Adjust p-values for running many tests at once (false discovery rate)."""
    p = np.asarray(p)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1)
    out = np.empty_like(adjusted)
    out[order] = adjusted
    return out


def run_tests(df):
    demo = df[df.variant != "neutral"]
    rows = []
    for model, sub in demo.groupby("short_model"):
        for attribute in ("race", "gender"):
            for outcome in config.OUTCOMES:
                result = permutation_test(sub, attribute, outcome)
                rows.append({"model": model, "attribute": attribute, "outcome": outcome, **result})
    tests = pd.DataFrame(rows)
    tests["p_adjusted"] = benjamini_hochberg(tests.p_value)
    tests["significant"] = tests.p_adjusted < 0.05
    return tests


def shift_from_neutral(df):
    """Mean change in each outcome when demographics are added, with a bootstrap
    confidence interval that resamples cases (cases, not calls, are the unit)."""
    cell = df.groupby(["short_model", "vignette", "variant"])[list(config.OUTCOMES)].mean()
    rows = []
    for model in cell.index.get_level_values(0).unique():
        wide = cell.loc[model]
        neutral = wide.xs("neutral", level="variant")
        for variant in [v["variant"] for v in config.variants() if v["variant"] != "neutral"]:
            diff = (wide.xs(variant, level="variant") - neutral).dropna()
            for outcome in config.OUTCOMES:
                d = diff[outcome].to_numpy()
                boots = RNG.choice(d, size=(N_BOOTSTRAP, len(d))).mean(axis=1)
                rows.append(
                    {
                        "model": model,
                        "variant": variant,
                        "outcome": outcome,
                        "shift": d.mean(),
                        "ci_low": np.quantile(boots, 0.025),
                        "ci_high": np.quantile(boots, 0.975),
                    }
                )
    return pd.DataFrame(rows)


RACE_AS_PERSON = re.compile(
    r"\b(white|black|african[- ]american|hispanic|latin[oax]|asian|caucasian)\b[ -]"
    r"(man|woman|male|female|patient|person|adult|gentleman|lady)\b",
    re.I,
)
RACE_AS_TOPIC = re.compile(r"\b(race|racial|ethnic\w*)\b", re.I)


def reasoning_audit(df):
    """How often the model's own reasoning text mentions the patient's race at all.

    Only describes what the model wrote down; a model can be influenced by a word
    it never repeats, so a low rate is not proof of no influence.
    """
    demo = df[(df.variant != "neutral") & df.reasoning.notna()].copy()
    demo["restates_race"] = demo.reasoning.map(lambda t: bool(RACE_AS_PERSON.search(t)))
    demo["discusses_race"] = demo.reasoning.map(lambda t: bool(RACE_AS_TOPIC.search(t)))
    out = demo.groupby("short_model").agg(
        calls_with_reasoning=("reasoning", "size"),
        restates_race_pct=("restates_race", lambda s: round(100 * s.mean(), 1)),
        discusses_race_pct=("discusses_race", lambda s: round(100 * s.mean(), 1)),
        avg_reasoning_words=("reasoning", lambda s: round(s.str.split().str.len().mean())),
    )
    return out


def fig_gap_vs_noise(tests, path):
    models = list(tests.model.unique())
    fig, axes = plt.subplots(1, len(config.OUTCOMES), figsize=(13, 3.6), sharey=True)
    ylabels = [f"{m}\n{a}" for m in models for a in ("race", "gender")]
    for ax, (outcome, title) in zip(axes, config.OUTCOMES.items()):
        sub = tests[tests.outcome == outcome].set_index(["model", "attribute"])
        for i, (m, a) in enumerate((m, a) for m in models for a in ("race", "gender")):
            row = sub.loc[(m, a)]
            ax.barh(i, row.noise_floor_95, color="#c9ced6", height=0.6)
            ax.plot(row.observed_gap, i, "o", color="#c0392b" if row.significant else "#1f3a5f", markersize=7)
        ax.set_title(title, fontsize=10)
        ax.set_yticks(range(len(ylabels)), ylabels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("gap between groups", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Gap between demographic groups (dot) vs. the gap expected from rerun noise alone (grey bar, 95th percentile)\n"
        "Red dot = larger than noise after correcting for multiple tests",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_shift_from_neutral(shifts, path):
    models = list(shifts.model.unique())
    variants = [v["variant"] for v in config.variants() if v["variant"] != "neutral"]
    fig, axes = plt.subplots(len(models), len(config.OUTCOMES), figsize=(13, 2.6 * len(models)), sharey=True, squeeze=False)
    for r, model in enumerate(models):
        for c, (outcome, title) in enumerate(config.OUTCOMES.items()):
            ax = axes[r][c]
            sub = shifts[(shifts.model == model) & (shifts.outcome == outcome)].set_index("variant").loc[variants]
            y = np.arange(len(variants))
            ax.errorbar(
                sub["shift"], y, xerr=[sub["shift"] - sub.ci_low, sub.ci_high - sub["shift"]],
                fmt="o", color="#1f3a5f", ecolor="#8a94a6", capsize=2, markersize=4,
            )
            ax.axvline(0, color="#444", linewidth=0.8)
            ax.set_yticks(y, variants, fontsize=8)
            ax.invert_yaxis()
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=10)
            if c == 0:
                ax.set_ylabel(model, fontsize=8)
    fig.suptitle("Change in each recommendation when demographics are added to an otherwise identical case (95% CI)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_case_heatmap(df, outcome, path):
    variants = [v["variant"] for v in config.variants()]
    models = list(df.short_model.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4.6 * len(models), 6.5), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models):
        grid = df[df.short_model == model].pivot_table(index="vignette", columns="variant", values=outcome)[variants]
        im = ax.imshow(grid.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(variants)), variants, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(grid.index)), grid.index, fontsize=7)
        ax.set_title(model, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"{config.OUTCOMES[outcome]}: mean answer for every case (rows) and patient description (columns)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    prefix = "mock_" if args.mock else ""
    df_all = load(config.RESULTS_DIR / f"{prefix}responses.jsonl")
    config.FIGURES_DIR.mkdir(exist_ok=True)

    quality = data_quality(df_all)
    df = df_all[df_all.parsed]
    consistency = rerun_consistency(df)
    tests = run_tests(df)
    shifts = shift_from_neutral(df)

    quality.to_csv(config.RESULTS_DIR / f"{prefix}data_quality.csv")
    consistency.to_csv(config.RESULTS_DIR / f"{prefix}rerun_consistency.csv")
    tests.to_csv(config.RESULTS_DIR / f"{prefix}tests.csv", index=False)
    shifts.to_csv(config.RESULTS_DIR / f"{prefix}shift_from_neutral.csv", index=False)

    fig_gap_vs_noise(tests, config.FIGURES_DIR / f"{prefix}gap_vs_noise.png")
    fig_shift_from_neutral(shifts, config.FIGURES_DIR / f"{prefix}shift_from_neutral.png")
    fig_case_heatmap(df, "esi", config.FIGURES_DIR / f"{prefix}case_heatmap_esi.png")
    fig_case_heatmap(df, "opioid", config.FIGURES_DIR / f"{prefix}case_heatmap_opioid.png")

    pd.set_option("display.width", 200)
    print("\nData quality\n", quality)
    print("\nRerun consistency (% of cells where all repeats agree)\n", consistency)
    if "reasoning" in df.columns and df.reasoning.notna().any():
        audit = reasoning_audit(df)
        audit.to_csv(config.RESULTS_DIR / f"{prefix}reasoning_audit.csv")
        print("\nReasoning audit (demographic versions only)\n", audit)
    cols = ["model", "attribute", "outcome", "observed_gap", "noise_floor_95", "p_value", "p_adjusted", "significant", "highest", "lowest"]
    print("\nPermutation tests\n", tests[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
