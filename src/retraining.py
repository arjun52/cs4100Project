"""Experiment 4 (H4): retraining strategies and adaptive thresholds.

Every strategy produces an out-of-sample score for each step k in 30..49 from
a model that only saw labels from steps < k:

    static      fit once on 1-29 (for steps 30-34) / 1-34 (for steps 35-49)
    expanding   refit on steps 1..k-1 before predicting step k
    sliding_W   refit on the most recent W steps, k-W..k-1
    recency     expanding window, sample weights 0.5 ** ((k-1-t) / half_life)

Each strategy is then combined with three thresholding rules:

    0.5         fixed default threshold
    val-tuned   tuned once on the strategy's own scores for steps 30-34, then fixed
    adaptive    re-tuned before each step k on the strategy's own scores for the
                last V labeled steps (k-V..k-1); keeps the previous threshold if
                that window has no illicit transactions

Steps 30-34 are only used for threshold selection; all reported numbers are on
test steps 35-49.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import report
from data import ALL_FEATURES, SHIFT_STEP, TEST_STEPS, VAL_STEPS, by_steps
from evaluation import best_f1_threshold, per_step, prf
from models import MODEL_LABELS, train_and_score

SLIDING_WINDOWS = [5, 10]
HALF_LIFE = 5
ADAPT_WINDOW = 5
SCORE_STEPS = VAL_STEPS + TEST_STEPS

STRATEGY_LABELS = {"static": "static", "expanding": "expanding window",
                   "sliding_5": "sliding window (W=5)",
                   "sliding_10": "sliding window (W=10)",
                   "recency": f"recency-weighted (half-life {HALF_LIFE})"}


def training_set(df, strategy, k):
    if strategy == "static":
        hi = VAL_STEPS[0] - 1 if k in VAL_STEPS else TEST_STEPS[0] - 1
        return df[df["time_step"] <= hi], None
    if strategy.startswith("sliding_"):
        w = int(strategy.split("_")[1])
        return df[(df["time_step"] >= k - w) & (df["time_step"] < k)], None
    prior = df[df["time_step"] < k]
    if strategy == "expanding":
        return prior, None
    if strategy == "recency":
        return prior, 0.5 ** ((k - 1 - prior["time_step"].to_numpy()) / HALF_LIFE)
    raise ValueError(strategy)


def oos_scores(df, model, strategy):
    """Out-of-sample scores for steps 30..49, in df row order of those steps."""
    out = by_steps(df, SCORE_STEPS)[["time_step", "y"]].copy()
    out["score"] = np.nan
    if strategy == "static":  # two fits cover all steps
        for steps in (VAL_STEPS, TEST_STEPS):
            train, _ = training_set(df, strategy, steps[0])
            target = by_steps(df, steps)
            _, s = train_and_score(model, train, target, ALL_FEATURES)
            out.loc[target.index, "score"] = s
        return out
    for k in SCORE_STEPS:
        train, w = training_set(df, strategy, k)
        target = df[df["time_step"] == k]
        _, s = train_and_score(model, train, target, ALL_FEATURES, w)
        out.loc[target.index, "score"] = s
    return out


def thresholds_for(out, rule):
    """Per-row threshold array for test rows (steps 35-49)."""
    test_rows = out["time_step"].isin(TEST_STEPS)
    if rule == "0.5":
        return np.full(test_rows.sum(), 0.5)
    if rule == "val-tuned":
        v = out[out["time_step"].isin(VAL_STEPS)]
        t, _ = best_f1_threshold(v["y"], v["score"])
        return np.full(test_rows.sum(), t)
    if rule == "adaptive":
        per_k, prev = {}, 0.5
        for k in TEST_STEPS:
            win = out[(out["time_step"] >= k - ADAPT_WINDOW) & (out["time_step"] < k)]
            t, _ = best_f1_threshold(win["y"], win["score"])
            prev = t if t is not None else prev
            per_k[k] = prev
        return out.loc[test_rows, "time_step"].map(per_k).to_numpy()
    raise ValueError(rule)


def summarize(test, thr):
    y, s, steps = test["y"].to_numpy(), test["score"].to_numpy(), test["time_step"].to_numpy()
    pred = (s >= thr).astype(int)
    row = {}
    for label, m in [("35-49", np.ones_like(y, bool)), ("35-42", steps < SHIFT_STEP),
                     ("43-49", steps >= SHIFT_STEP)]:
        r = prf(y[m], pred[m])
        row[f"F1 {label}"] = r["f1"]
        if label == "43-49":
            row["recall 43-49"], row["precision 43-49"] = r["recall"], r["precision"]
    ps = per_step(steps, y, s, thr)
    row["mean per-step F1"] = ps["f1"].mean()
    return row, ps


def run(df, models=("rf", "xgb")):
    report.heading("4. Retraining strategies and adaptive thresholds (H4)")
    rows, all_steps = [], []
    for model in models:
        for strategy in STRATEGY_LABELS:
            print(f"  retraining: {model} / {strategy}", flush=True)
            out = oos_scores(df, model, strategy)
            test = out[out["time_step"].isin(TEST_STEPS)]
            for rule in ["0.5", "val-tuned", "adaptive"]:
                thr = thresholds_for(out, rule)
                row, ps = summarize(test, thr)
                rows.append(dict(model=MODEL_LABELS[model],
                                 strategy=STRATEGY_LABELS[strategy],
                                 threshold=rule, **row))
                ps["model"], ps["strategy"], ps["threshold"] = model, strategy, rule
                all_steps.append(ps)
    table = pd.DataFrame(rows)
    report.save_table(
        table, "table3_retraining",
        "Table 3: retraining strategies x threshold rules (test steps 35-49)",
        note="F1 columns are pooled over the listed steps. `mean per-step F1` averages "
             "the 15 per-step F1 scores (each step counts equally, so the tiny post-shift "
             f"steps weigh more). Adaptive threshold window: last {ADAPT_WINDOW} labeled steps.")
    steps = pd.concat(all_steps)
    steps.to_csv(report.TABLE_DIR / "per_step_retraining.csv", index=False)
    for model in models:
        plot_strategies(steps, model)
        plot_threshold_rules(steps, model)
    return table


def plot_strategies(steps, model):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    styles = {"static": ("k", "o-"), "expanding": ("#2ca02c", "s-"),
              "sliding_5": ("#ff7f0e", "^-"), "sliding_10": ("#9467bd", "v-"),
              "recency": ("#17becf", "D-")}
    for strategy, (c, st) in styles.items():
        d = steps[(steps["model"] == model) & (steps["strategy"] == strategy)
                  & (steps["threshold"] == "0.5")]
        ax.plot(d["time_step"], d["f1"], st, color=c, ms=4, lw=1.3,
                label=STRATEGY_LABELS[strategy])
    ax.set_ylim(0, 1.02)
    report.shift_line(ax)
    ax.set_xticks(TEST_STEPS)
    ax.set_xlabel("test time step")
    ax.set_ylabel("illicit F1")
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig_no = "4" if model == "rf" else "4b"
    report.save_fig(fig, f"fig{fig_no}_retraining_{model}",
                    f"Figure {fig_no}: per-step F1 of retraining strategies, "
                    f"{MODEL_LABELS[model]}, threshold 0.5.")


def plot_threshold_rules(steps, model):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
    for ax, strategy in zip(axes, ["static", "expanding"]):
        for rule, c in [("0.5", "k"), ("val-tuned", "#1f77b4"), ("adaptive", "#d62728")]:
            d = steps[(steps["model"] == model) & (steps["strategy"] == strategy)
                      & (steps["threshold"] == rule)]
            ax.plot(d["time_step"], d["f1"], "o-", ms=3.5, color=c, label=rule)
        ax.set_title(f"{MODEL_LABELS[model]}, {STRATEGY_LABELS[strategy]}", fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("test time step")
        report.shift_line(ax)
    axes[0].set_ylabel("illicit F1")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left", title="threshold")
    fig_no = "5" if model == "rf" else "5b"
    report.save_fig(fig, f"fig{fig_no}_threshold_rules_{model}",
                    f"Figure {fig_no}: effect of threshold rules on per-step F1 "
                    f"({MODEL_LABELS[model]}).")
