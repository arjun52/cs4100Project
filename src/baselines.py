"""Experiment 1 (H1): static models trained on steps 1-34, tested on 35-49."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import report
from data import (ALL_FEATURES, LOCAL_FEATURES, SHIFT_STEP, TEST_STEPS,
                  TRAIN_STEPS, by_steps, data_summary)
from evaluation import evaluate, per_step
from models import MODEL_LABELS, train_and_score

MODELS = ["majority", "logreg", "logreg_cw", "rf", "xgb"]


def run(df):
    report.heading("1. Data and static baselines (H1)")
    train, test = by_steps(df, TRAIN_STEPS), by_steps(df, TEST_STEPS)

    # Sanity: no temporal leakage, and class balance.
    assert set(train["time_step"]).isdisjoint(test["time_step"])
    summ = data_summary(df)
    report.note(
        f"Labeled transactions: {len(df):,} ({df['y'].sum():,} illicit, "
        f"{(1 - df['y']).sum():,} licit; {df['y'].mean():.1%} illicit). "
        f"Train (steps 1-34): {len(train):,} rows, {train['y'].mean():.1%} illicit. "
        f"Test (steps 35-49): {len(test):,} rows, {test['y'].mean():.1%} illicit. "
        "No missing values or duplicate ids; no test step appears in training.")
    plot_class_balance(summ)

    rows, steps, test_scores, fitted = [], [], {}, {}
    for name in MODELS:
        model, s = train_and_score(name, train, test, ALL_FEATURES)
        test_scores[name], fitted[name] = s, model
        rows.append(dict(model=MODEL_LABELS[name], **evaluate(test["y"], s)))
        ps = per_step(test["time_step"], test["y"], s)
        ps["model"] = name
        steps.append(ps)
    table = pd.DataFrame(rows)[["model", "precision", "recall", "f1", "tp", "fp", "fn"]]
    report.save_table(table, "table1_static_models",
                      "Table 1: illicit-class results on test steps 35-49 (threshold 0.5)")
    assert table.loc[0, "f1"] == 0 or np.isnan(table.loc[0, "f1"]), \
        "majority baseline should have illicit F1 = 0"

    steps = pd.concat(steps)
    steps.to_csv(report.TABLE_DIR / "per_step_static_models.csv", index=False)
    plot_per_step(steps)

    # Where are the misses: before or after the step-43 shift?
    rf = steps[steps["model"] == "rf"]
    pre, post = rf[rf["time_step"] < SHIFT_STEP], rf[rf["time_step"] >= SHIFT_STEP]
    missed = pd.DataFrame([
        dict(period="35-42", illicit=pre["n_illicit"].sum(), missed=pre["fn"].sum()),
        dict(period="43-49", illicit=post["n_illicit"].sum(), missed=post["fn"].sum()),
    ])
    missed["recall"] = 1 - missed["missed"] / missed["illicit"]
    missed["share_of_all_misses"] = missed["missed"] / missed["missed"].sum()
    report.save_table(missed, "missed_by_period_rf",
                      "Random forest: missed illicit transactions before/after step 43")

    feature_set_ablation(train, test)
    return test_scores, fitted


def feature_set_ablation(train, test):
    """Local-only vs all features, mirroring Weber et al.'s LF / AF comparison."""
    rows = []
    for fs_name, feats in [("local (93)", LOCAL_FEATURES), ("all (165)", ALL_FEATURES)]:
        for name in ["logreg", "rf", "xgb"]:
            _, s = train_and_score(name, train, test, feats)
            rows.append(dict(features=fs_name, model=MODEL_LABELS[name],
                             **evaluate(test["y"], s)))
    t = pd.DataFrame(rows)[["features", "model", "precision", "recall", "f1"]]
    report.save_table(
        t, "feature_set_ablation", "Feature-set ablation (threshold 0.5)",
        note="Sanity check against Weber et al. (2019, Table 1): random forest "
             "illicit F1 0.788 with all features; logistic regression 0.481 with all "
             "features and 0.457 with local features only.")


def plot_class_balance(summ):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(summ.index, summ["licit"], color="#c7d7ea", label="licit")
    ax.bar(summ.index, summ["illicit"], bottom=summ["licit"], color="#d62728",
           label="illicit")
    ax2 = ax.twinx()
    ax2.plot(summ.index, summ["illicit"] / summ["n"], "k.-", lw=1, ms=3,
             label="illicit share")
    ax2.set_ylabel("illicit share")
    ax2.spines["top"].set_visible(False)
    ax.axvline(34.5, color="k", lw=1)
    ax.text(34.7, ax.get_ylim()[1] * 0.95, "test →", fontsize=8, va="top")
    report.shift_line(ax)
    ax.set_xlabel("time step")
    ax.set_ylabel("labeled transactions")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    report.save_fig(fig, "fig0_class_balance",
                    "Labeled transactions per time step. Illicit counts collapse "
                    "after step 43 (e.g. 2 illicit at step 46).")


def plot_per_step(steps):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for name in ["logreg", "logreg_cw", "rf", "xgb"]:
        d = steps[steps["model"] == name]
        ax.plot(d["time_step"], d["f1"], "o-", ms=4, color=report.COLORS[name],
                label=MODEL_LABELS[name])
    ax.set_ylim(0, 1.02)
    report.shift_line(ax)
    ax.set_xlabel("test time step")
    ax.set_ylabel("illicit F1")
    ax.set_xticks(TEST_STEPS)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    report.save_fig(fig, "fig1_per_step_f1",
                    "Figure 1: illicit F1 per test time step (static models, threshold 0.5).")
