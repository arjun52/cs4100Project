"""Experiment 2 (H2): validation-tuned thresholds and precision-recall curves.

The threshold is chosen on validation steps 30-34 using a model fit on steps
1-29, then applied unchanged to the test predictions of the model fit on 1-34.
The test set is never used to choose anything (the "oracle" column is shown
only as an upper bound on what threshold tuning could achieve).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

import report
from data import (ALL_FEATURES, SUBTRAIN_STEPS, TEST_STEPS, VAL_STEPS,
                  by_steps)
from evaluation import best_f1_threshold, evaluate
from models import MODEL_LABELS, train_and_score

MODELS = ["logreg", "logreg_cw", "rf", "xgb"]


def run(df, test_scores):
    report.heading("2. Threshold tuning and precision-recall curves (H2)")
    sub, val, test = (by_steps(df, s) for s in (SUBTRAIN_STEPS, VAL_STEPS, TEST_STEPS))
    y_test = test["y"].to_numpy()

    rows, tuned = [], {}
    for name in MODELS:
        _, s_val = train_and_score(name, sub, val, ALL_FEATURES)
        t, val_f1 = best_f1_threshold(val["y"], s_val)
        tuned[name] = t
        s = test_scores[name]
        at_half, at_t = evaluate(y_test, s, 0.5), evaluate(y_test, s, t)
        oracle_t, oracle_f1 = best_f1_threshold(y_test, s)
        licit = y_test == 0
        rows.append(dict(
            model=MODEL_LABELS[name], threshold=t, val_f1=val_f1,
            f1_at_0_5=at_half["f1"], precision=at_t["precision"],
            recall=at_t["recall"], f1_tuned=at_t["f1"],
            oracle_threshold=oracle_t, oracle_f1=oracle_f1,
            licit_flagged_at_0_5=float(np.mean(s[licit] >= 0.5)),
            AP=average_precision_score(y_test, s)))
    table = pd.DataFrame(rows)
    report.save_table(
        table, "table2_threshold_tuning",
        "Table 2: test results with threshold tuned on validation steps 30-34",
        note="`threshold`/`val_f1`: chosen on steps 30-34 (model fit on 1-29). "
             "`precision`/`recall`/`f1_tuned`: test steps 35-49 at that threshold "
             "(model fit on 1-34). `oracle_*`: best threshold chosen on the test set "
             "itself (not a valid method; upper bound only). "
             "`licit_flagged_at_0_5`: share of licit test transactions scored >= 0.5. "
             "`AP`: average precision (area under the PR curve).")
    plot_pr_curves(y_test, test_scores, tuned)
    return tuned


def plot_pr_curves(y, test_scores, tuned):
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for name in MODELS:
        s = test_scores[name]
        p, r, _ = precision_recall_curve(y, s)
        c = report.COLORS[name]
        ax.plot(r, p, color=c, lw=1.5,
                label=f"{MODEL_LABELS[name]} (AP={average_precision_score(y, s):.2f})")
        for thr, marker in [(0.5, "o"), (tuned[name], "*")]:
            m = evaluate(y, s, thr)
            ax.plot(m["recall"], m["precision"], marker, color=c, ms=8 if marker == "*" else 6,
                    mec="k", mew=0.6)
    ax.axhline(y.mean(), color="gray", ls="--", lw=1, label=f"random ({y.mean():.2f})")
    ax.plot([], [], "o", color="w", mec="k", label="threshold 0.5")
    ax.plot([], [], "*", color="w", mec="k", ms=9, label="tuned threshold")
    ax.set_xlabel("recall (illicit)")
    ax.set_ylabel("precision (illicit)")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.72))
    report.save_fig(fig, "fig2_pr_curves",
                    "Figure 2: precision-recall curves on test steps 35-49.")
