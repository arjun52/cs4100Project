"""Experiment 3 (H3): what happens at time step 43?

1. Precision vs. recall per step: which one collapses?
2. Feature importance before vs. after the shift.
3. Distribution shift of the top features (KS statistics, histograms).
4. Domain classifier: can a model tell training data from post-shift data?
5. Learnability after the shift: is there still a usable P(y|x) mapping?
6. Nearest-neighbor check: do missed post-shift illicit transactions look like
   training-period licit transactions (concept drift) or like nothing seen
   before (covariate shift into a new region)?
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import report
from data import (ALL_FEATURES, POST_STEPS, PRE_STEPS, SHIFT_STEP, TEST_STEPS,
                  TRAIN_STEPS, by_steps)
from evaluation import evaluate, per_step
from models import MODEL_LABELS, SEED, train_and_score

TOP_K = 10


def run(df, test_scores, fitted):
    report.heading("3. Drift analysis: the drop at step 43 (H3)")
    train, test = by_steps(df, TRAIN_STEPS), by_steps(df, TEST_STEPS)
    pre, post = by_steps(df, PRE_STEPS), by_steps(df, POST_STEPS)

    precision_vs_recall(test, test_scores)
    top = importance_comparison(fitted["rf"], post)
    ks_table(train, pre, post, top)
    plot_distributions(train, pre, post, top[:6])
    domain_classifier(train, pre, post, top)
    learnability(df, test_scores)
    nearest_neighbors(train, test, test_scores["rf"])


def precision_vs_recall(test, test_scores):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, name in zip(axes, ["rf", "xgb"]):
        ps = per_step(test["time_step"], test["y"], test_scores[name])
        ax.plot(ps["time_step"], ps["precision"], "o-", ms=4, label="precision")
        ax.plot(ps["time_step"], ps["recall"], "s-", ms=4, label="recall")
        ax.set_title(MODEL_LABELS[name], fontsize=10)
        ax.set_xlabel("test time step")
        ax.set_ylim(0, 1.05)
        report.shift_line(ax)
        for period, m in [("35-42", ps["time_step"] < SHIFT_STEP),
                          ("43-49", ps["time_step"] >= SHIFT_STEP)]:
            d = ps[m]
            tp, fp, fn = d["tp"].sum(), d["fp"].sum(), d["fn"].sum()
            rows.append(dict(model=MODEL_LABELS[name], period=period,
                             illicit=d["n_illicit"].sum(), tp=tp, fp=fp, fn=fn,
                             precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                             f1=2 * tp / max(2 * tp + fp + fn, 1)))
    axes[0].set_ylabel("illicit class")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    report.save_fig(fig, "fig_precision_recall_per_step",
                    "Per-step precision and recall (threshold 0.5). After step 43 "
                    "recall collapses while precision stays high where defined.")
    report.save_table(pd.DataFrame(rows), "precision_recall_by_period",
                      "Precision vs. recall before and after step 43 (static models)")


def importance_comparison(rf_static, post):
    """Compare what the static model relies on with what a model fit on
    post-shift data would rely on."""
    imp_static = pd.Series(rf_static.feature_importances_, index=ALL_FEATURES)
    rf_post = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)
    rf_post.fit(post[ALL_FEATURES], post["y"])
    imp_post = pd.Series(rf_post.feature_importances_, index=ALL_FEATURES)

    rank_static = imp_static.rank(ascending=False).astype(int)
    rank_post = imp_post.rank(ascending=False).astype(int)
    top = list(imp_static.sort_values(ascending=False).index[:TOP_K])
    top_post = list(imp_post.sort_values(ascending=False).index[:TOP_K])
    t = pd.DataFrame({"feature": top,
                      "importance_static": imp_static[top].values,
                      "rank_static": rank_static[top].values,
                      "importance_post_model": imp_post[top].values,
                      "rank_post_model": rank_post[top].values})
    report.save_table(
        t, "feature_importance_shift",
        f"Top-{TOP_K} features of the static random forest (steps 1-34) and their "
        "rank in a forest fit only on steps 43-49",
        note=f"Overlap between the two top-{TOP_K} lists: "
             f"{len(set(top) & set(top_post))}/{TOP_K}. "
             f"Top-{TOP_K} of the post-shift forest: {', '.join(top_post)}. "
             "(The post-shift forest is a diagnostic only; it uses test-period labels.)")
    return top


def ks_table(train, pre, post, top):
    rows = []
    for f in top:
        row = dict(feature=f)
        for cls, label in [(1, "illicit"), (0, "licit")]:
            a = train.loc[train["y"] == cls, f]
            row[f"KS_{label}_train_vs_35-42"] = ks_2samp(a, pre.loc[pre["y"] == cls, f]).statistic
            row[f"KS_{label}_train_vs_43-49"] = ks_2samp(a, post.loc[post["y"] == cls, f]).statistic
        rows.append(row)
    t = pd.DataFrame(rows)
    report.save_table(
        t, "ks_top_features",
        "Kolmogorov-Smirnov distance between the training-period distribution and "
        "each test period, per class (0 = identical, 1 = disjoint)")
    means = t.drop(columns="feature").mean()
    report.note("Mean KS over top features: " +
                ", ".join(f"{k} = {v:.3f}" for k, v in means.items()))


def plot_distributions(train, pre, post, feats):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.5))
    groups = [("train 1-34", train, "#7f7f7f"), ("test 35-42", pre, "#1f77b4"),
              ("test 43-49", post, "#d62728")]
    for ax, f in zip(axes.flat, feats):
        ill = pd.concat([g.loc[g["y"] == 1, f] for _, g, _ in groups])
        lo, hi = np.quantile(ill, [0.01, 0.99])
        bins = np.linspace(lo, hi if hi > lo else lo + 1, 30)
        for label, g, c in groups:
            ax.hist(np.clip(g.loc[g["y"] == 1, f], lo, hi), bins=bins, density=True,
                    histtype="step", lw=1.5, color=c, label=label)
        ax.hist(np.clip(train.loc[train["y"] == 0, f], lo, hi), bins=bins, density=True,
                color="#2ca02c", alpha=0.2, label="licit (train)")
        ax.set_title(f, fontsize=9)
        ax.set_yticks([])
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Illicit transactions: top static-model features by period", fontsize=10)
    fig.tight_layout()
    report.save_fig(fig, "fig3_feature_distributions",
                    "Figure 3: distributions of the six most important random-forest "
                    "features for illicit transactions in each period (lines) and for "
                    "licit training transactions (shaded). Clipped to the 1-99% range.")


def domain_classifier(train, pre, post, top):
    """AUC of a classifier separating two periods. 0.5 = indistinguishable."""
    from sklearn.metrics import roc_auc_score

    # Univariate check: some aggregated features behave like timestamps.
    d = np.r_[np.zeros(len(train)), np.ones(len(post))]
    uni = {f: roc_auc_score(d, np.r_[train[f], post[f]]) for f in ALL_FEATURES}
    uni = {f: max(a, 1 - a) for f, a in uni.items()}
    proxies = sorted((f for f, a in uni.items() if a > 0.95), key=lambda f: -uni[f])

    rows = []
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for fs_name, feats in [("all 165", ALL_FEATURES), (f"top-{TOP_K} static", top)]:
        for subset, cls in [("all labeled", None), ("illicit only", 1), ("licit only", 0)]:
            for name, other in [("train vs 35-42", pre), ("train vs 43-49", post)]:
                a, b = train, other
                if cls is not None:
                    a, b = a[a["y"] == cls], b[b["y"] == cls]
                X = pd.concat([a[feats], b[feats]])
                dd = np.r_[np.zeros(len(a)), np.ones(len(b))]
                clf = RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                             class_weight="balanced", random_state=SEED)
                auc = cross_val_score(clf, X, dd, cv=cv, scoring="roc_auc").mean()
                rows.append(dict(features=fs_name, subset=subset, comparison=name,
                                 n_a=len(a), n_b=len(b), auc=auc))
    report.save_table(
        pd.DataFrame(rows), "domain_classifier",
        "Domain classifier: 5-fold CV ROC-AUC for telling training-period "
        "transactions from each test period (0.5 = no shift in P(x))",
        note="With all 165 features the periods are trivially separable because "
             "several aggregated features act as time stamps: "
             + ", ".join(f"{f} (AUC {uni[f]:.3f})" for f in proxies)
             + " each separate steps 1-34 from 43-49 on their own. The top-feature "
               "rows show whether the features the model actually relies on shifted.")


def learnability(df, test_scores):
    """Leave-one-step-out within 43-49. If a model trained on other post-shift
    steps does well, the post-shift labels are still predictable from x; the
    static model just learned the wrong mapping for this period. Diagnostic only
    (it uses labels from the test period, including later steps)."""
    post = by_steps(df, POST_STEPS)
    all_prior = by_steps(df, TRAIN_STEPS)
    rows = []
    for name in ["rf", "xgb"]:
        preds = {"post only": [], "train + post": []}
        ys = []
        for t in POST_STEPS:
            held = post[post["time_step"] == t]
            rest = post[post["time_step"] != t]
            ys.append(held["y"].to_numpy())
            _, s1 = train_and_score(name, rest, held, ALL_FEATURES)
            _, s2 = train_and_score(name, pd.concat([all_prior, rest]), held, ALL_FEATURES)
            preds["post only"].append(s1)
            preds["train + post"].append(s2)
        y = np.concatenate(ys)
        test = by_steps(df, TEST_STEPS)
        m = (test["time_step"] >= SHIFT_STEP).to_numpy()
        y_static, s_static = test["y"].to_numpy()[m], test_scores[name][m]
        rows.append(dict(model=MODEL_LABELS[name], training="static (1-34)",
                         AP=average_precision_score(y_static, s_static),
                         **evaluate(y_static, s_static)))
        for k, v in preds.items():
            v = np.concatenate(v)
            rows.append(dict(model=MODEL_LABELS[name], training=f"leave-one-step-out, {k}",
                             AP=average_precision_score(y, v), **evaluate(y, v)))
    t = pd.DataFrame(rows)[["model", "training", "precision", "recall", "f1", "AP"]]
    report.save_table(
        t, "post_shift_learnability",
        "Is the post-shift period learnable? Pooled results on steps 43-49",
        note="precision/recall/F1 at threshold 0.5; AP is threshold-free. "
             f"Post-shift base rate: {y.mean():.3f}.")


def nearest_neighbors(train, test, s_rf):
    scaler = StandardScaler().fit(train[ALL_FEATURES])
    Xtr = scaler.transform(train[ALL_FEATURES])
    ytr = train["y"].to_numpy()
    nn = NearestNeighbors(n_neighbors=5).fit(Xtr)

    rows = []
    test_ill = test[test["y"] == 1]
    caught = s_rf[test["y"].to_numpy() == 1] >= 0.5
    dist, idx = nn.kneighbors(scaler.transform(test_ill[ALL_FEATURES]))
    frac_licit = (ytr[idx] == 0).mean(axis=1)
    period = np.where(test_ill["time_step"] >= SHIFT_STEP, "43-49", "35-42")
    for p in ["35-42", "43-49"]:
        for c, lab in [(True, "caught"), (False, "missed")]:
            m = (period == p) & (caught == c)
            if m.sum() == 0:
                continue
            rows.append(dict(period=p, rf_outcome=lab, n=int(m.sum()),
                             median_nn_distance=float(np.median(dist[m, 0])),
                             share_of_5nn_licit=float(frac_licit[m].mean())))
    report.save_table(
        pd.DataFrame(rows), "nearest_neighbor_check",
        "Test illicit transactions: distance to and labels of their 5 nearest "
        "training neighbors (standardized features)",
        note="Caught 35-42 illicit points are the reference for 'familiar territory'. "
             "A missed point with mostly licit neighbors at a familiar distance "
             "suggests P(y|x) changed; a large distance suggests a new region of x.")
