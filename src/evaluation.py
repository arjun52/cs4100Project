"""Illicit-class metrics, per-step evaluation, and threshold selection."""
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def prf(y, pred):
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
    return dict(precision=precision, recall=recall, f1=f1, tp=tp, fp=fp, fn=fn)


def evaluate(y, s, threshold=0.5):
    return prf(np.asarray(y), (np.asarray(s) >= threshold).astype(int))


def per_step(steps, y, s, threshold=0.5):
    """threshold may be a scalar or an array aligned with y (per-row)."""
    steps, y, s = np.asarray(steps), np.asarray(y), np.asarray(s)
    pred = (s >= threshold).astype(int)
    rows = []
    for t in np.unique(steps):
        m = steps == t
        rows.append(dict(time_step=int(t), n=int(m.sum()),
                         n_illicit=int(y[m].sum()), **prf(y[m], pred[m])))
    return pd.DataFrame(rows)


def best_f1_threshold(y, s):
    """Threshold maximizing illicit F1 on (y, s); None if y has no positives."""
    y = np.asarray(y)
    if y.sum() == 0:
        return None, np.nan
    p, r, t = precision_recall_curve(y, s)
    p, r = p[:-1], r[:-1]  # last point has no threshold
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)
    i = int(np.argmax(f1))
    return float(t[i]), float(f1[i])
