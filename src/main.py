"""Run every experiment and write results/summary.md, tables/, figures/.

    python src/main.py                   # everything (~10-15 min on a laptop)
    python src/main.py --skip-retraining # experiments 1-3 only (~2 min)
    python src/main.py --retrain-models rf
"""
import argparse
import time

import baselines
import drift
import report
import retraining
import thresholds
from data import load_labeled
from models import RF_PARAMS, XGB_PARAMS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-retraining", action="store_true")
    ap.add_argument("--retrain-models", nargs="+", default=["rf", "xgb"])
    args = ap.parse_args()

    start = time.time()
    df = load_labeled()
    report.note(f"Hyperparameters. Random forest: {RF_PARAMS}. XGBoost: {XGB_PARAMS}. "
                "Logistic regression: standardized features, L2 penalty C=1, lbfgs. "
                "Random seed 0 throughout.")

    test_scores, fitted = baselines.run(df)
    thresholds.run(df, test_scores)
    drift.run(df, test_scores, fitted)
    if not args.skip_retraining:
        retraining.run(df, args.retrain_models)

    report.write_summary()
    print(f"Done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
